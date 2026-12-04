"""Conservative task-level answer reuse for all ten Assignment 2 datasets.

This module uses :mod:`assignment2.minhash` only to retrieve and rank candidates.
It never treats text similarity as proof of equivalence: every candidate must
also pass the answer-critical rules published in that dataset's README and
INSTRUCTIONS.md.  History is treated as verified input.  Runtime answers may
be added only by explicitly passing ``verified=True`` after the original
verifier has accepted them.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import datetime
import email.utils
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.error
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .minhash import DEFAULT_BANDS, LSHIndex, LSHMatch, MinHasher, tokenize


DATASETS = frozenset({
    "tickets", "bugs", "docs", "citations", "hosts", "configs", "code",
    "threads", "revisions", "logs",
})
CORPUS_DATASETS = frozenset({"hosts", "configs", "code", "threads", "revisions", "logs"})

# Canonical representations of safe duplicates are expected to be identical.
# A 0.90 guard still tolerates small harmless representation changes while the
# exact dataset gate below remains authoritative.
DEFAULT_THRESHOLDS: Dict[str, float] = {name: 0.90 for name in DATASETS}

_DOC_ID_RE = re.compile(r"\b(?:CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class ReuseDecision:
    """Outcome of a reuse lookup.

    ``answer`` is a defensive copy of one verified answer when ``reuse`` is
    true; otherwise it is ``None`` and the caller should run Spartacus.
    """

    reuse: bool
    answer: Optional[Dict[str, Any]]
    source_id: Optional[str]
    similarity: Optional[float]
    reason: str
    candidates_considered: int = 0


@dataclass
class _Entry:
    source_id: str
    record: Dict[str, Any]
    answer: Dict[str, Any]


def _nfkc(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or ""))


def _norm_text(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", _nfkc(value).casefold()))


def _norm_code(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", _nfkc(value).casefold())


def _norm_frame(value: Any) -> str:
    frame = _nfkc(value).strip().casefold()
    frame = re.sub(r"\.py::", ".", frame)
    frame = frame.replace("/", ".").replace("\\", ".").replace("::", ".")
    return re.sub(r":\d+$", "", frame)


def _norm_version(value: Any) -> str:
    match = re.search(r"(\d+)\.(\d+)", _nfkc(value))
    return "%s.%s" % match.groups() if match else _norm_text(value)


def _norm_doi(value: Any) -> str:
    doi = _nfkc(value).strip().casefold()
    doi = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    return doi.rstrip(". ")


def _norm_author(value: Any) -> Tuple[str, str]:
    name = _nfkc(value).strip()
    if _norm_code(name) == "etal":
        return ("et al", "")
    if "," in name:
        surname, given = (part.strip() for part in name.split(",", 1))
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    normal_given = _norm_text(given)
    return (_norm_text(surname), normal_given[:1])


def _story_fingerprint(record: Mapping[str, Any], fields: Sequence[str]) -> Tuple[str, ...]:
    """Return an order-sensitive normalized story token sequence.

    Case, Unicode presentation, punctuation, and line wrapping are harmless,
    but order, negation, identifiers, and numeric values are retained.  This is
    intentionally stricter than bag-of-words matching: swapping the subjects
    of "works" and "fails" must not turn a hard negative into a duplicate.
    """

    words: List[str] = []
    for field in fields:
        words.extend(tokenize(record.get(field, "")))
    return tuple(words)


def _document_status(record: Mapping[str, Any]) -> Optional[str]:
    category = _norm_text(record.get("category", "")).replace(" ", "-")
    category_to_status = {
        "change-request": "request", "change-approved": "approved", "change-rejected": "rejected",
        "incident-open": "open", "incident-resolved": "resolved", "policy-draft": "draft",
        "policy-final": "final", "release-notes": "release",
    }
    if category in category_to_status:
        return category_to_status[category]
    body = _nfkc(record.get("body", "")).casefold()
    groups = (
        ("approved", r"\b(?:approved|authorised)\w*\b"),
        ("rejected", r"\b(?:rejected|declined)\w*\b"),
        ("request", r"\b(?:request|pending)\w*\b"),
        ("open", r"\bongoing\w*\b|\bunder\s+investigation\b"),
        ("resolved", r"\b(?:resolved|closed)\w*\b"),
        ("draft", r"\bdraft\w*\b|\bfor\s+comment\b"),
        ("final", r"\beffective\w*\b|\bin\s+force\b"),
    )
    found = [status for status, pattern in groups if re.search(pattern, body)]
    return found[0] if len(found) == 1 else None


def _document_identity(record: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    match = _DOC_ID_RE.search(_nfkc(record.get("title", "")))
    if not match:
        return None
    identifier = match.group(0).upper()
    status = "release" if identifier.startswith("REL-") else _document_status(record)
    return (identifier, status) if status else None


class TaskReusePolicy:
    """Build an LSH history index and make conservative task reuse decisions.

    Parameters
    ----------
    dataset:
        One of the ten public dataset directory names.
    history_records:
        Parsed public ``history.jsonl`` records.  Their embedded answers are
        considered verified by the assignment contract.
    dataset_dir:
        Optional path to the dataset or its ``env`` directory.  Citations use
        its public ``db.json`` solely to canonicalize venue abbreviations.
    threshold, bands, seed:
        MinHash/LSH controls.  Defaults are 0.90, 64 bands x 2 rows, and the
        deterministic assignment seed.
    """

    def __init__(
        self,
        dataset: str,
        history_records: Iterable[Mapping[str, Any]] = (),
        *,
        dataset_dir: Optional[Path] = None,
        threshold: Optional[float] = None,
        bands: int = DEFAULT_BANDS,
        seed: str = "comp580-assignment2-v1",
    ) -> None:
        self.dataset = str(dataset).casefold()
        if self.dataset not in DATASETS:
            raise ValueError("unknown dataset %r" % dataset)
        self.threshold = DEFAULT_THRESHOLDS[self.dataset] if threshold is None else float(threshold)
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else Path(__file__).parent / "datasets" / self.dataset / "env"
        self._venue_aliases = self._load_venue_aliases() if self.dataset == "citations" else {}
        self.index = LSHIndex(
            bands=bands,
            similarity_threshold=self.threshold,
            hasher=MinHasher(seed=seed),
        )
        self._entries: Dict[str, _Entry] = {}
        for record in history_records:
            self._add_history(record)

    @classmethod
    def from_history_file(
        cls,
        dataset: str,
        history_path: Path,
        **kwargs: Any,
    ) -> "TaskReusePolicy":
        """Load public JSONL history and return a populated policy."""

        path = Path(history_path)
        records = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("history line %d is not an object" % line_number)
                    records.append(value)
        kwargs.setdefault("dataset_dir", path.parent)
        return cls(dataset, records, **kwargs)

    def _load_venue_aliases(self) -> Dict[str, str]:
        path = self.dataset_dir
        if path.is_dir() and not (path / "db.json").exists() and (path / "env" / "db.json").exists():
            path = path / "env"
        db_path = path / "db.json"
        aliases: Dict[str, str] = {}
        if not db_path.exists():
            return aliases
        with db_path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        for position, venue in enumerate(data.get("venues", ())):
            canonical = "venue-%d" % position
            for spelling in [venue.get("name", "")] + list(venue.get("abbrev", ())):
                aliases[_norm_code(spelling)] = canonical
        return aliases

    def _venue(self, value: Any) -> str:
        normal = _norm_code(value)
        return self._venue_aliases.get(normal, normal)

    def _citation_identity(self, record: Mapping[str, Any]) -> Tuple[Any, ...]:
        citation = record.get("citation", record)
        if not isinstance(citation, Mapping):
            return ()
        return (
            _norm_doi(citation.get("doi")),
            _norm_text(citation.get("title")),
            tuple(_norm_author(author) for author in citation.get("authors", ()) if str(author).strip()),
            self._venue(citation.get("venue")),
            str(citation.get("year", "")).strip(),
        )

    def _critical_identity(self, record: Mapping[str, Any]) -> Any:
        if self.dataset == "tickets":
            return (_norm_text(record.get("product")), _norm_code(record.get("error_code")), _norm_text(record.get("platform")))
        if self.dataset == "bugs":
            exception = _nfkc(record.get("exception", "")).split(".")[-1].casefold()
            return (exception, _norm_frame(record.get("top_frame")), _norm_version(record.get("version")))
        if self.dataset == "docs":
            return _document_identity(record)
        if self.dataset == "citations":
            return self._citation_identity(record)
        if self.dataset in CORPUS_DATASETS:
            target = record.get("target")
            return (_norm_code(record.get("scenario")), _norm_text(record.get("kind")), None if target is None else _norm_code(target))
        raise AssertionError("unreachable dataset")

    def semantic_text(self, record: Mapping[str, Any]) -> str:
        """Return the public-field semantic representation indexed by MinHash."""

        identity = self._critical_identity(record)
        identity_text = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if self.dataset == "tickets":
            story = _story_fingerprint(record, ("body",))
            return "ticket identity %s story %s" % (identity_text, json.dumps(story, ensure_ascii=False))
        if self.dataset == "bugs":
            story = _story_fingerprint(record, ("body",))
            return "bug identity %s story %s" % (identity_text, json.dumps(story, ensure_ascii=False))
        if self.dataset == "docs":
            return "document identifier and status %s" % identity_text
        if self.dataset == "citations":
            return "citation five graded fields %s" % identity_text
        return "corpus scenario kind target %s" % identity_text

    def equivalent(self, incoming: Mapping[str, Any], historical: Mapping[str, Any]) -> bool:
        """Apply the dataset's public answer-critical equivalence rule."""

        incoming_identity = self._critical_identity(incoming)
        historical_identity = self._critical_identity(historical)
        if not incoming_identity or incoming_identity != historical_identity:
            return False
        if self.dataset == "tickets":
            return _story_fingerprint(incoming, ("body",)) == _story_fingerprint(historical, ("body",))
        if self.dataset == "bugs":
            return _story_fingerprint(incoming, ("body",)) == _story_fingerprint(historical, ("body",))
        return True

    def _history_answer(self, record: Mapping[str, Any], source_id: str) -> Dict[str, Any]:
        if self.dataset == "tickets":
            return {"resolution_id": record["resolution_id"]}
        if self.dataset == "bugs":
            return {"component": record["component"], "root_cause": record["root_cause"]}
        if self.dataset == "docs":
            return {"category": record["category"], "duplicate_of": source_id}
        if self.dataset == "citations":
            return deepcopy(record["verdict"])
        return deepcopy(record["answer"])

    def _add_history(self, record: Mapping[str, Any]) -> None:
        source_id = str(record.get("hid", "")).strip()
        if not source_id:
            raise ValueError("history record lacks hid")
        answer = self._history_answer(record, source_id)
        self._add_entry(source_id, record, answer)

    def _add_entry(self, source_id: str, record: Mapping[str, Any], answer: Mapping[str, Any]) -> None:
        entry = _Entry(source_id, dict(record), deepcopy(dict(answer)))
        self._entries[source_id] = entry
        self.index.add(source_id, self.semantic_text(record), payload=entry)

    def add_verified(
        self,
        record: Mapping[str, Any],
        answer: Mapping[str, Any],
        *,
        verified: bool,
        source_id: Optional[str] = None,
    ) -> None:
        """Index a runtime answer only after the original verifier passed it."""

        if not verified:
            raise ValueError("an answer must pass the original verifier before indexing")
        identifier = str(source_id or record.get("tid") or "").strip()
        if not identifier:
            raise ValueError("verified record lacks a source id")
        if not isinstance(answer, Mapping):
            raise TypeError("verified answer must be an object")
        self._add_entry(identifier, record, answer)

    @staticmethod
    def _answer_key(answer: Mapping[str, Any]) -> str:
        return json.dumps(answer, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def decide(self, incoming: Mapping[str, Any]) -> ReuseDecision:
        """Return a safe verified answer or an explicit no-reuse decision."""

        if not isinstance(incoming, Mapping):
            raise TypeError("incoming task must be an object")
        if not self._critical_identity(incoming):
            return ReuseDecision(False, None, None, None, "missing or invalid answer-critical fields", 0)
        matches = self.index.query(self.semantic_text(incoming), threshold=self.threshold)
        safe: List[Tuple[LSHMatch, _Entry]] = []
        for match in matches:
            entry = self._entries[str(match.key)]
            if self.equivalent(incoming, entry.record):
                safe.append((match, entry))
        if not safe:
            return ReuseDecision(False, None, None, None, "no LSH candidate passed the dataset safety gate", len(matches))
        answer_groups = {self._answer_key(entry.answer) for _, entry in safe}
        if len(answer_groups) != 1:
            return ReuseDecision(False, None, None, None, "ambiguous verified candidates have conflicting answers", len(matches))
        match, entry = safe[0]
        return ReuseDecision(
            True,
            deepcopy(entry.answer),
            entry.source_id,
            match.similarity,
            "LSH candidate passed similarity and dataset safety checks",
            len(matches),
        )


def load_policy(
    dataset: str,
    history_path: Path,
    **kwargs: Any,
) -> TaskReusePolicy:
    """Convenience wrapper around :meth:`TaskReusePolicy.from_history_file`."""

    return TaskReusePolicy.from_history_file(dataset, history_path, **kwargs)


# ---------------------------------------------------------------------------
# Experimental runner
# ---------------------------------------------------------------------------

EXPERIMENT_MODEL = "gemini-3.5-flash-lite"
EXPERIMENT_CONFIGURATIONS = ("baseline", "task", "content", "combined")
EXPERIMENT_PROMPT = (
    "Read INSTRUCTIONS.md and task.json first. Follow the dataset instructions. "
    "Use the available public files and tools only when needed. Avoid redundant "
    "file reads and unnecessary tool calls. Once you have determined the answer, "
    "write answer.json in the required format and finish."
)
EXPERIMENT_TOOLS = frozenset({"read_file", "grep", "list_files", "write_file"})


@dataclass(frozen=True)
class ExperimentLimits:
    max_turns: int = 120
    provider_requests: int = 40
    input_tokens: int = 500_000
    task_seconds: int = 180
    overall_task_seconds: int = 900


@dataclass(frozen=True)
class RateLimitConfig:
    """Cross-process provider safeguards; zero disables TPM or RPD guards."""

    requests_per_minute: int = 12
    tokens_per_minute: int = 0
    requests_per_day: int = 0
    window_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not 1 <= self.requests_per_minute <= 15:
            raise ValueError("requests_per_minute must be between 1 and 15")
        if self.tokens_per_minute < 0 or self.requests_per_day < 0:
            raise ValueError("TPM and RPD safeguards cannot be negative")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")


class ExperimentError(RuntimeError):
    pass


class ExperimentBudgetExceeded(RuntimeError):
    pass


class DailyQuotaExceeded(ExperimentBudgetExceeded):
    pass


@contextmanager
def _exclusive_file_lock(path: Path) -> Iterable[None]:
    """Portable blocking one-byte lock shared by independent worker processes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class SharedRateLimiter:
    """Rolling-window admission control backed by a locked JSON state file."""

    def __init__(
        self,
        state_path: Path,
        config: RateLimitConfig = RateLimitConfig(),
        *,
        clock: Any = time.time,
        sleeper: Any = time.sleep,
    ) -> None:
        self.state_path = Path(state_path)
        self.lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
        self.config = config
        self.clock = clock
        self.sleeper = sleeper

    def _read(self) -> Dict[str, Any]:
        try:
            with self.state_path.open(encoding="utf-8") as stream:
                value = json.load(stream)
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, state: Mapping[str, Any]) -> None:
        _write_json(self.state_path, state)

    @staticmethod
    def estimate_input_tokens(system: str, messages: Any, tools: Any) -> int:
        """Conservatively estimate the complete serialized generation input."""

        payload = json.dumps(
            {"system": system, "messages": messages, "tools": tools},
            ensure_ascii=False, separators=(",", ":"), default=str,
        )
        # Gemini tokenization varies by content.  Three UTF-8 characters per
        # token plus fixed framing overhead is intentionally conservative.
        return max(1, (len(payload) + 2) // 3 + 256)

    @staticmethod
    def _token_rows(state: Mapping[str, Any], cutoff: float) -> List[List[Any]]:
        rows: List[List[Any]] = []
        for item in state.get("tokens", []):
            if not isinstance(item, list) or len(item) < 2:
                continue
            stamp, count = float(item[0]), int(item[1])
            if stamp > cutoff:
                rows.append([stamp, count, str(item[2]) if len(item) > 2 else "legacy"])
        return sorted(rows, key=lambda item: item[0])

    def reserve(
        self,
        estimated_tokens: int = 0,
        *,
        max_wait_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically reserve one HTTP attempt and its estimated input tokens."""

        estimated_tokens = max(0, int(estimated_tokens))
        if self.config.tokens_per_minute and estimated_tokens > self.config.tokens_per_minute:
            raise ExperimentBudgetExceeded("safety_single_request_tokens")
        waited = rpm_wait = tpm_wait = 0.0
        while True:
            with _exclusive_file_lock(self.lock_path):
                now = float(self.clock())
                state = self._read()
                cutoff = now - self.config.window_seconds
                requests = sorted(float(item) for item in state.get("requests", []) if float(item) > cutoff)
                tokens = self._token_rows(state, cutoff)
                today = datetime.datetime.fromtimestamp(now, datetime.timezone.utc).date().isoformat()
                # The provider's quota reset boundary is account-specific and
                # must be confirmed externally.  Never infer a reset at UTC
                # midnight; an explicit experiment preflight owns resets.
                rpd_count = int(state.get("rpd_count", 0))
                rpd_day = str(state.get("rpd_day") or today)
                if self.config.requests_per_day and rpd_count >= self.config.requests_per_day:
                    raise DailyQuotaExceeded("safety_daily_request_quota")
                cooldown_for = max(0.0, float(state.get("blocked_until", 0.0)) - now)
                rpm_for = 0.0
                if len(requests) >= self.config.requests_per_minute:
                    rpm_for = max(0.0, requests[0] + self.config.window_seconds - now)
                tpm_for = cooldown_for
                token_total = sum(int(item[1]) for item in tokens)
                if self.config.tokens_per_minute and token_total + estimated_tokens > self.config.tokens_per_minute:
                    remaining = token_total
                    for stamp, count, _ in tokens:
                        remaining -= int(count)
                        if remaining + estimated_tokens <= self.config.tokens_per_minute:
                            tpm_for = max(tpm_for, stamp + self.config.window_seconds - now)
                            break
                wait_for = max(rpm_for, tpm_for)
                if wait_for <= 0:
                    sequence = int(state.get("reservation_sequence", 0)) + 1
                    reservation_id = str(sequence)
                    requests.append(now)
                    if estimated_tokens:
                        tokens.append([now, estimated_tokens, reservation_id])
                    history = list(state.get("admission_history", []))
                    history.append([now, estimated_tokens, reservation_id])
                    self._write({
                        **state,
                        "requests": requests, "tokens": tokens,
                        "rpd_day": rpd_day, "rpd_count": rpd_count + 1,
                        "blocked_until": float(state.get("blocked_until", 0.0)),
                        "reservation_sequence": sequence,
                        "admission_history": history,
                    })
                    return {
                        "wait_seconds": waited, "rpm_wait_seconds": rpm_wait,
                        "tpm_wait_seconds": tpm_wait,
                        "reservation_id": reservation_id,
                        "estimated_tokens": estimated_tokens,
                    }
            if max_wait_seconds is not None and waited + wait_for > max_wait_seconds:
                raise ExperimentBudgetExceeded("safety_overall_time")
            self.sleeper(wait_for)
            waited += wait_for
            if tpm_for >= rpm_for and tpm_for > 0:
                tpm_wait += wait_for
            else:
                rpm_wait += wait_for

    def acquire(self, *, max_wait_seconds: Optional[float] = None) -> float:
        """Backward-compatible request-only admission method."""

        return float(self.reserve(0, max_wait_seconds=max_wait_seconds)["wait_seconds"])

    def reconcile(self, reservation_id: str, actual_input_tokens: int) -> None:
        """Replace an estimate with provider-reported input usage."""

        if actual_input_tokens < 0:
            return
        with _exclusive_file_lock(self.lock_path):
            state = self._read()
            for collection in ("tokens", "admission_history"):
                rows = list(state.get(collection, []))
                for item in rows:
                    if isinstance(item, list) and len(item) > 2 and str(item[2]) == str(reservation_id):
                        item[1] = int(actual_input_tokens)
                        break
                state[collection] = rows
            self._write(state)

    def record_tokens(self, count: int) -> None:
        """Compatibility hook for callers without pre-request reservations."""

        if count <= 0:
            return
        with _exclusive_file_lock(self.lock_path):
            now = float(self.clock())
            state = self._read()
            tokens = self._token_rows(state, now - self.config.window_seconds)
            tokens.append([now, int(count), "legacy-post-%d" % len(tokens)])
            state["tokens"] = tokens
            self._write(state)

    def respect_retry_after(self, value: Optional[str], *, default_seconds: float = 60.0) -> None:
        """Apply a shared cooldown; absent 429 headers use one full window."""

        now = float(self.clock())
        if not value:
            blocked_until = now + max(0.0, default_seconds)
        else:
            try:
                blocked_until = now + max(0.0, float(value))
            except ValueError:
                parsed = email.utils.parsedate_to_datetime(value)
                if parsed is None:
                    blocked_until = now + max(0.0, default_seconds)
                else:
                    blocked_until = parsed.timestamp()
        with _exclusive_file_lock(self.lock_path):
            state = self._read()
            state["blocked_until"] = max(float(state.get("blocked_until", 0.0)), blocked_until)
            self._write(state)


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            if "=" not in line:
                raise ExperimentError("invalid .env syntax on line %d" % line_number)
            name, value = line.split("=", 1)
            name, value = name.strip(), value.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ExperimentError("invalid .env variable name on line %d" % line_number)
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[name] = value
    return values


def _load_environment() -> List[str]:
    """Securely load the parent workspace .env with conflict detection."""

    path = _workspace_root() / ".env"
    if not path.is_file():
        raise ExperimentError("workspace .env file is missing")
    values = _parse_env_file(path)
    key = values.get("GEMINI_API_KEY", "")
    if not key:
        raise ExperimentError("GEMINI_API_KEY is missing or empty")
    if values.get("SPARTACUS_MODEL") != EXPERIMENT_MODEL:
        raise ExperimentError("SPARTACUS_MODEL must be exactly %s" % EXPERIMENT_MODEL)
    alternate = values.get("SPARTACUS_API_KEY")
    if alternate and alternate != key:
        raise ExperimentError("conflicting key values in workspace .env")
    for name in ("GEMINI_API_KEY", "SPARTACUS_API_KEY", "SPARTACUS_MODEL"):
        existing, incoming = os.environ.get(name), values.get(name)
        if existing and incoming and existing != incoming:
            raise ExperimentError("conflicting process-level %s" % name)
    user_config = Path.home() / ".config" / "spartacus" / "env"
    if user_config.is_file():
        configured = _parse_env_file(user_config)
        for name in ("GEMINI_API_KEY", "SPARTACUS_API_KEY", "SPARTACUS_MODEL"):
            if configured.get(name) and values.get(name) and configured[name] != values[name]:
                raise ExperimentError("conflicting user-level Spartacus %s" % name)
    os.environ["GEMINI_API_KEY"] = key
    os.environ["SPARTACUS_MODEL"] = EXPERIMENT_MODEL
    if alternate:
        os.environ["SPARTACUS_API_KEY"] = alternate
    return [key] + ([alternate] if alternate else [])


def _sanitize_text(text: Any, secrets: Sequence[str]) -> str:
    value = str(text)
    for secret in secrets:
        if secret:
            value = value.replace(secret, "<redacted>")
    value = re.sub(r"(?i)([?&]key=)[^&\s]+", r"\1<redacted>", value)
    value = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+\-/=]+", r"\1<redacted>", value)
    return re.sub(
        r"(?i)((?:gemini|spartacus|openai|anthropic)_api_key\s*[=:]\s*)[^\s,;]+",
        r"\1<redacted>", value,
    )


def _sanitize(value: Any, secrets: Sequence[str]) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, secrets) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value, secrets)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _sanitize_text(value, secrets)


def _safe_error(error: BaseException, secrets: Sequence[str]) -> str:
    return _sanitize_text("%s: %s" % (type(error).__name__, error), secrets)[:1000]


def _verifier_environment() -> Dict[str, str]:
    return {
        name: value for name, value in os.environ.items()
        if not any(marker in name.upper() for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
    }


class _EventLog:
    def __init__(self, path: Path, secrets: Sequence[str]) -> None:
        self.path, self.secrets = path, tuple(secrets)
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, kind: str, payload: Mapping[str, Any]) -> None:
        event = {
            "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "kind": kind, "payload": _sanitize(payload, self.secrets),
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()


def _metrics_from_events(run_dir: Path) -> Dict[str, int]:
    metrics = {"model_requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "tool_errors": 0}
    path = run_dir / "events.jsonl"
    if not path.is_file():
        return metrics
    requests, tools = set(), set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            payload = event.get("payload") or {}
            if event.get("kind") == "assistant":
                number = payload.get("request_number")
                if number not in requests:
                    requests.add(number)
                    usage = payload.get("usage") or {}
                    metrics["input_tokens"] += int(usage.get("input", 0))
                    metrics["output_tokens"] += int(usage.get("output", 0))
            elif event.get("kind") == "tool_start":
                tools.add(payload.get("tool_call_number"))
            elif event.get("kind") == "tool_end" and payload.get("is_error"):
                metrics["tool_errors"] += 1
    metrics["model_requests"], metrics["tool_calls"] = len(requests), len(tools)
    return metrics


def _source_identity() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    hashes = {}
    for name in ("minhash.py", "policy.py", "content.py"):
        path = Path(__file__).resolve().parent / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    commit = None
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True,
            text=True, timeout=10, check=False,
        )
        if done.returncode == 0:
            commit = done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"git_commit": commit, "sha256": hashes}


def _dataset_root(dataset: str) -> Path:
    if dataset not in DATASETS:
        raise ExperimentError("unknown dataset %r" % dataset)
    return Path(__file__).resolve().parent / "datasets" / dataset


def _public_tasks(dataset: str) -> List[Tuple[int, str, Path, Dict[str, Any]]]:
    tasks = []
    incoming = _dataset_root(dataset) / "env" / "incoming"
    for path in incoming.glob("*.json"):
        with path.open(encoding="utf-8") as stream:
            task = json.load(stream)
        tasks.append((int(task["seq"]), str(task["tid"]), path, task))
    return sorted(tasks, key=lambda item: (item[0], item[1]))


def _stage_public_task(dataset: str, tid: str, stage: Path) -> Dict[str, Any]:
    """Copy only public environment material and one incoming task."""

    source = _dataset_root(dataset) / "env"
    selected = [item for item in _public_tasks(dataset) if item[1] == tid]
    if len(selected) != 1:
        raise ExperimentError("unknown task %s/%s" % (dataset, tid))
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for child in source.iterdir():
        if child.name == "incoming":
            continue
        if child.name.casefold() in {"hidden", ".env"}:
            raise ExperimentError("forbidden public staging entry %s" % child.name)
        target = stage / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)
    shutil.copy2(selected[0][2], stage / "task.json")
    if any(path.name.casefold() == ".env" or "hidden" in path.parts for path in stage.rglob("*")):
        raise ExperimentError("credentials or hidden content entered task staging")
    return selected[0][3]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    values: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return values
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                values[str(value["task_id"])] = value
    return values


def _write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(dict(value), ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _verify(dataset: str, tid: str, answer_path: Path) -> Optional[int]:
    try:
        result = subprocess.run(
            [sys.executable, str(_dataset_root(dataset) / "verify.py"), "--tid", tid, "--answer", str(answer_path)],
            cwd=str(Path(__file__).resolve().parents[1]),
            env=_verifier_environment(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        return result.returncode
    except (OSError, subprocess.SubprocessError):
        return None


def _import_spartacus() -> Tuple[Any, Any, Any, Any]:
    spartacus_root = _workspace_root() / "Spartacus"
    if str(spartacus_root) not in sys.path:
        sys.path.insert(0, str(spartacus_root))
    from spartacus import Harness
    from spartacus import models, provider, security
    return Harness, models, provider, security


def _execute_model_task(
    dataset: str,
    tid: str,
    configuration: str,
    run_dir: Path,
    limits: ExperimentLimits,
    content_options: Mapping[str, Any],
    rate_limit: RateLimitConfig,
    rate_limit_state: Path,
) -> Dict[str, Any]:
    """Internal subprocess worker.  The parent enforces the hard wall timeout."""

    secrets = _load_environment()
    Harness, models, provider, security = _import_spartacus()
    if models.resolve(EXPERIMENT_MODEL) != (EXPERIMENT_MODEL, "gemini"):
        raise ExperimentError("required Gemini model routing failed")
    stage = run_dir / "_workspace"
    task = _stage_public_task(dataset, tid, stage)
    from .content import ContentReuseCache, wrap_tools

    content_enabled = configuration in {"content", "combined"}
    cache = ContentReuseCache(**dict(content_options)) if content_enabled else None
    events = _EventLog(run_dir / "events.jsonl", secrets)
    state = {
        "model_requests": 0, "http_attempts": 0, "input_tokens": 0,
        "output_tokens": 0, "tool_calls": 0, "tool_errors": 0,
        "rate_limit_wait_seconds": 0.0, "provider_execution_seconds": 0.0,
        "rpm_wait_seconds": 0.0, "tpm_wait_seconds": 0.0,
        "estimated_input_tokens_reserved": 0,
    }
    transcript: List[Dict[str, Any]] = []
    started = time.perf_counter()
    termination = "exception"
    error = None
    original_complete = provider.complete
    original_urlopen = provider.urllib.request.urlopen
    limiter = SharedRateLimiter(rate_limit_state, rate_limit)
    pending_request: Dict[str, Any] = {"estimated_tokens": 0, "reservations": []}

    def active_elapsed() -> float:
        return time.perf_counter() - started - float(state["rate_limit_wait_seconds"])

    def overall_remaining() -> float:
        return limits.overall_task_seconds - (time.perf_counter() - started)

    def counted_urlopen(*args: Any, **kwargs: Any) -> Any:
        admission = limiter.reserve(
            int(pending_request.get("estimated_tokens", 0)),
            max_wait_seconds=max(0.0, overall_remaining()),
        )
        waited = float(admission["wait_seconds"])
        state["rate_limit_wait_seconds"] += waited
        state["rpm_wait_seconds"] += float(admission["rpm_wait_seconds"])
        state["tpm_wait_seconds"] += float(admission["tpm_wait_seconds"])
        state["estimated_input_tokens_reserved"] += int(admission["estimated_tokens"])
        pending_request.setdefault("reservations", []).append(admission["reservation_id"])
        state["http_attempts"] += 1
        events.append("http_attempt", {
            "number": state["http_attempts"], "rate_limit_wait_seconds": waited,
            "rpm_wait_seconds": admission["rpm_wait_seconds"],
            "tpm_wait_seconds": admission["tpm_wait_seconds"],
            "estimated_input_tokens": admission["estimated_tokens"],
            "reservation_id": admission["reservation_id"],
        })
        provider_started = time.perf_counter()
        try:
            return original_urlopen(*args, **kwargs)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                limiter.respect_retry_after(
                    exc.headers.get("Retry-After") if exc.headers else None,
                    default_seconds=rate_limit.window_seconds,
                )
            raise
        finally:
            state["provider_execution_seconds"] += time.perf_counter() - provider_started

    def budgeted_complete(model: str, system: str, messages: List[Dict[str, Any]], tools: Any = None) -> Any:
        if time.perf_counter() - started >= limits.overall_task_seconds:
            raise ExperimentBudgetExceeded("safety_overall_time")
        if active_elapsed() >= limits.task_seconds:
            raise ExperimentBudgetExceeded("safety_active_time")
        if state["model_requests"] >= limits.provider_requests:
            raise ExperimentBudgetExceeded("safety_provider_requests")
        state["model_requests"] += 1
        pending_request["estimated_tokens"] = limiter.estimate_input_tokens(system, messages, tools)
        pending_request["reservations"] = []
        reply = original_complete(model, system, messages, tools)
        usage = reply.get("usage") or {}
        actual_input = int(usage.get("input", 0))
        state["input_tokens"] += actual_input
        state["output_tokens"] += int(usage.get("output", 0))
        reservations = pending_request.get("reservations") or []
        if reservations:
            limiter.reconcile(str(reservations[-1]), actual_input)
        if state["input_tokens"] > limits.input_tokens:
            raise ExperimentBudgetExceeded("safety_input_tokens")
        return reply

    def on_event(kind: str, payload: Mapping[str, Any]) -> None:
        if kind == "assistant":
            usage = payload.get("usage") or {}
            events.append("assistant", {
                "request_number": state["model_requests"],
                "usage": {"input": int(usage.get("input", 0)), "output": int(usage.get("output", 0))},
            })
        elif kind == "tool_start":
            state["tool_calls"] += 1
            events.append("tool_start", {
                "tool_call_number": state["tool_calls"], "name": payload.get("name"),
                "args": payload.get("args") or {},
            })
        elif kind == "tool_end":
            result = str(payload.get("result", ""))
            state["tool_errors"] += int(result.startswith(("ERROR:", "BLOCKED:")))
            call = payload.get("call") or {}
            events.append("tool_end", {
                "tool_call_number": state["tool_calls"], "name": call.get("name"),
                "args": call.get("args") or {}, "result": result,
                "is_error": result.startswith(("ERROR:", "BLOCKED:")),
            })

    try:
        events.append("run_start", {
            "dataset": dataset, "task_id": tid, "configuration": configuration,
            "model": EXPERIMENT_MODEL, "limits": limits.__dict__,
            "rate_limit": rate_limit.__dict__,
        })
        provider.urllib.request.urlopen = counted_urlopen
        provider.complete = budgeted_complete
        harness = Harness(
            workdir=str(stage), model=EXPERIMENT_MODEL, policy=security.Policy("yolo"),
            on_event=on_event, budget_tokens=600_000, max_turns=limits.max_turns,
            enable_subagents=False, persist=False,
        )
        harness.tools = {name: tool for name, tool in harness.tools.items() if name in EXPERIMENT_TOOLS}
        if set(harness.tools) != set(EXPERIMENT_TOOLS):
            raise ExperimentError("constrained tool set could not be constructed")
        if content_enabled and cache is not None:
            harness.tools = wrap_tools(harness.tools, cache)
            original_before_turn = harness._before_turn

            def before_turn(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                compacted = original_before_turn(messages)
                if compacted is not messages:
                    cache.invalidate_all("context_compaction")
                return compacted

            harness._before_turn = before_turn
        harness.run(EXPERIMENT_PROMPT)
        termination = (
            "turn_limit" if any(message.get("text") == "Turn limit reached; wrap up now." for message in harness.messages)
            else "normal"
        )
    except ExperimentBudgetExceeded as exc:
        termination = str(exc)
    except Exception as exc:  # sanitized below, and retained as an unsuccessful task
        error = _safe_error(exc, secrets)
        lowered = error.casefold()
        if "input_token_count" in lowered or "tokens per minute" in lowered or " tpm" in lowered:
            termination = "temporary_tpm_exhaustion"
        elif "per day" in lowered or "requests_per_day" in lowered or "daily" in lowered:
            termination = "daily_quota_exhaustion"
        else:
            termination = "exception"
    finally:
        provider.complete = original_complete
        provider.urllib.request.urlopen = original_urlopen

    answer_path = stage / "answer.json"
    answer = None
    if answer_path.is_file():
        try:
            with answer_path.open(encoding="utf-8") as stream:
                candidate = json.load(stream)
            if isinstance(candidate, dict):
                answer = candidate
        except (OSError, ValueError) as exc:
            error = error or _safe_error(exc, secrets)
    verifier_exit = _verify(dataset, tid, answer_path)
    if "harness" in locals():
        transcript = [
            {
                "role": message.get("role"), "name": message.get("name"),
                "text": message.get("text", ""),
                "tool_calls": [
                    {"name": call.get("name"), "args": call.get("args") or {}}
                    for call in message.get("tool_calls") or []
                ],
            }
            for message in harness.messages
        ]
    _write_json(run_dir / "transcript.json", _sanitize(transcript, secrets))
    if answer is not None:
        _write_json(run_dir / "answer.json", _sanitize(answer, secrets))
    content_metrics = cache.metrics.as_dict() if cache is not None else {
        "calls": 0, "eligible_calls": 0, "successful_compressions": 0,
        "exact_duplicate_compressions": 0, "original_output_chars": 0,
        "returned_output_chars": 0, "estimated_tool_output_tokens_saved": 0,
        "actual_provider_input_token_savings": None, "fallback_reasons": {},
        "lookup_seconds": 0.0, "difference_seconds": 0.0,
        "total_processing_seconds": 0.0,
    }
    if cache is not None:
        _write_json(
            run_dir / "content_events.json",
            _sanitize([event.__dict__ for event in cache.events], secrets),
        )
    infrastructure_failure = termination not in {"normal", "turn_limit"} or verifier_exit is None
    result = {
        "dataset": dataset, "configuration": configuration, "task_id": tid,
        "sequence": int(task["seq"]), "model": EXPERIMENT_MODEL,
        "verification": "PASS" if verifier_exit == 0 else "FAIL",
        "verifier_exit_code": verifier_exit, "answer": _sanitize(answer, secrets),
        "answer_source": "model", "termination_reason": termination,
        **state,
        "http_retries": max(0, state["http_attempts"] - state["model_requests"]),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "error": error, "infrastructure_failure": infrastructure_failure,
        "completed": not infrastructure_failure, "content": content_metrics,
        "limits": {
            "max_turns": limits.max_turns, "provider_requests": limits.provider_requests,
            "input_tokens": limits.input_tokens, "task_seconds": limits.task_seconds,
            "overall_task_seconds": limits.overall_task_seconds,
        },
        "rate_limit": rate_limit.__dict__,
        "advertised_tools": sorted(EXPERIMENT_TOOLS),
    }
    result["rate_limit_wait_seconds"] = round(float(state["rate_limit_wait_seconds"]), 6)
    result["rpm_wait_seconds"] = round(float(state["rpm_wait_seconds"]), 6)
    result["tpm_wait_seconds"] = round(float(state["tpm_wait_seconds"]), 6)
    result["provider_execution_seconds"] = round(float(state["provider_execution_seconds"]), 6)
    result["active_execution_seconds"] = round(result["elapsed_seconds"] - result["rate_limit_wait_seconds"], 6)
    result["local_processing_seconds"] = round(max(
        0.0, result["elapsed_seconds"] - result["rate_limit_wait_seconds"]
        - result["provider_execution_seconds"]
    ), 6)
    _write_json(run_dir / "result.json", result)
    events.append("run_end", result)
    shutil.rmtree(stage, ignore_errors=True)
    return result


def _worker_cli(payload_path: Path) -> int:
    with payload_path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    limits = ExperimentLimits(**payload["limits"])
    result = _execute_model_task(
        payload["dataset"], payload["task_id"], payload["configuration"],
        Path(payload["run_dir"]), limits, payload["content_options"],
        RateLimitConfig(**payload["rate_limit"]), Path(payload["rate_limit_state"]),
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _run_worker_subprocess(
    dataset: str,
    tid: str,
    configuration: str,
    run_dir: Path,
    limits: ExperimentLimits,
    content_options: Mapping[str, Any],
    rate_limit: RateLimitConfig,
    rate_limit_state: Path,
) -> Dict[str, Any]:
    secrets = _load_environment()
    payload_path = run_dir / "worker_payload.json"
    _write_json(payload_path, {
        "dataset": dataset, "task_id": tid, "configuration": configuration,
        "run_dir": str(run_dir), "limits": {
            "max_turns": limits.max_turns, "provider_requests": limits.provider_requests,
            "input_tokens": limits.input_tokens, "task_seconds": limits.task_seconds,
            "overall_task_seconds": limits.overall_task_seconds,
        },
        "content_options": dict(content_options),
        "rate_limit": rate_limit.__dict__, "rate_limit_state": str(rate_limit_state),
    })
    command = [sys.executable, "-m", "assignment2.policy", "_worker", str(payload_path)]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, timeout=limits.overall_task_seconds + 10, check=False,
        )
        result_path = run_dir / "result.json"
        if result_path.is_file():
            with result_path.open(encoding="utf-8") as stream:
                return json.load(stream)
        return {
            "dataset": dataset, "configuration": configuration, "task_id": tid,
            "verification": "FAIL", "verifier_exit_code": None,
            "termination_reason": "worker_exception", "model": EXPERIMENT_MODEL,
            "infrastructure_failure": True, "completed": False,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "error": _sanitize_text(
                completed.stderr or completed.stdout or "worker produced no result", secrets
            )[-1000:],
            "limits": limits.__dict__,
        }
    except subprocess.TimeoutExpired:
        metrics = _metrics_from_events(run_dir)
        http_attempts = 0
        events_path = run_dir / "events.jsonl"
        if events_path.is_file():
            with events_path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    http_attempts += int(event.get("kind") == "http_attempt")
        return {
            "dataset": dataset, "configuration": configuration, "task_id": tid,
            "verification": "FAIL", "verifier_exit_code": None,
            "termination_reason": "safety_overall_time", "model": EXPERIMENT_MODEL,
            "infrastructure_failure": True, "completed": False,
            **metrics, "http_attempts": http_attempts,
            "http_retries": max(0, http_attempts - int(metrics.get("model_requests", 0))),
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "error": "worker exceeded the configured overall wall-clock budget",
            "limits": limits.__dict__,
        }
    finally:
        shutil.rmtree(run_dir / "_workspace", ignore_errors=True)


def _aggregate(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    passes = sum(result.get("verification") == "PASS" for result in results)
    infrastructure = sum(bool(result.get("infrastructure_failure")) for result in results)
    completed = sum(bool(result.get("completed")) for result in results)
    model_requests = sum(int(result.get("model_requests", 0)) for result in results)
    content_compressions = sum(int((result.get("content") or {}).get("successful_compressions", 0)) for result in results)
    eligible_content = sum(int((result.get("content") or {}).get("eligible_calls", 0)) for result in results)
    task_reuses = sum(result.get("answer_source") == "task_reuse" for result in results)
    return {
        "records": len(results), "completed": completed, "verified_passes": passes,
        "verified_accuracy_all_records": passes / len(results) if results else 0.0,
        "infrastructure_failures": infrastructure,
        "model_requests": model_requests,
        "http_attempts": sum(int(result.get("http_attempts", 0)) for result in results),
        "http_retries": sum(int(result.get("http_retries", 0)) for result in results),
        "tool_calls": sum(int(result.get("tool_calls", 0)) for result in results),
        "input_tokens": sum(int(result.get("input_tokens", 0)) for result in results),
        "output_tokens": sum(int(result.get("output_tokens", 0)) for result in results),
        "wall_clock_task_seconds": sum(float(result.get("elapsed_seconds", 0)) for result in results),
        "rate_limit_wait_seconds": sum(float(result.get("rate_limit_wait_seconds", 0)) for result in results),
        "rpm_wait_seconds": sum(float(result.get("rpm_wait_seconds", 0)) for result in results),
        "tpm_wait_seconds": sum(float(result.get("tpm_wait_seconds", 0)) for result in results),
        "provider_execution_seconds": sum(float(result.get("provider_execution_seconds", 0)) for result in results),
        "active_execution_seconds": sum(float(result.get("active_execution_seconds", result.get("elapsed_seconds", 0))) for result in results),
        "local_processing_seconds": sum(float(result.get("local_processing_seconds", 0)) for result in results),
        "task_reuses": task_reuses,
        "task_reuse_rate": task_reuses / len(results) if results else 0.0,
        "content_compressions": content_compressions,
        "content_compression_rate": content_compressions / eligible_content if eligible_content else 0.0,
        "content_processing_seconds": sum(float((result.get("content") or {}).get("total_processing_seconds", 0)) for result in results),
        "estimated_tool_output_tokens_saved": sum(int((result.get("content") or {}).get("estimated_tool_output_tokens_saved", 0)) for result in results),
        "actual_provider_input_token_savings": None,
        "termination_reasons": dict(Counter(str(result.get("termination_reason")) for result in results)),
    }


def _is_persistent_service_failure(result: Mapping[str, Any]) -> bool:
    if not result.get("infrastructure_failure"):
        return False
    text = (str(result.get("error") or "") + " " + str(result.get("termination_reason") or "")).casefold()
    return any(marker in text for marker in (
        "http 429", "http 500", "http 502", "http 503", "http 529",
        "quota", "resource exhausted", "rate limit", "unreachable",
    ))


def _task_reuse_result(
    dataset: str,
    configuration: str,
    task: Mapping[str, Any],
    decision: ReuseDecision,
    run_dir: Path,
    limits: ExperimentLimits,
    lookup_seconds: float,
) -> Dict[str, Any]:
    stage = run_dir / "_workspace"
    _stage_public_task(dataset, str(task["tid"]), stage)
    answer_path = stage / "answer.json"
    _write_json(answer_path, decision.answer)
    verifier_exit = _verify(dataset, str(task["tid"]), answer_path)
    _write_json(run_dir / "answer.json", decision.answer)
    shutil.rmtree(stage, ignore_errors=True)
    return {
        "dataset": dataset, "configuration": configuration, "task_id": task["tid"],
        "sequence": int(task["seq"]), "model": EXPERIMENT_MODEL,
        "verification": "PASS" if verifier_exit == 0 else "FAIL",
        "verifier_exit_code": verifier_exit, "answer": decision.answer,
        "answer_source": "task_reuse", "task_reuse_source_id": decision.source_id,
        "task_reuse_similarity": decision.similarity, "task_lookup_seconds": lookup_seconds,
        "termination_reason": "task_reuse", "model_requests": 0, "http_attempts": 0,
        "http_retries": 0, "input_tokens": 0, "output_tokens": 0, "tool_calls": 0,
        "tool_errors": 0, "elapsed_seconds": lookup_seconds,
        "rate_limit_wait_seconds": 0.0, "provider_execution_seconds": 0.0,
        "rpm_wait_seconds": 0.0, "tpm_wait_seconds": 0.0,
        "active_execution_seconds": lookup_seconds, "local_processing_seconds": lookup_seconds,
        "error": None, "infrastructure_failure": verifier_exit is None,
        "completed": verifier_exit is not None,
        "content": {"calls": 0, "eligible_calls": 0, "successful_compressions": 0,
                    "total_processing_seconds": 0.0, "estimated_tool_output_tokens_saved": 0},
        "limits": limits.__dict__, "advertised_tools": sorted(EXPERIMENT_TOOLS),
    }


def _run_series(spec: Mapping[str, Any]) -> Dict[str, Any]:
    dataset = str(spec["dataset"])
    configuration = str(spec["configuration"])
    output_dir = Path(spec["output_dir"])
    limits = ExperimentLimits(**spec["limits"])
    content_options = spec["content_options"]
    rate_limit = RateLimitConfig(**spec["rate_limit"])
    rate_limit_state = output_dir / "rate_limit_state.json"
    resume = bool(spec["resume"])
    tasks = _public_tasks(dataset)[: spec["task_limit"] or None]
    series_dir = output_dir / configuration / dataset
    series_dir.mkdir(parents=True, exist_ok=True)
    results_path = series_dir / "results.jsonl"
    saved = _load_jsonl(results_path) if resume else {}
    history_path = _dataset_root(dataset) / "env" / "history.jsonl"
    index_started = time.perf_counter()
    reuse_policy = TaskReusePolicy.from_history_file(dataset, history_path) if configuration in {"task", "combined"} else None
    index_seconds = time.perf_counter() - index_started
    service_stop = output_dir / "STOP_SERVICE_ERRORS.json"

    for sequence, tid, _, task in tasks:
        if service_stop.exists():
            break
        old = saved.get(tid)
        if old and old.get("completed"):
            if reuse_policy is not None and old.get("verification") == "PASS" and isinstance(old.get("answer"), dict):
                reuse_policy.add_verified(task, old["answer"], verified=True, source_id=tid)
            continue
        run_dir = series_dir / ("seq%03d_%s" % (sequence, tid))
        run_dir.mkdir(parents=True, exist_ok=True)
        lookup_seconds = 0.0
        decision = None
        if reuse_policy is not None:
            lookup_started = time.perf_counter()
            decision = reuse_policy.decide(task)
            lookup_seconds = time.perf_counter() - lookup_started
        if decision is not None and decision.reuse:
            result = _task_reuse_result(dataset, configuration, task, decision, run_dir, limits, lookup_seconds)
        else:
            result = _run_worker_subprocess(
                dataset, tid, configuration, run_dir, limits, content_options,
                rate_limit, rate_limit_state,
            )
            result["task_lookup_seconds"] = lookup_seconds
            _write_json(run_dir / "result.json", result)
        saved[tid] = result
        if reuse_policy is not None and result.get("verification") == "PASS" and isinstance(result.get("answer"), dict):
            reuse_policy.add_verified(task, result["answer"], verified=True, source_id=tid)
        ordered = [saved[item[1]] for item in tasks if item[1] in saved]
        _write_jsonl(results_path, ordered)
        _write_json(series_dir / "summary.json", {
            "dataset": dataset, "configuration": configuration,
            "task_index_construction_seconds": index_seconds,
            "aggregate": _aggregate(ordered),
        })
        print(json.dumps({
            "progress": True, "dataset": dataset, "configuration": configuration,
            "task_id": tid, "sequence": sequence, "verification": result.get("verification"),
            "termination_reason": result.get("termination_reason"),
            "completed_records": len(ordered), "planned_records": len(tasks),
            "model_requests": result.get("model_requests", 0),
            "http_attempts": result.get("http_attempts", 0),
            "http_retries": result.get("http_retries", 0),
            "rate_limit_wait_seconds": result.get("rate_limit_wait_seconds", 0),
        }), flush=True)
        # One logical Gemini request already exhausted Spartacus's bounded
        # retry loop before these errors surface.  Share a stop marker across
        # concurrent series to avoid repeatedly consuming quota.
        if _is_persistent_service_failure(result):
            _write_json(service_stop, {
                "dataset": dataset, "configuration": configuration, "task_id": tid,
                "reason": result.get("error") or result.get("termination_reason"),
            })
            break
    ordered = [saved[item[1]] for item in tasks if item[1] in saved]
    return {
        "dataset": dataset, "configuration": configuration,
        "task_index_construction_seconds": index_seconds,
        "task_lookup_seconds": sum(float(item.get("task_lookup_seconds", 0)) for item in ordered),
        "aggregate": _aggregate(ordered),
    }


def experiment_plan(
    datasets: Sequence[str],
    configurations: Sequence[str],
    *,
    task_limit: Optional[int],
    seed: int,
    limits: ExperimentLimits,
    rate_limit: RateLimitConfig = RateLimitConfig(),
) -> Dict[str, Any]:
    """Return the exact deterministic workload without loading credentials."""

    series = []
    for configuration in configurations:
        for dataset in datasets:
            tasks = _public_tasks(dataset)[: task_limit or None]
            series.append({
                "configuration": configuration, "dataset": dataset,
                "tasks": [{"sequence": seq, "task_id": tid} for seq, tid, _, _ in tasks],
                "count": len(tasks),
            })
    return {
        "dry_run": True, "model": EXPERIMENT_MODEL, "prompt": EXPERIMENT_PROMPT,
        "seed": seed, "limits": limits.__dict__, "series": series,
        "rate_limit": rate_limit.__dict__,
        "implementation": _source_identity(),
        "total_task_executions": sum(item["count"] for item in series),
        "subagents": False, "persistent_sessions": False,
        "advertised_tools": sorted(EXPERIMENT_TOOLS),
    }


def run_experiments(
    datasets: Sequence[str],
    configurations: Sequence[str],
    output_dir: Path,
    *,
    task_limit: Optional[int] = 3,
    seed: int = 580,
    limits: ExperimentLimits = ExperimentLimits(),
    concurrency: int = 1,
    resume: bool = False,
    dry_run: bool = False,
    content_options: Optional[Mapping[str, Any]] = None,
    rate_limit: RateLimitConfig = RateLimitConfig(),
) -> Dict[str, Any]:
    """Run or describe isolated configuration/dataset experiment series."""

    unknown_datasets = set(datasets) - DATASETS
    unknown_configurations = set(configurations) - set(EXPERIMENT_CONFIGURATIONS)
    if unknown_datasets or unknown_configurations:
        raise ExperimentError("unknown datasets or configurations")
    if len(set(datasets)) != len(datasets) or len(set(configurations)) != len(configurations):
        raise ExperimentError("dataset and configuration selections must not contain duplicates")
    if concurrency < 1:
        raise ExperimentError("concurrency must be positive")
    if task_limit is not None and task_limit < 1:
        raise ExperimentError("pilot task limit must be positive")
    random.seed(seed)
    if dry_run:
        return experiment_plan(
            datasets, configurations, task_limit=task_limit, seed=seed,
            limits=limits, rate_limit=rate_limit,
        )
    _load_environment()
    options = dict(content_options or {})
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": EXPERIMENT_MODEL, "prompt": EXPERIMENT_PROMPT,
        "datasets": list(datasets), "configurations": list(configurations),
        "task_limit": task_limit, "seed": seed, "limits": limits.__dict__,
        "concurrency": concurrency, "resume": resume,
        "subagents": False, "persistent_sessions": False,
        "advertised_tools": sorted(EXPERIMENT_TOOLS),
        "content_options": options,
        "rate_limit": rate_limit.__dict__,
        "implementation": _source_identity(),
    }
    configuration_path = output_dir / "configuration.json"
    if configuration_path.exists():
        if not resume:
            raise ExperimentError("output directory already contains an experiment; use --resume or a new directory")
        with configuration_path.open(encoding="utf-8") as stream:
            previous = json.load(stream)
        stable_keys = (
            "model", "prompt", "configurations", "seed",
            "limits", "concurrency", "subagents", "persistent_sessions", "advertised_tools", "content_options",
            "implementation",
            "rate_limit",
        )
        if any(previous.get(key) != metadata.get(key) for key in stable_keys):
            raise ExperimentError("resume configuration does not match the existing experiment")
        previous_datasets = list(previous.get("datasets") or [])
        if not set(previous_datasets).issubset(set(datasets)):
            raise ExperimentError("resume may add datasets but may not remove previously planned datasets")
        previous_limit = previous.get("task_limit")
        if previous_limit is None and task_limit is not None:
            raise ExperimentError("resume may extend task scope but may not shrink a full experiment")
        if previous_limit is not None and task_limit is not None and task_limit < previous_limit:
            raise ExperimentError("resume task limit may only increase")
        metadata["created_utc"] = previous.get("created_utc", metadata["created_utc"])
        metadata["last_updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        metadata["scope_history"] = list(previous.get("scope_history") or []) + [{
            "datasets": previous.get("datasets"), "task_limit": previous_limit,
        }]
        _write_json(configuration_path, metadata)
    else:
        _write_json(configuration_path, metadata)
    specs = [
        {
            "dataset": dataset, "configuration": configuration,
            "output_dir": str(output_dir), "task_limit": task_limit,
            "limits": limits.__dict__, "content_options": options, "resume": resume,
            "rate_limit": rate_limit.__dict__,
        }
        for configuration in configurations for dataset in datasets
    ]
    if concurrency == 1:
        summaries = [_run_series(spec) for spec in specs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=concurrency) as executor:
            summaries = list(executor.map(_run_series, specs))
    final = {"configuration": metadata, "series": summaries}
    _write_json(output_dir / "summary.json", final)
    return final


def _split_option(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def experiment_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Assignment 2 experimental runner")
    subparsers = parser.add_subparsers(dest="command", required=True)
    worker_parser = subparsers.add_parser("_worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("payload")
    run_parser = subparsers.add_parser("experiment")
    run_parser.add_argument("--datasets", default=",".join(sorted(DATASETS)))
    run_parser.add_argument("--configurations", default=",".join(EXPERIMENT_CONFIGURATIONS))
    run_parser.add_argument("--output", default=str(_workspace_root() / "experiment_results"))
    run_parser.add_argument("--pilot-limit", type=int, default=3)
    run_parser.add_argument("--full", action="store_true")
    run_parser.add_argument("--seed", type=int, default=580)
    run_parser.add_argument("--concurrency", type=int, default=1)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--max-turns", type=int, default=120)
    run_parser.add_argument("--max-provider-requests", type=int, default=40)
    run_parser.add_argument("--max-input-tokens", type=int, default=500_000)
    run_parser.add_argument("--max-task-seconds", type=int, default=180)
    run_parser.add_argument("--max-overall-task-seconds", type=int, default=900)
    run_parser.add_argument("--requests-per-minute", type=int, default=12)
    run_parser.add_argument("--tokens-per-minute", type=int, default=0)
    run_parser.add_argument("--requests-per-day", type=int, default=0)
    run_parser.add_argument("--content-threshold", type=float, default=0.85)
    run_parser.add_argument("--content-min-chars", type=int, default=600)
    run_parser.add_argument("--content-min-savings", type=int, default=120)
    args = parser.parse_args(argv)
    if args.command == "_worker":
        return _worker_cli(Path(args.payload))
    limits = ExperimentLimits(
        args.max_turns, args.max_provider_requests,
        args.max_input_tokens, args.max_task_seconds, args.max_overall_task_seconds,
    )
    rate_limit = RateLimitConfig(
        requests_per_minute=args.requests_per_minute,
        tokens_per_minute=args.tokens_per_minute,
        requests_per_day=args.requests_per_day,
    )
    result = run_experiments(
        _split_option(args.datasets), _split_option(args.configurations), Path(args.output),
        task_limit=None if args.full else args.pilot_limit,
        seed=args.seed, limits=limits, concurrency=args.concurrency,
        resume=args.resume, dry_run=args.dry_run,
        rate_limit=rate_limit,
        content_options={
            "threshold": args.content_threshold,
            "min_output_chars": args.content_min_chars,
            "min_savings_chars": args.content_min_savings,
        },
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(experiment_main())
