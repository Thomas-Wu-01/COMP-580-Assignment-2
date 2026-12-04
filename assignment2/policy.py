"""Conservative task-level answer reuse for all ten Assignment 2 datasets.

This module uses :mod:`assignment2.minhash` only to retrieve and rank candidates.
It never treats text similarity as proof of equivalence: every candidate must
also pass the answer-critical rules published in that dataset's README and
INSTRUCTIONS.md.  History is treated as verified input.  Runtime answers may
be added only by explicitly passing ``verified=True`` after the original
verifier has accepted them.

The experiment harness (Spartacus execution, rate limiting, checkpoints and
the command line) lives in :mod:`assignment2.runner`, not in this module.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata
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


if __name__ == "__main__":  # keeps ``python -m assignment2.policy experiment ...`` working
    from assignment2.runner import experiment_main

    raise SystemExit(experiment_main())
