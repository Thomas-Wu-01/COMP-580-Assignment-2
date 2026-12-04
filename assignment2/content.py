"""Trajectory-local, lossless tool-output reuse for Assignment 2.

The original Spartacus tool always runs.  Eligible textual results are then
compared with earlier *complete* results in the same trajectory using the
assignment's MinHash/LSH implementation.  A result is replaced only when an
unambiguous reference plus an exact line delta is materially shorter.

No LLM participates in compression.  The delta format is deliberately simple:
zero-based half-open spans in the base output are deleted or replaced by exact
``splitlines(keepends=True)`` strings.  :func:`reconstruct_delta` is the inverse
used by the offline tests.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import difflib
import json
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .minhash import DEFAULT_BANDS, LSHIndex


DEFAULT_CONTENT_THRESHOLD = 0.85
DEFAULT_MIN_OUTPUT_CHARS = 600
DEFAULT_MIN_SAVINGS_CHARS = 120
DEFAULT_ELIGIBLE_TOOLS = frozenset({"read_file", "grep", "list_files"})


@dataclass(frozen=True)
class DeltaEdit:
    """One exact edit against a half-open line range in the base output."""

    op: str
    start: int
    stop: int
    lines: Tuple[str, ...] = ()


@dataclass
class ContentEntry:
    reference_id: str
    tool_name: str
    identity: str
    original: str
    available: bool = True
    returned_complete: bool = True


@dataclass(frozen=True)
class ContentEvent:
    reference_id: Optional[str]
    base_reference_id: Optional[str]
    tool_name: str
    identity: str
    original_chars: int
    returned_chars: int
    candidate_similarity: Optional[float]
    compressed: bool
    exact_duplicate: bool
    fallback_reason: Optional[str]
    lookup_seconds: float
    difference_seconds: float
    total_seconds: float
    estimated_tool_output_tokens_saved: int


@dataclass
class ContentMetrics:
    calls: int = 0
    eligible_calls: int = 0
    original_output_chars: int = 0
    returned_output_chars: int = 0
    successful_compressions: int = 0
    exact_duplicate_compressions: int = 0
    lookup_seconds: float = 0.0
    difference_seconds: float = 0.0
    total_processing_seconds: float = 0.0
    estimated_tool_output_tokens_saved: int = 0
    # Provider input usage is measured by the runner.  It cannot be causally
    # attributed to this layer from a single run, so this remains explicit.
    actual_provider_input_token_savings: Optional[int] = None
    fallback_reasons: Counter = field(default_factory=Counter)

    def as_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["fallback_reasons"] = dict(sorted(self.fallback_reasons.items()))
        return value


def make_delta(base: str, current: str) -> Tuple[DeltaEdit, ...]:
    """Return exact line edits that transform *base* into *current*."""

    left = base.splitlines(keepends=True)
    right = current.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits.append(DeltaEdit(tag, i1, i2, tuple(right[j1:j2])))
    return tuple(edits)


def reconstruct_delta(base: str, edits: Sequence[DeltaEdit]) -> str:
    """Apply :func:`make_delta` edits and return the exact current output."""

    source = base.splitlines(keepends=True)
    output: List[str] = []
    cursor = 0
    for edit in edits:
        if edit.op not in {"replace", "delete", "insert"}:
            raise ValueError("unknown delta operation %r" % edit.op)
        if edit.start < cursor or edit.stop < edit.start or edit.stop > len(source):
            raise ValueError("invalid or overlapping delta span")
        if edit.op == "insert" and edit.start != edit.stop:
            raise ValueError("insert spans must be empty")
        output.extend(source[cursor:edit.start])
        if edit.op != "delete":
            output.extend(edit.lines)
        cursor = edit.stop
    output.extend(source[cursor:])
    return "".join(output)


def _delta_json(edits: Sequence[DeltaEdit]) -> str:
    serial = [
        {"op": edit.op, "a": [edit.start, edit.stop], "lines": list(edit.lines)}
        for edit in edits
    ]
    return json.dumps(serial, ensure_ascii=False, separators=(",", ":"))


class ContentReuseCache:
    """One trajectory's complete-output cache, LSH index, and telemetry."""

    def __init__(
        self,
        *,
        threshold: float = DEFAULT_CONTENT_THRESHOLD,
        bands: int = DEFAULT_BANDS,
        min_output_chars: int = DEFAULT_MIN_OUTPUT_CHARS,
        min_savings_chars: int = DEFAULT_MIN_SAVINGS_CHARS,
        eligible_tools: Iterable[str] = DEFAULT_ELIGIBLE_TOOLS,
    ) -> None:
        if min_output_chars < 0 or min_savings_chars < 0:
            raise ValueError("content size and savings limits must be non-negative")
        self.threshold = float(threshold)
        self.min_output_chars = int(min_output_chars)
        self.min_savings_chars = int(min_savings_chars)
        self.eligible_tools = frozenset(eligible_tools)
        self.index = LSHIndex(bands=bands, similarity_threshold=self.threshold)
        self.entries: Dict[str, ContentEntry] = {}
        self.events: List[ContentEvent] = []
        self.metrics = ContentMetrics()
        self._next_id = 1

    @staticmethod
    def tool_identity(tool_name: str, arguments: Mapping[str, Any]) -> str:
        """Return an unambiguous, deterministic tool and argument identity."""

        return "%s(%s)" % (
            tool_name,
            json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )

    def _new_id(self) -> str:
        value = "O%06d" % self._next_id
        self._next_id += 1
        return value

    @staticmethod
    def _complete_output(reference_id: str, identity: str, original: str) -> str:
        """Label a complete base so its later reference ID is already visible."""

        return (
            "[CONTENT_OUTPUT id=%s complete=true identity=%s]\n"
            "%s"
            % (reference_id, identity, original)
        )

    def _fallback(
        self,
        tool_name: str,
        identity: str,
        original: str,
        reason: str,
        started: float,
        lookup: float = 0.0,
        difference: float = 0.0,
        candidate_similarity: Optional[float] = None,
        index_complete: bool = False,
    ) -> str:
        reference_id = None
        returned = original
        if index_complete and original:
            reference_id = self._new_id()
            entry = ContentEntry(reference_id, tool_name, identity, original)
            self.entries[reference_id] = entry
            self.index.add(reference_id, original, payload=entry)
            returned = self._complete_output(reference_id, identity, original)
        total = time.perf_counter() - started
        self.metrics.fallback_reasons[reason] += 1
        self.metrics.returned_output_chars += len(returned)
        self.metrics.lookup_seconds += lookup
        self.metrics.difference_seconds += difference
        self.metrics.total_processing_seconds += total
        self.events.append(ContentEvent(
            reference_id, None, tool_name, identity, len(original), len(returned),
            candidate_similarity, False, False, reason, lookup, difference,
            total, 0,
        ))
        return returned

    def process(self, tool_name: str, arguments: Mapping[str, Any], output: Any) -> str:
        """Return original tool text or a safe, shorter reference plus exact delta."""

        started = time.perf_counter()
        original = str(output)
        identity = self.tool_identity(tool_name, arguments)
        self.metrics.calls += 1
        self.metrics.original_output_chars += len(original)
        if tool_name not in self.eligible_tools:
            return self._fallback(tool_name, identity, original, "ineligible_tool", started)
        self.metrics.eligible_calls += 1
        if original.startswith(("ERROR:", "BLOCKED:")):
            return self._fallback(tool_name, identity, original, "error_or_blocked", started)
        if not original:
            return self._fallback(tool_name, identity, original, "empty_output", started)
        if len(original) < self.min_output_chars:
            return self._fallback(tool_name, identity, original, "short_output", started)

        lookup_started = time.perf_counter()
        matches = self.index.query(original, threshold=self.threshold)
        lookup = time.perf_counter() - lookup_started
        matches = [
            match for match in matches
            if isinstance(match.payload, ContentEntry)
            and match.payload.available
            and match.payload.returned_complete
            and match.payload.tool_name == tool_name
        ]
        if not matches:
            return self._fallback(
                tool_name, identity, original, "no_candidate", started,
                lookup=lookup, index_complete=True,
            )
        best = matches[0]
        base: ContentEntry = best.payload
        exact = original == base.original
        difference_started = time.perf_counter()
        edits = () if exact else make_delta(base.original, original)
        if not exact and reconstruct_delta(base.original, edits) != original:
            difference = time.perf_counter() - difference_started
            return self._fallback(
                tool_name, identity, original, "delta_validation_failed", started,
                lookup, difference, best.similarity, index_complete=True,
            )
        current_id = self._new_id()
        header = (
            "[CONTENT_REUSE current=%s base=%s]\n"
            "Earlier complete output: %s; %s\n"
            % (current_id, base.reference_id, base.reference_id, base.identity)
        )
        if exact:
            returned = header + "Exact duplicate; content is byte-for-byte identical.\n[/CONTENT_REUSE]"
        else:
            returned = (
                header
                + "Exact line delta JSON; apply zero-based half-open base spans in order:\n"
                + _delta_json(edits)
                + "\n[/CONTENT_REUSE]"
            )
        difference = time.perf_counter() - difference_started
        savings = len(original) - len(returned)
        if savings < self.min_savings_chars:
            return self._fallback(
                tool_name, identity, original, "insufficient_savings", started,
                lookup, difference, best.similarity, index_complete=True,
            )

        total = time.perf_counter() - started
        estimated_tokens = max(0, math.ceil(len(original) / 4) - math.ceil(len(returned) / 4))
        # Store metadata for diagnostics, but do not index this output: its full
        # content was not returned to the model, so using it as a later base
        # would create an unsafe reference chain.
        self.entries[current_id] = ContentEntry(
            current_id, tool_name, identity, original,
            available=True, returned_complete=False,
        )
        self.metrics.successful_compressions += 1
        self.metrics.exact_duplicate_compressions += int(exact)
        self.metrics.returned_output_chars += len(returned)
        self.metrics.lookup_seconds += lookup
        self.metrics.difference_seconds += difference
        self.metrics.total_processing_seconds += total
        self.metrics.estimated_tool_output_tokens_saved += estimated_tokens
        self.events.append(ContentEvent(
            current_id, base.reference_id, tool_name, identity, len(original), len(returned),
            best.similarity, True, exact, None, lookup, difference, total,
            estimated_tokens,
        ))
        return returned

    def invalidate(self, reference_id: str, reason: str = "reference_invalidated") -> bool:
        """Make one earlier complete output unavailable for future references."""

        entry = self.entries.get(reference_id)
        if entry is None or not entry.available:
            return False
        entry.available = False
        self.index.remove(reference_id)
        self.metrics.fallback_reasons[reason] += 1
        return True

    def invalidate_all(self, reason: str = "context_compaction") -> int:
        """Invalidate every base after context compaction or transcript loss."""

        count = 0
        for reference_id in list(self.entries):
            count += int(self.invalidate(reference_id, reason))
        return count

    def get_entry(self, reference_id: str) -> Optional[ContentEntry]:
        return self.entries.get(reference_id)


class WrappedTool:
    """Spartacus-compatible tool proxy retaining the original spec and behavior."""

    def __init__(self, original: Any, cache: ContentReuseCache) -> None:
        self.original = original
        self.cache = cache
        self.name = original.name
        self.spec = original.spec

    def run(self, **arguments: Any) -> str:
        result = self.original.run(**arguments)
        return self.cache.process(self.name, arguments, result)


def wrap_tools(
    tools: Mapping[str, Any],
    cache: ContentReuseCache,
    *,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Return a tool mapping suitable for ``Harness.tools``.

    Disabled mode returns an ordinary shallow copy whose tool results are
    exactly the original results.  Enabled mode wraps every tool; ineligible
    tools still execute normally and are returned unchanged.
    """

    if not enabled:
        return dict(tools)
    return {name: WrappedTool(tool, cache) for name, tool in tools.items()}
