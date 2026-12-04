"""Deterministic, standard-library MinHash and locality-sensitive hashing.

The assignment fixes the signature width at 128.  Text is NFKC-normalised,
case-folded, split into Unicode alphanumeric words, and represented by the set
of consecutive three-word shingles.  Empty and shorter-than-three-word inputs
have no shingles and are deliberately never indexed or matched.

Each shingle is mapped deterministically into the Mersenne prime field
``p = 2**61 - 1``.  The 128 hash functions are the universal family

    h_i(x) = (a_i * x + b_i) mod p,

where non-zero ``a_i`` and ``b_i`` are derived from SHA-256(seed, i).  A
signature coordinate is the minimum value of its hash function over all
distinct shingles.  Its agreement rate is the usual Jaccard estimator.

The LSH default is 64 bands of 2 rows (64 * 2 = 128).  Two signatures with
similarity ``s`` become candidates with probability ``1 - (1 - s**2)**64``.
This intentionally broad candidate stage has an approximate knee at
``(1 / 64)**(1 / 2) = 0.125``; callers must apply a separate similarity
threshold and semantic safety checks.  Both band count and that final
threshold are configurable.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import struct
import unicodedata
from typing import Any, Dict, FrozenSet, Hashable, Iterable, List, Optional, Sequence, Set, Tuple


NUM_HASHES = 128
SHINGLE_SIZE = 3
DEFAULT_BANDS = 64
DEFAULT_SIMILARITY_THRESHOLD = 0.50
_PRIME = (1 << 61) - 1
_EMPTY_VALUE = _PRIME
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

Signature = Tuple[int, ...]


def tokenize(text: Any) -> Tuple[str, ...]:
    """Return deterministic Unicode alphanumeric word tokens for *text*."""

    normalised = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return tuple(_WORD_RE.findall(normalised))


def word_shingles(text: Any, size: int = SHINGLE_SIZE) -> FrozenSet[str]:
    """Return the set of consecutive ``size``-word shingles in *text*.

    Duplicate shingles collapse naturally because Jaccard and MinHash operate
    on sets.  Inputs with fewer than ``size`` tokens return an empty set.
    """

    if size <= 0:
        raise ValueError("shingle size must be positive")
    words = tokenize(text)
    return frozenset(" ".join(words[i : i + size]) for i in range(len(words) - size + 1))


def exact_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    """Return exact set Jaccard, treating two empty sets as similarity zero."""

    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


class MinHasher:
    """Generate deterministic 128-coordinate MinHash signatures."""

    def __init__(self, num_hashes: int = NUM_HASHES, seed: str = "comp580-assignment2-v1") -> None:
        if num_hashes != NUM_HASHES:
            raise ValueError("this assignment requires exactly 128 hash functions")
        self.num_hashes = num_hashes
        self.seed = str(seed)
        self._coefficients = tuple(self._coefficient(i) for i in range(num_hashes))

    def _coefficient(self, index: int) -> Tuple[int, int]:
        material = (self.seed + "\0" + str(index)).encode("utf-8")
        digest = hashlib.sha256(material).digest()
        a = int.from_bytes(digest[:16], "big") % (_PRIME - 1) + 1
        b = int.from_bytes(digest[16:], "big") % _PRIME
        return a, b

    @staticmethod
    def _shingle_value(shingle: str) -> int:
        digest = hashlib.sha256(shingle.encode("utf-8")).digest()
        return int.from_bytes(digest, "big") % _PRIME

    def signature(self, shingles: Iterable[str]) -> Signature:
        """Return a signature for an iterable of shingles.

        An empty set is represented by 128 sentinel coordinates.  Public
        similarity and LSH methods recognize this sentinel as non-matchable.
        """

        values = {self._shingle_value(str(shingle)) for shingle in shingles}
        if not values:
            return (_EMPTY_VALUE,) * self.num_hashes
        return tuple(min((a * value + b) % _PRIME for value in values) for a, b in self._coefficients)

    def signature_text(self, text: Any) -> Signature:
        """Tokenize, three-shingle, and sign *text*."""

        return self.signature(word_shingles(text))


def is_empty_signature(signature: Sequence[int]) -> bool:
    """Return whether *signature* represents an empty shingle set."""

    return len(signature) == NUM_HASHES and all(value == _EMPTY_VALUE for value in signature)


def estimated_jaccard(left: Sequence[int], right: Sequence[int]) -> float:
    """Estimate Jaccard as coordinate agreement across two signatures."""

    if len(left) != NUM_HASHES or len(right) != NUM_HASHES:
        raise ValueError("both signatures must contain exactly 128 coordinates")
    if is_empty_signature(left) or is_empty_signature(right):
        return 0.0
    return sum(a == b for a, b in zip(left, right)) / float(NUM_HASHES)


@dataclass(frozen=True)
class LSHMatch:
    """A ranked candidate returned by :class:`LSHIndex`."""

    key: Hashable
    similarity: float
    payload: Any = None


class LSHIndex:
    """In-memory banded LSH index for deterministic MinHash signatures."""

    def __init__(
        self,
        *,
        bands: int = DEFAULT_BANDS,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        hasher: Optional[MinHasher] = None,
    ) -> None:
        if bands <= 0 or NUM_HASHES % bands:
            raise ValueError("bands must be a positive divisor of 128")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.bands = bands
        self.rows = NUM_HASHES // bands
        self.similarity_threshold = similarity_threshold
        self.hasher = hasher or MinHasher()
        self._buckets: Dict[Tuple[int, bytes], Set[Hashable]] = {}
        self._signatures: Dict[Hashable, Signature] = {}
        self._payloads: Dict[Hashable, Any] = {}

    def _band_keys(self, signature: Signature) -> Iterable[Tuple[int, bytes]]:
        for band in range(self.bands):
            start = band * self.rows
            packed = b"".join(struct.pack(">Q", value) for value in signature[start : start + self.rows])
            yield band, hashlib.sha256(packed).digest()

    def add(self, key: Hashable, text: Any, payload: Any = None) -> Signature:
        """Sign and index non-empty *text* under *key*; return its signature."""

        return self.add_signature(key, self.hasher.signature_text(text), payload)

    def add_signature(self, key: Hashable, signature: Sequence[int], payload: Any = None) -> Signature:
        """Index a precomputed signature.  Empty signatures are stored but not bucketed."""

        signature_tuple = tuple(signature)
        if len(signature_tuple) != NUM_HASHES:
            raise ValueError("signature must contain exactly 128 coordinates")
        self.remove(key)
        self._signatures[key] = signature_tuple
        self._payloads[key] = payload
        if not is_empty_signature(signature_tuple):
            for bucket in self._band_keys(signature_tuple):
                self._buckets.setdefault(bucket, set()).add(key)
        return signature_tuple

    def remove(self, key: Hashable) -> None:
        """Remove *key* if present."""

        signature = self._signatures.pop(key, None)
        self._payloads.pop(key, None)
        if signature is None or is_empty_signature(signature):
            return
        for bucket in self._band_keys(signature):
            members = self._buckets.get(bucket)
            if members is not None:
                members.discard(key)
                if not members:
                    del self._buckets[bucket]

    def candidate_keys(self, signature: Sequence[int]) -> Set[Hashable]:
        """Return keys sharing at least one band with a non-empty signature."""

        signature_tuple = tuple(signature)
        if len(signature_tuple) != NUM_HASHES:
            raise ValueError("signature must contain exactly 128 coordinates")
        if is_empty_signature(signature_tuple):
            return set()
        found: Set[Hashable] = set()
        for bucket in self._band_keys(signature_tuple):
            found.update(self._buckets.get(bucket, ()))
        return found

    def query_signature(
        self,
        signature: Sequence[int],
        *,
        threshold: Optional[float] = None,
        limit: Optional[int] = None,
    ) -> List[LSHMatch]:
        """Retrieve via LSH, then threshold and rank by estimated Jaccard."""

        cutoff = self.similarity_threshold if threshold is None else threshold
        if not 0.0 <= cutoff <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        signature_tuple = tuple(signature)
        matches = [
            LSHMatch(key, estimated_jaccard(signature_tuple, self._signatures[key]), self._payloads.get(key))
            for key in self.candidate_keys(signature_tuple)
        ]
        matches = [match for match in matches if match.similarity >= cutoff]
        matches.sort(key=lambda match: (-match.similarity, type(match.key).__name__, repr(match.key)))
        return matches[:limit] if limit is not None else matches

    def query(self, text: Any, *, threshold: Optional[float] = None, limit: Optional[int] = None) -> List[LSHMatch]:
        """Sign *text* and return its ranked LSH candidates."""

        return self.query_signature(self.hasher.signature_text(text), threshold=threshold, limit=limit)

    def __len__(self) -> int:
        return len(self._signatures)


def lsh_candidate_probability(similarity: float, bands: int = DEFAULT_BANDS) -> float:
    """Return ``1 - (1 - s**rows)**bands`` for the configured banding."""

    if bands <= 0 or NUM_HASHES % bands or not 0.0 <= similarity <= 1.0:
        raise ValueError("invalid similarity or band count")
    rows = NUM_HASHES // bands
    return 1.0 - math.pow(1.0 - math.pow(similarity, rows), bands)
