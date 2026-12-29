"""High-level, batch-first dataset deduplication."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from os import PathLike
from threading import Lock
from time import perf_counter
from typing import Generic, Literal, TypeVar

from ._native import (
    ClosedIndexError,
    ConfigurationError,
    PariError,
    StorageError,
    _DedupeEngine,
)

T = TypeVar("T")
ReadableBuffer = bytes | bytearray | memoryview
FeatureExtractor = Callable[[T], Iterable[ReadableBuffer]]
ExactVerifier = Callable[[T, T], bool]
RepresentativeSelector = Callable[[Sequence[T]], T]
Backend = Literal["memory", "local"]
PathInput = str | PathLike[str]


class DedupeError(PariError):  # type: ignore[misc]
    """Base class for high-level deduplication errors."""


class InvalidRepresentativeError(DedupeError):
    """A representative callback returned an object outside its group."""


class ProgressCancelledError(DedupeError):
    """A progress callback cancelled ingestion after a completed batch."""

    def __init__(self, completed: int) -> None:
        super().__init__(f"progress callback cancelled after {completed} items")
        self.completed = completed


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """One exact batch-level progress observation."""

    phase: Literal["dedupe_index"]
    completed: int
    total: int | None
    batch_size: int
    elapsed_seconds: float
    items_per_second: float
    final: bool


ProgressCallback = Callable[[ProgressEvent], bool | None]


def _validate_min_similarity(min_similarity: float | None) -> None:
    if min_similarity is None:
        return
    if (
        isinstance(min_similarity, bool)
        or not isinstance(min_similarity, (int, float))
        or not 0.0 <= float(min_similarity) <= 1.0
    ):
        raise ConfigurationError(
            "min_similarity must be a finite number in [0, 1] or None"
        )


def _validate_progress(progress: ProgressCallback | None) -> None:
    if progress is not None and not callable(progress):
        raise ConfigurationError("progress must be callable or None")


@dataclass(frozen=True, slots=True)
class DuplicateGroup(Generic[T]):
    """One deterministic connected component of duplicate records."""

    representative: T
    members: tuple[T, ...]
    representative_index: int
    member_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DeduplicationResult(Generic[T]):
    """Duplicate groups plus deterministic input-order keep/drop partitions."""

    groups: tuple[DuplicateGroup[T], ...]
    kept: tuple[T, ...]
    dropped: tuple[T, ...]
    kept_indices: tuple[int, ...]
    dropped_indices: tuple[int, ...]

    @property
    def group_count(self) -> int:
        """Return the number of non-singleton duplicate groups."""

        return len(self.groups)

    @property
    def duplicate_count(self) -> int:
        """Return the number of records excluded by representative selection."""

        return len(self.dropped)


class DedupeIndex(Generic[T]):
    """Incrementally deduplicate records through Pari's native grouping path.

    Feature extraction runs in Python. Each bounded batch is then copied into
    Rust-owned memory before signature construction and index insertion run
    outside the GIL. Records are assigned stable keys in ingestion order.
    """

    __slots__ = (
        "_batch_size",
        "_engine",
        "_exact",
        "_feature",
        "_ingest_lock",
        "_records",
        "_representative",
        "backend",
        "min_similarity",
        "num_perm",
        "seed",
        "threads",
        "threshold",
    )

    def __init__(
        self,
        feature: FeatureExtractor[T] | None = None,
        *,
        threshold: float = 0.8,
        num_perm: int = 128,
        seed: int = 1,
        batch_size: int = 1024,
        threads: int | None = None,
        path: PathInput | None = None,
        backend: Backend | None = None,
        exact: ExactVerifier[T] | None = None,
        representative: RepresentativeSelector[T] | None = None,
        min_similarity: float | None = None,
    ) -> None:
        if feature is not None and not callable(feature):
            raise ConfigurationError("feature must be callable or None")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ConfigurationError("batch_size must be a positive integer")
        if threads is not None and (
            isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0
        ):
            raise ConfigurationError("threads must be a positive integer or None")
        if exact is not None and not callable(exact):
            raise ConfigurationError("exact must be callable or None")
        if representative is not None and not callable(representative):
            raise ConfigurationError("representative must be callable or None")
        _validate_min_similarity(min_similarity)

        selected_backend: Backend = (
            ("local" if path is not None else "memory") if backend is None else backend
        )
        if selected_backend not in ("memory", "local"):
            raise ConfigurationError("backend must be 'memory' or 'local'")
        if selected_backend == "memory" and path is not None:
            raise ConfigurationError("path is only valid with the local backend")
        if selected_backend == "local" and path is None:
            raise ConfigurationError("the local backend requires path")

        self.threshold = threshold
        self.num_perm = num_perm
        self.seed = seed
        self.threads = threads
        self.min_similarity = min_similarity
        self.backend = selected_backend
        self._batch_size = batch_size
        self._feature = feature
        self._exact = exact
        self._representative = representative
        self._records: list[T] = []
        self._ingest_lock = Lock()
        self._engine = _DedupeEngine(
            threshold=threshold,
            num_perm=num_perm,
            seed=seed,
            threads=threads,
            path=path,
            min_similarity=min_similarity,
        )

    @property
    def batch_size(self) -> int:
        """Return the maximum number of feature rows copied per native call."""

        return self._batch_size

    @property
    def closed(self) -> bool:
        """Return whether this handle has been closed."""

        return bool(self._engine.closed)

    def add(self, record: T) -> int:
        """Add one record and return its stable ingestion index."""

        self._ensure_open()
        feature = self._require_feature()
        with self._ingesting():
            return self._add_features(record, feature(record))

    def add_many(
        self, records: Iterable[T], *, progress: ProgressCallback | None = None
    ) -> int:
        """Add records in bounded, atomic native batches and return the count."""

        self._ensure_open()
        _validate_progress(progress)
        feature = self._require_feature()
        total = len(records) if isinstance(records, Sized) else None
        return self._add_many_features(
            ((record, feature(record)) for record in records),
            progress=progress,
            total=total,
        )

    def add_features(self, record: T, features: Iterable[ReadableBuffer]) -> int:
        """Add one record with precomputed features and return its stable index."""

        self._ensure_open()
        with self._ingesting():
            return self._add_features(record, features)

    def _add_features(self, record: T, features: Iterable[ReadableBuffer]) -> int:
        key = len(self._records)
        self._engine.add_many(key, [features])
        self._records.append(record)
        return key

    def add_many_features(
        self,
        items: Iterable[tuple[T, Iterable[ReadableBuffer]]],
        *,
        progress: ProgressCallback | None = None,
    ) -> int:
        """Add precomputed feature rows without retaining source payloads."""

        self._ensure_open()
        _validate_progress(progress)
        total = len(items) if isinstance(items, Sized) else None
        return self._add_many_features(items, progress=progress, total=total)

    def _add_many_features(
        self,
        items: Iterable[tuple[T, Iterable[ReadableBuffer]]],
        *,
        progress: ProgressCallback | None,
        total: int | None,
    ) -> int:
        """Ingest batches and invoke the optional callback after each commit."""

        self._ensure_open()
        iterator = iter(items)
        if progress is None:
            with self._ingesting():
                return self._add_all_batches(iterator)
        added = 0
        started = perf_counter()

        def feature_rows(records: list[T]) -> Iterator[Iterable[ReadableBuffer]]:
            for record, features in islice(iterator, self._batch_size):
                records.append(record)
                # The native collector copies this row before advancing the source,
                # which may reuse its feature list or mutable buffers.
                yield features

        while True:
            records: list[T] = []
            with self._ingesting():
                self._engine.add_many(
                    len(self._records),
                    feature_rows(records),
                    batch_size=self._batch_size,
                )
                self._records.extend(records)
            if not records:
                if (
                    progress is not None
                    and started is not None
                    and (total is None or added == 0)
                ):
                    self._emit_progress(
                        progress,
                        completed=added,
                        total=total,
                        batch_size=0,
                        started=started,
                        final=True,
                    )
                return added

            added += len(records)
            if progress is not None and started is not None:
                self._emit_progress(
                    progress,
                    completed=added,
                    total=total,
                    batch_size=len(records),
                    started=started,
                    final=total is not None and added == total,
                )

    def _add_all_batches(
        self, iterator: Iterator[tuple[T, Iterable[ReadableBuffer]]]
    ) -> int:
        """Ingest every batch in one native call when no callback runs between.

        The native engine keeps each batch of ``batch_size`` records
        all-or-nothing while it overlaps work across batch boundaries. After a
        failure, the records of the batches it kept are retained here too.
        """

        start = len(self._records)
        records: list[T] = []

        def feature_rows() -> Iterator[Iterable[ReadableBuffer]]:
            for record, features in iterator:
                records.append(record)
                # The native collector copies this row before advancing the
                # source, which may reuse its feature list or mutable buffers.
                yield features

        try:
            self._engine.add_many(
                start,
                feature_rows(),
                # Chunks never cross a batch end, and the pipeline overlaps
                # across batches, so chunks can be whole small batches.
                atomic_rows=self._batch_size,
            )
        except BaseException:
            try:
                committed = len(self._engine) - start
            except Exception:
                committed = 0
            self._records.extend(records[: max(committed, 0)])
            raise
        self._records.extend(records)
        return len(records)

    @staticmethod
    def _emit_progress(
        progress: ProgressCallback,
        *,
        completed: int,
        total: int | None,
        batch_size: int,
        started: float,
        final: bool,
    ) -> None:
        elapsed = perf_counter() - started
        event = ProgressEvent(
            phase="dedupe_index",
            completed=completed,
            total=total,
            batch_size=batch_size,
            elapsed_seconds=elapsed,
            items_per_second=completed / elapsed if elapsed else 0.0,
            final=final,
        )
        if progress(event) is False:
            raise ProgressCancelledError(completed)

    def candidate_groups(self) -> tuple[DuplicateGroup[T], ...]:
        """Return unverified LSH candidate groups for measurement or review."""

        self._ensure_open()
        raw_groups = self._engine.groups(verifier=None, apply_checks=False)
        return self._convert_groups(raw_groups)

    def candidate_pairs(self) -> tuple[tuple[T, T], ...]:
        """Return unique, normalized LSH candidate pairs deterministically."""

        self._ensure_open()
        return tuple(
            (self._records[left], self._records[right])
            for left, right in self._engine.pairs()
        )

    def groups(self) -> tuple[DuplicateGroup[T], ...]:
        """Return deterministic duplicate groups for the current records.

        Candidate pairs below ``min_similarity`` are rejected natively before
        the optional ``exact`` verifier runs.
        """

        self._ensure_open()
        raw_groups = self._engine.groups(verifier=self._native_verifier())
        return self._convert_groups(raw_groups)

    def result(self) -> DeduplicationResult[T]:
        """Return groups and deterministic input-order keep/drop partitions."""

        groups = self.groups()
        dropped_indices = {
            member_index
            for group in groups
            for member_index in group.member_indices
            if member_index != group.representative_index
        }
        kept_index_tuple = tuple(
            index for index in range(len(self._records)) if index not in dropped_indices
        )
        dropped_index_tuple = tuple(sorted(dropped_indices))
        self.sync()
        return DeduplicationResult(
            groups=groups,
            kept=tuple(self._records[index] for index in kept_index_tuple),
            dropped=tuple(self._records[index] for index in dropped_index_tuple),
            kept_indices=kept_index_tuple,
            dropped_indices=dropped_index_tuple,
        )

    def similarity(self, left: int, right: int) -> float:
        """Return the estimated Jaccard similarity of two ingested records.

        ``left`` and ``right`` are ingestion indexes. Requires
        ``min_similarity`` so the native engine retains signatures.
        """

        self._ensure_open()
        return float(self._engine.similarity(left, right))

    def sync(self) -> None:
        """Commit the optional local persistence mirror."""

        self._ensure_open()
        self._engine.sync()

    def close(self) -> None:
        """Sync the optional local backend and close this handle."""

        self._ensure_idle()
        self._engine.close()

    def __len__(self) -> int:
        return len(self._records)

    def __enter__(self) -> DedupeIndex[T]:
        self._ensure_open()
        return self

    def __exit__(
        self, exc_type: object, exc_value: object, traceback: object
    ) -> Literal[False]:
        self.close()
        return False

    @contextmanager
    def _ingesting(self) -> Iterator[None]:
        # Feature iterators run before the native lock is held. Protect key
        # allocation through publication of the matching Python records.
        if not self._ingest_lock.acquire(blocking=False):
            raise StorageError("dedupe index is busy ingesting records")
        try:
            yield
        finally:
            self._ingest_lock.release()

    def _ensure_idle(self) -> None:
        if self._ingest_lock.locked():
            raise StorageError("dedupe index is busy ingesting records")

    def _ensure_open(self) -> None:
        self._ensure_idle()
        if self.closed:
            raise ClosedIndexError("dedupe index is closed")

    def _require_feature(self) -> FeatureExtractor[T]:
        if self._feature is None:
            raise ConfigurationError(
                "feature is required for add/add_many; use add_features/add_many_features"
            )
        return self._feature

    def _native_verifier(self) -> Callable[[int, int], bool] | None:
        if self._exact is None:
            return None
        records = self._records
        exact = self._exact

        def verify(left: int, right: int) -> bool:
            return bool(exact(records[left], records[right]))

        return verify

    def _convert_groups(
        self, raw_groups: Sequence[tuple[int, tuple[int, ...]]]
    ) -> tuple[DuplicateGroup[T], ...]:
        if self._representative is not None:
            return tuple(
                self._convert_group(member_indices) for _, member_indices in raw_groups
            )
        # Default representatives: build millions of groups without the
        # frozen dataclass's per-field checks, and with cyclic garbage
        # collection paused, since every object built here stays reachable.
        record = self._records.__getitem__
        new_group = object.__new__
        set_field = object.__setattr__
        group_type = DuplicateGroup
        groups: list[DuplicateGroup[T]] = []
        append = groups.append
        collecting = gc.isenabled()
        gc.disable()
        try:
            for _, member_indices in raw_groups:
                members = tuple(map(record, member_indices))
                group = new_group(group_type)
                set_field(group, "representative", members[0])
                set_field(group, "members", members)
                set_field(group, "representative_index", member_indices[0])
                set_field(group, "member_indices", member_indices)
                append(group)
        finally:
            if collecting:
                gc.enable()
        return tuple(groups)

    def _convert_group(self, raw_indices: Sequence[int]) -> DuplicateGroup[T]:
        member_indices = tuple(raw_indices)
        members = tuple(self._records[index] for index in member_indices)
        representative_index = member_indices[0]
        representative = members[0]

        if self._representative is not None:
            selected = self._representative(members)
            for index, member in zip(member_indices, members, strict=True):
                if selected is member:
                    representative_index = index
                    representative = member
                    break
            else:
                raise InvalidRepresentativeError(
                    "representative must return one of the group member objects"
                )

        return DuplicateGroup(
            representative=representative,
            members=members,
            representative_index=representative_index,
            member_indices=member_indices,
        )


def deduplicate(
    records: Iterable[T],
    *,
    feature: FeatureExtractor[T],
    threshold: float = 0.8,
    num_perm: int = 128,
    seed: int = 1,
    batch_size: int = 1024,
    threads: int | None = None,
    path: PathInput | None = None,
    backend: Backend | None = None,
    exact: ExactVerifier[T] | None = None,
    representative: RepresentativeSelector[T] | None = None,
    progress: ProgressCallback | None = None,
    min_similarity: float | None = None,
) -> DeduplicationResult[T]:
    """Deduplicate an iterable with a concise, typed batch-first API."""

    _validate_progress(progress)
    if not callable(feature):
        raise ConfigurationError("feature must be callable")
    index = DedupeIndex(
        feature,
        threshold=threshold,
        num_perm=num_perm,
        seed=seed,
        batch_size=batch_size,
        threads=threads,
        path=path,
        backend=backend,
        exact=exact,
        representative=representative,
        min_similarity=min_similarity,
    )
    try:
        index.add_many(records, progress=progress)
        return index.result()
    finally:
        index.close()
