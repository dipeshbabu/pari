from __future__ import annotations

import dataclasses
import gc
import tempfile
import unittest
from array import array
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

from pari import (
    ClosedIndexError,
    ConfigurationError,
    DedupeIndex,
    DuplicateGroup,
    Index,
    InvalidRepresentativeError,
    ProgressCancelledError,
    ProgressEvent,
    StorageError,
    deduplicate,
)


def text_features(record: dict[str, object]) -> list[bytes]:
    text = str(record["text"])
    return [token.encode() for token in text.casefold().split()]


class DeduplicateFunctionTests(unittest.TestCase):
    def test_concise_api_returns_groups_and_input_order_partitions(self) -> None:
        records = [
            {"id": "first", "text": "alpha beta gamma delta", "score": 1},
            {"id": "duplicate", "text": "alpha beta gamma delta", "score": 9},
            {"id": "unique", "text": "red green blue orange", "score": 5},
        ]

        result = deduplicate(
            records,
            feature=text_features,
            num_perm=64,
            seed=7,
            batch_size=2,
        )

        self.assertEqual(result.group_count, 1)
        self.assertEqual(result.duplicate_count, 1)
        self.assertEqual(result.groups[0].member_indices, (0, 1))
        self.assertIs(result.groups[0].representative, records[0])
        self.assertEqual(result.kept_indices, (0, 2))
        self.assertEqual(result.dropped_indices, (1,))
        self.assertEqual(result.kept, (records[0], records[2]))
        self.assertEqual(result.dropped, (records[1],))

    def test_exact_verifier_filters_approximate_collisions(self) -> None:
        records = [
            {"id": "a", "family": 1},
            {"id": "b", "family": 1},
            {"id": "c", "family": 2},
        ]

        result = deduplicate(
            records,
            feature=lambda _record: [b"shared-candidate"],
            exact=lambda left, right: left["family"] == right["family"],
            num_perm=32,
            seed=11,
        )

        self.assertEqual([group.member_indices for group in result.groups], [(0, 1)])
        self.assertEqual(result.kept_indices, (0, 2))
        self.assertEqual(result.dropped_indices, (1,))

    def test_representative_callback_controls_keep_drop(self) -> None:
        records = [
            {"id": "older", "score": 1},
            {"id": "preferred", "score": 10},
        ]

        result = deduplicate(
            records,
            feature=lambda _record: [b"same"],
            representative=lambda members: max(
                members, key=lambda item: int(item["score"])
            ),
            num_perm=32,
        )

        self.assertIs(result.groups[0].representative, records[1])
        self.assertEqual(result.groups[0].representative_index, 1)
        self.assertEqual(result.kept_indices, (1,))
        self.assertEqual(result.dropped_indices, (0,))

    def test_invalid_representative_is_a_stable_error(self) -> None:
        records = [{"id": 1}, {"id": 2}]
        with self.assertRaises(InvalidRepresentativeError):
            deduplicate(
                records,
                feature=lambda _record: [b"same"],
                representative=lambda _members: {"id": 99},
                num_perm=32,
            )


class DedupeIndexTests(unittest.TestCase):
    def test_feature_reentry_fails_but_progress_can_inspect_committed_rows(
        self,
    ) -> None:
        def feature(record: str) -> list[bytes]:
            if record == "recursive":
                index.add_features("nested", [b"x"])
            return [record.encode()]

        with DedupeIndex(feature, batch_size=1, num_perm=32) as index:
            with self.assertRaisesRegex(StorageError, "busy"):
                index.add("recursive")
            self.assertEqual(len(index), 0)
            observed = []
            with self.assertRaisesRegex(StorageError, "busy"):
                index.add_many(
                    ["x", "recursive"],
                    progress=lambda _event: observed.append(index.result().kept),
                )
            self.assertEqual(observed, [("x",)])
            self.assertEqual(index.add("x"), 1)
            self.assertEqual(index.result().dropped_indices, (1,))

    def test_recursive_add_cannot_desynchronize_records_and_keys(self) -> None:
        for local in (False, True):
            for threads in (1, 2):
                with (
                    self.subTest(local=local, threads=threads),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = Path(directory) / "mirror.pari" if local else None
                    with DedupeIndex(
                        path=path, num_perm=32, batch_size=2, threads=threads
                    ) as index:
                        self.assertEqual(index.add_features("first", [b"x"]), 0)

                        def rows(target=index):
                            target.add_features("nested", [b"x"])
                            yield "outer", [b"y"]

                        with self.assertRaisesRegex(StorageError, "busy"):
                            index.add_many_features(rows())
                        self.assertEqual(len(index), 1)
                        self.assertEqual(index.add_features("last", [b"x"]), 1)
                        self.assertEqual(index.candidate_pairs(), (("first", "last"),))
                        self.assertEqual(index.result().dropped, ("last",))
                    if path is not None:
                        with Index.open(path) as mirror:
                            self.assertEqual(len(mirror), 2)
                            self.assertIn(1, mirror)

    def test_bulk_group_building_matches_per_group_conversion(self) -> None:
        records = [{"text": f"family {index // 3} member"} for index in range(300)]
        records += [{"text": f"unique {index}"} for index in range(50)]
        for collecting in (True, False):
            with self.subTest(gc_enabled=collecting):
                index = DedupeIndex(text_features, num_perm=64, seed=5)
                was_enabled = gc.isenabled()
                try:
                    index.add_many(records)
                    if not collecting:
                        gc.disable()
                    for method, raw in (
                        (index.groups, index._engine.groups(verifier=None)),
                        (
                            index.candidate_groups,
                            index._engine.groups(verifier=None, apply_checks=False),
                        ),
                    ):
                        built = method()
                        self.assertEqual(gc.isenabled(), collecting)
                        expected = tuple(
                            index._convert_group(members) for _, members in raw
                        )
                        self.assertGreater(len(built), 50)
                        self.assertEqual(built, expected)
                        for group in built:
                            self.assertIs(type(group), DuplicateGroup)
                            self.assertIs(type(group.members), tuple)
                            self.assertIs(type(group.member_indices), tuple)
                            self.assertIs(group.representative, group.members[0])
                        with self.assertRaises(dataclasses.FrozenInstanceError):
                            built[0].representative = None  # type: ignore[misc]
                finally:
                    if was_enabled:
                        gc.enable()
                    index.close()

    def test_invalid_convenience_callbacks_do_not_create_local_index(self) -> None:
        for invalid in ({"feature": None}, {"progress": False}):
            with (
                self.subTest(invalid=invalid),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "records.pari"
                options = {"feature": lambda value: [value.encode()], "progress": None}
                options.update(invalid)
                with self.assertRaises(ConfigurationError):
                    deduplicate(
                        ["record"], backend="local", path=path, num_perm=32, **options
                    )
                self.assertFalse(path.exists())

    def test_invalid_progress_preserves_committed_batches(self) -> None:
        for backend in ("memory", "local"):
            for method in ("add_many", "add_many_features"):
                for progress in (False, 0, "invalid"):
                    with (
                        self.subTest(backend=backend, method=method, progress=progress),
                        tempfile.TemporaryDirectory() as directory,
                    ):
                        path = (
                            Path(directory) / "records.pari"
                            if backend == "local"
                            else None
                        )
                        index = DedupeIndex(
                            lambda value: [value.encode()],
                            num_perm=32,
                            backend=backend,
                            path=path,
                            batch_size=2,
                        )
                        try:
                            index.add("existing")
                            index.sync()
                            before = path.read_bytes() if path is not None else None
                            records = ["new-a", "new-b"]
                            inputs = (
                                records
                                if method == "add_many"
                                else [(row, [row.encode()]) for row in records]
                            )
                            with self.assertRaisesRegex(
                                ConfigurationError, "progress must be callable"
                            ):
                                getattr(index, method)(inputs, progress=progress)
                            self.assertEqual(len(index), 1)
                            index.sync()
                            if path is not None:
                                self.assertEqual(path.read_bytes(), before)
                        finally:
                            index.close()

    def test_invalid_progress_does_not_inspect_input(self) -> None:
        class Unreadable:
            def __len__(self):
                raise AssertionError("input length inspected")

            def __iter__(self):
                raise AssertionError("input iterator inspected")

        with DedupeIndex(lambda value: [value.encode()], num_perm=32) as index:
            for method in ("add_many", "add_many_features"):
                with (
                    self.subTest(method=method),
                    self.assertRaisesRegex(
                        ConfigurationError, "progress must be callable"
                    ),
                ):
                    getattr(index, method)(Unreadable(), progress=False)

    def test_closed_ingestion_does_not_run_callbacks_or_inspect_inputs(self) -> None:
        feature = Mock(side_effect=AssertionError("closed feature callback ran"))
        index = DedupeIndex(feature, num_perm=32)
        index.close()

        class UnreadableInput:
            def __len__(self) -> int:
                raise AssertionError("closed ingestion inspected input length")

            def __iter__(self) -> Iterator[object]:
                raise AssertionError("closed ingestion advanced input")

        with self.assertRaises(ClosedIndexError):
            index.add(object())
        with self.assertRaises(ClosedIndexError):
            index.add_many(UnreadableInput())
        with self.assertRaises(ClosedIndexError):
            index.add_many_features(UnreadableInput())
        feature.assert_not_called()

    def test_batches_copy_features_before_advancing_reused_buffers(self) -> None:
        records = [1, 2, 1]
        shared = array("H", [0, 0])

        def features(record: int) -> list[memoryview]:
            shared[0] = record * 256
            shared[1] = record * 257
            return [memoryview(shared)]

        for batch_size in (1, 2, 3):
            for precomputed in (False, True):
                with (
                    self.subTest(batch_size=batch_size, precomputed=precomputed),
                    DedupeIndex(
                        features, num_perm=32, seed=7, batch_size=batch_size
                    ) as index,
                ):
                    if precomputed:
                        added = index.add_many_features(
                            (record, features(record)) for record in records
                        )
                    else:
                        added = index.add_many(records)
                    self.assertEqual(added, 3)
                    self.assertEqual(index.result().kept_indices, (0, 1))
                    self.assertEqual(index.result().dropped_indices, (2,))

    def test_batch_feature_iterator_failure_preserves_only_prior_batches(self) -> None:
        def features(record: int) -> Iterator[bytes]:
            yield str(record).encode()
            if record == 3:
                raise ValueError("feature extraction failed")

        with DedupeIndex(features, num_perm=32, batch_size=2) as index:
            with self.assertRaisesRegex(ValueError, "feature extraction failed"):
                index.add_many([0, 1, 2, 3])
            self.assertEqual(len(index), 2)
            self.assertEqual(index.result().kept, (0, 1))
            self.assertEqual(index.add(4), 2)
            self.assertEqual(index.result().kept, (0, 1, 4))

    def test_progress_is_batch_granular_and_reports_exact_total(self) -> None:
        records = [{"text": f"record {index}"} for index in range(5)]
        events: list[ProgressEvent] = []
        index = DedupeIndex(text_features, num_perm=32, batch_size=2, threads=1)
        try:
            self.assertEqual(index.add_many(records, progress=events.append), 5)
            self.assertEqual([event.completed for event in events], [2, 4, 5])
            self.assertEqual([event.batch_size for event in events], [2, 2, 1])
            self.assertEqual([event.total for event in events], [5, 5, 5])
            self.assertEqual([event.final for event in events], [False, False, True])
            self.assertTrue(all(event.items_per_second > 0 for event in events))
        finally:
            index.close()

    def test_progress_cancellation_and_callback_errors_preserve_completed_batches(
        self,
    ) -> None:
        records = [{"text": f"record {index}"} for index in range(5)]
        index = DedupeIndex(text_features, num_perm=32, batch_size=2, threads=1)
        try:
            with self.assertRaises(ProgressCancelledError) as cancelled:
                index.add_many(records, progress=lambda _event: False)
            self.assertEqual(cancelled.exception.completed, 2)
            self.assertEqual(len(index), 2)
        finally:
            index.close()

        failing = DedupeIndex(text_features, num_perm=32, batch_size=2, threads=1)
        try:

            def fail(_event: ProgressEvent) -> None:
                raise RuntimeError("progress failed")

            with self.assertRaisesRegex(RuntimeError, "progress failed"):
                failing.add_many(records, progress=fail)
            self.assertEqual(len(failing), 2)
        finally:
            failing.close()

    def test_scalar_and_batch_ingestion_match(self) -> None:
        records = [
            {"text": "same values"},
            {"text": "same values"},
            {"text": "different tokens"},
        ]
        scalar = DedupeIndex(text_features, num_perm=64, seed=7)
        batch = DedupeIndex(text_features, num_perm=64, seed=7, batch_size=2)
        try:
            for expected_index, record in enumerate(records):
                self.assertEqual(scalar.add(record), expected_index)
            self.assertEqual(batch.add_many(iter(records)), len(records))

            self.assertEqual(
                [group.member_indices for group in scalar.groups()],
                [group.member_indices for group in batch.groups()],
            )
            self.assertEqual(scalar.result().kept_indices, batch.result().kept_indices)
        finally:
            scalar.close()
            batch.close()

    def test_precomputed_features_retain_only_supplied_records(self) -> None:
        records = [{"id": 1}, {"id": 2}, {"id": 3}]
        index = DedupeIndex[dict[str, int]](None, num_perm=32, batch_size=2)
        try:
            added = index.add_many_features(
                [
                    (records[0], [b"same"]),
                    (records[1], [b"same"]),
                    (records[2], [b"different"]),
                ]
            )
            self.assertEqual(added, 3)
            self.assertEqual(index.candidate_groups()[0].member_indices, (0, 1))
            self.assertEqual(index.candidate_pairs(), ((records[0], records[1]),))
            self.assertEqual(index.result().dropped_indices, (1,))
        finally:
            index.close()

        without_feature = DedupeIndex[object](None, num_perm=32)
        try:
            with self.assertRaisesRegex(ConfigurationError, "use add_features"):
                without_feature.add(object())
        finally:
            without_feature.close()

    def test_local_backend_persists_the_same_native_batches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dedupe.pari"
            index = DedupeIndex(
                text_features,
                path=path,
                backend="local",
                num_perm=32,
                seed=3,
            )
            index.add_many([{"text": "same"}, {"text": "same"}, {"text": "other"}])
            self.assertEqual(index.result().dropped_indices, (1,))
            index.close()

            persisted = Index.open(path)
            try:
                self.assertEqual(len(persisted), 3)
            finally:
                persisted.close()

    def test_configuration_and_closed_errors_are_stable(self) -> None:
        for backend in ("", False, 0, []):
            with self.subTest(backend=backend), self.assertRaises(ConfigurationError):
                DedupeIndex(text_features, backend=backend)
        with self.assertRaises(ConfigurationError):
            DedupeIndex(text_features, batch_size=0)
        with self.assertRaises(ConfigurationError):
            DedupeIndex(text_features, threads=0)
        with self.assertRaises(ConfigurationError):
            DedupeIndex(text_features, backend="local")
        with self.assertRaises(ConfigurationError):
            DedupeIndex(text_features, backend="memory", path="unexpected.pari")

        index = DedupeIndex(text_features, num_perm=32, threads=4)
        self.assertEqual(index.threads, 4)
        index.close()
        index.close()
        self.assertTrue(index.closed)
        with self.assertRaises(ClosedIndexError):
            index.add({"text": "closed"})

    def test_exact_verifier_exceptions_propagate(self) -> None:
        def fail(_left: object, _right: object) -> bool:
            raise RuntimeError("verification failed")

        index = DedupeIndex(lambda _record: [b"same"], exact=fail, num_perm=32)
        try:
            index.add_many([object(), object()])
            with self.assertRaisesRegex(RuntimeError, "verification failed"):
                index.groups()
        finally:
            index.close()

    def test_exact_verifier_reentry_fails_instead_of_deadlocking(self) -> None:
        index: DedupeIndex[object]

        def reenter(_left: object, _right: object) -> bool:
            return index.closed

        index = DedupeIndex(lambda _record: [b"same"], exact=reenter, num_perm=32)
        try:
            index.add_many([object(), object()])
            with self.assertRaisesRegex(StorageError, "busy running a callback"):
                index.groups()
        finally:
            index.close()


if __name__ == "__main__":
    unittest.main()
