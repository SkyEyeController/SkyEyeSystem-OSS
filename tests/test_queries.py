"""End-to-end checks for epoch routing, query results and proof verification."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skyeye.core.models import DataField, DataRecord, EpochScope, Query, QueryType, StructureType
from skyeye.query.engine import DynamicQueryEngine
from skyeye.query.verifier import QueryResultVerifier


class QueryEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = DynamicQueryEngine()
        self.verifier = QueryResultVerifier(self.engine.global_root_index)
        self.first = DataRecord("aa01", 10, "alice", "bob", 1.0)
        epochs = [
            (StructureType.AUTH_SET, [
                self.first,
                DataRecord("bb01", 11, "bob", "alice", 2.0),
            ]),
            (StructureType.MERKLE_BPLUS, [
                DataRecord("aa02", 20, "alice", "carol", 3.0),
                DataRecord("bb02", 21, "bob", "carol", 4.0),
            ]),
            (StructureType.MERKLE_TRIE, [
                DataRecord("aa03", 30, "carol", "bob", 5.0),
                DataRecord("bb03", 31, "bob", "alice", 6.0),
            ]),
            (StructureType.FENWICK_TREE, [
                DataRecord("aa04", 40, "alice", "bob", 7.0),
                DataRecord("bb04", 40, "bob", "carol", 8.0),
                DataRecord("cc04", 41, "carol", "alice", 9.0),
            ]),
        ]
        for epoch_id, (structure, records) in enumerate(epochs, start=1):
            self.engine.ingest_epoch(epoch_id=epoch_id, records=records, main_structure=structure)

    def execute_verified(self, query):
        result = self.engine.execute(query)
        report = self.verifier.verify(result)
        self.assertTrue(report.ok, report.errors)
        return result

    def test_membership_and_absence(self):
        found = self.execute_verified(Query.bool_exists(record_id=self.first.record_id))
        self.assertTrue(found.exists)
        self.assertEqual(found.records, [self.first])
        self.assertEqual(found.metadata["hit_epochs"], [1])
        missing = self.execute_verified(Query.bool_exists(record_id="0" * 64))
        self.assertFalse(missing.exists)
        self.assertEqual(missing.records, [])

    def test_exact_match_combines_index_and_linear_scan(self):
        result = self.execute_verified(Query.exact_match(field=DataField.FROM, value="alice"))
        self.assertCountEqual([r.hash for r in result.records], ["aa01", "aa02", "aa04"])
        self.assertEqual(result.metadata["record_origins"], [1, 2, 4])
        self.assertEqual(result.metadata["fallback_count"], 3)
        self.assertEqual(
            result.metadata["local_structures"],
            ["linear_scan", "merkle_bplus", "linear_scan", "linear_scan"],
        )

    def test_hash_prefix_respects_inclusive_epoch_scope(self):
        result = self.execute_verified(Query.hash_prefix(prefix="aa", epoch_scope=EpochScope(2, 3)))
        self.assertEqual(result.metadata["covered_epochs"], [2, 3])
        self.assertEqual(result.metadata["local_structures"], ["linear_scan", "merkle_trie"])
        self.assertCountEqual([r.hash for r in result.records], ["aa02", "aa03"])

    def test_time_range_proves_disjoint_epochs_without_scanning_them(self):
        result = self.execute_verified(Query.range_query(field=DataField.TIME, start=21, end=30))
        self.assertEqual([r.time for r in result.records], [21, 30])
        self.assertEqual(result.metadata["covered_epochs"], [1, 2, 3, 4])
        self.assertEqual(result.metadata["disjoint_epochs"], [1, 4])
        self.assertEqual(result.metadata["fallback_count"], 1)
        self.assertEqual(
            result.metadata["local_structures"],
            ["manifest", "merkle_bplus", "linear_scan", "manifest"],
        )

    def test_sum_includes_duplicate_timestamps_and_checks_total(self):
        result = self.execute_verified(Query.time_range_sum_value(start_time=31, end_time=40))
        self.assertEqual(result.aggregate_value, 6.0 + 7.0 + 8.0)
        self.assertEqual(result.records, [])
        self.assertEqual(
            result.metadata["epoch_statuses"],
            {1: "disjoint", 2: "disjoint", 3: "agg", 4: "agg"},
        )
        result.aggregate_value += 1
        self.assertFalse(self.verifier.verify(result).ok)

    def test_verifier_rejects_missing_epoch_even_if_it_was_disjoint(self):
        result = self.execute_verified(Query.range_query(field=DataField.TIME, start=10, end=11))
        result.proof.local_epoch_proofs.pop()
        self.assertFalse(self.verifier.verify(result).ok)

    def test_verifier_rejects_modified_manifest(self):
        result = self.execute_verified(Query.hash_prefix(prefix="aa"))
        result.proof.global_epoch_proof["all_epoch_manifests"][3]["record_count"] += 1
        self.assertFalse(self.verifier.verify(result).ok)

    def test_verifier_rejects_incomplete_scan(self):
        result = self.execute_verified(Query.exact_match(field=DataField.TO, value="bob"))
        result.proof.local_epoch_proofs[0]["proof"]["scan_commitments"].pop()
        self.assertFalse(self.verifier.verify(result).ok)

    def test_verifier_rejects_empty_path_for_multi_leaf_membership(self):
        result = self.execute_verified(Query.bool_exists(record_id=self.first.record_id))
        result.proof.local_epoch_proofs[0]["proof"]["membership_path"] = []
        self.assertFalse(self.verifier.verify(result).ok)


class IndexBoundaryTests(unittest.TestCase):
    def test_bplus_range_crosses_leaf_boundaries(self):
        records = [DataRecord(f"{i:02x}", i, "alice", "bob", float(i)) for i in range(25)]
        engine = DynamicQueryEngine()
        engine.ingest_epoch(epoch_id=1, records=records, main_structure=StructureType.MERKLE_BPLUS)
        result = engine.execute(Query.range_query(field=DataField.TIME, start=4, end=20))
        self.assertCountEqual(result.records, records[4:21])
        report = QueryResultVerifier(engine.global_root_index).verify(result)
        self.assertTrue(report.ok, report.errors)

    def test_single_leaf_has_an_empty_but_required_membership_path(self):
        # The authenticated set and the B+ tree's auxiliary index both use
        # the leaf hash itself as the root when there are no siblings.
        record = DataRecord("aa01", 10, "alice", "bob", 1.0)
        for structure in (StructureType.AUTH_SET, StructureType.MERKLE_BPLUS):
            with self.subTest(structure=structure):
                engine = DynamicQueryEngine()
                engine.ingest_epoch(
                    epoch_id=1,
                    records=[record],
                    main_structure=structure,
                    fallback_structure=StructureType.MERKLE_BPLUS,
                )
                verifier = QueryResultVerifier(engine.global_root_index)
                result = engine.execute(Query.bool_exists(record_id=record.record_id))
                self.assertTrue(result.exists)
                report = verifier.verify(result)
                self.assertTrue(report.ok, report.errors)
                payload = result.proof.local_epoch_proofs[0]["proof"]
                self.assertEqual(payload.pop("membership_path"), [])
                self.assertFalse(verifier.verify(result).ok)


class QueryValidationTests(unittest.TestCase):
    def test_invalid_query_parameters(self):
        for qtype, kwargs in [
            (QueryType.EXACT, dict(target_field=DataField.FROM)),
            (QueryType.PREFIX_HASH, dict(prefix="")),
            (QueryType.PREFIX_HASH, dict(prefix="a", target_field=DataField.FROM)),
            (QueryType.RANGE, dict(target_field=DataField.TIME, range_start=0)),
            (QueryType.AGG_SUM, dict(target_field=DataField.VALUE, range_start=0, range_end=1)),
            (QueryType.AGG_SUM, dict(aggregate_field=DataField.TIME, range_start=0, range_end=1)),
        ]:
            with self.subTest(qtype=qtype, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Query(qtype=qtype, **kwargs)
