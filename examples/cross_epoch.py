"""Verify one aggregate across a Fenwick index and a linear fallback."""

from skyeye import AdaptiveVerifiableQuerySystem, DataRecord, Query, QueryResultVerifier, StructureType
from skyeye.learning import EmpiricalFrequencyPredictor, StructureManager


def main() -> None:
    system = AdaptiveVerifiableQuerySystem(
        structure_manager=StructureManager(predictor=EmpiricalFrequencyPredictor())
    )
    system.ingest_epoch(
        epoch_id=1,
        records=[
            DataRecord("a1", 10, "alice", "bob", 2.5),
            DataRecord("a2", 11, "bob", "carol", 4.0),
        ],
        main_structure=StructureType.FENWICK_TREE,
    )
    system.ingest_epoch(
        epoch_id=2,
        records=[DataRecord("b1", 20, "alice", "carol", 3.0)],
        main_structure=StructureType.MERKLE_TRIE,
    )

    # Only the last two records fall inside the inclusive time interval.
    result = system.execute_query(Query.time_range_sum_value(start_time=11, end_time=20))
    verifier = QueryResultVerifier(system.query_engine.global_root_index)
    report = verifier.verify(result)
    if not report.ok:
        raise RuntimeError(report.errors)
    print("sum:", result.aggregate_value)
    print("routes:", result.metadata["local_structures"])
    print("verification_ok:", report.ok)


if __name__ == "__main__":
    main()
