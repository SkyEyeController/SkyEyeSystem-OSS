"""Locations of the archived benchmark runs and paper figures."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = REPO_ROOT / "artifacts" / "benchmarks"
FIGURE_DIR = REPO_ROOT / "artifacts" / "figures"

# These specific runs provide the 30, 50 and 80 epoch comparisons.
DEFAULT_CSV_PATHS = [
    BENCHMARK_DIR / "benchmark_stream_cycle_heavy_20260502_075154_summary.csv",
    BENCHMARK_DIR / "benchmark_stream_cycle_heavy_20260502_094003_summary.csv",
    BENCHMARK_DIR / "benchmark_stream_cycle_heavy_20260502_182620_summary.csv",
]
