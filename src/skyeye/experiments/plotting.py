from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PLOTS_DIR = Path("logs") / "plots"

STRATEGY_LABELS = {
    "adaptive": "Adaptive",
    "merkle_bplus": "Merkle B+",
    "merkle_trie": "Merkle Trie",
    "fenwick_tree": "Fenwick Tree",
    "auth_set": "Auth Set",
}

STRATEGY_COLORS = {
    "adaptive": "#1f4e79",
    "merkle_bplus": "#2a7f62",
    "merkle_trie": "#c56a1a",
    "fenwick_tree": "#2f6f4f",
    "auth_set": "#6c5b7b",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PERFORMANCE_METRICS = [
    ("avg_query_ms", "Average Query Latency (ms)"),
    ("p95_query_ms", "P95 Query Latency (ms)"),
    ("avg_proof_bytes", "Average Proof Size (bytes)"),
    ("fallback_access_rate_percent", "Fallback Access Rate (%)"),
]

AGGREGATE_PERFORMANCE_METRICS = [
    ("avg_query_ms_mean", "Average Query Latency (ms)"),
    ("p95_query_ms_mean", "P95 Query Latency (ms)"),
    ("avg_proof_bytes_mean", "Average Proof Size (bytes)"),
    ("fallback_access_rate_percent_mean", "Fallback Access Rate (%)"),
]

ONCHAIN_METRICS = [
    ("avg_anchor_finality_ms", "Anchor Finality (ms)"),
    ("avg_anchor_gas", "Anchor Gas"),
    ("avg_anchor_calldata_bytes", "Anchor Payload (bytes)"),
    ("query_audit_anchor_ops", "Query Audit Anchors"),
]

AGGREGATE_ONCHAIN_METRICS = [
    ("avg_anchor_finality_ms_mean", "Anchor Finality (ms)"),
    ("avg_anchor_gas_mean", "Anchor Gas"),
    ("avg_anchor_calldata_bytes_mean", "Anchor Payload (bytes)"),
    ("query_audit_anchor_ops_mean", "Query Audit Anchors"),
]


def _read_csv(path: Path) -> List[Dict[str, str]]:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: str | None) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _strategy_label(name: str) -> str:
    return STRATEGY_LABELS.get(name, name)


def _strategy_color(name: str) -> str:
    return STRATEGY_COLORS.get(name, "#4c566a")


def _is_aggregate(rows: Sequence[Dict[str, str]]) -> bool:
    return bool(rows) and "avg_query_ms_mean" in rows[0]


def _parse_series(cell: str | None) -> List[Dict[str, float]]:
    if not cell:
        return []
    try:
        payload = json.loads(cell)
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def _parse_mapping(cell: str | None) -> Dict[str, object]:
    if not cell:
        return {}
    try:
        payload = json.loads(cell)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _metric_pairs(rows: Sequence[Dict[str, str]], *, onchain: bool) -> List[tuple[str, str]]:
    if _is_aggregate(rows):
        return AGGREGATE_ONCHAIN_METRICS if onchain else AGGREGATE_PERFORMANCE_METRICS
    return ONCHAIN_METRICS if onchain else PERFORMANCE_METRICS


def _metric_error(rows: Sequence[Dict[str, str]], metric: str) -> List[float] | None:
    if metric == "avg_query_ms_mean" and _is_aggregate(rows):
        return [_to_float(row.get("avg_query_ms_std")) for row in rows]
    return None


def _is_percent_metric(metric: str) -> bool:
    return metric.endswith("_percent") or metric.endswith("_percent_mean")


def _format_bar_value(value: float, *, percent: bool = False) -> str:
    if percent:
        return f"{value:.1f}%"
    return f"{value:.1f}" if abs(value) >= 10 else f"{value:.2f}"


def _figure_title(rows: Sequence[Dict[str, str]], *, title: str | None, suffix: str) -> str:
    if title:
        return f"{title} - {suffix}"
    workload = rows[0].get("workload", "benchmark")
    chain_profile = rows[0].get("chain_profile", "ethereum")
    return f"SkyEyeSystem {suffix}: {workload} on {chain_profile.title()}-Style Anchoring"


def _plot_metric_grid(
    rows: Sequence[Dict[str, str]],
    *,
    output_path: Path,
    title: str,
    onchain: bool,
) -> Path:
    metric_pairs = _metric_pairs(rows, onchain=onchain)
    strategies = [row.get("strategy", f"run_{index + 1}") for index, row in enumerate(rows)]
    labels = [_strategy_label(name) for name in strategies]
    colors = [_strategy_color(name) for name in strategies]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.patch.set_facecolor("#f6f1e8")
    axes = axes.flatten()
    bar_width = 0.56

    for axis, (metric, ylabel) in zip(axes, metric_pairs):
        values = [_to_float(row.get(metric)) for row in rows]
        yerr = _metric_error(rows, metric)
        is_percent = _is_percent_metric(metric)
        bars = axis.bar(
            labels,
            values,
            width=bar_width,
            color=colors,
            edgecolor="#2f2a24",
            linewidth=0.7,
            yerr=yerr,
            capsize=4,
            alpha=0.92,
        )
        axis.set_title(ylabel, fontsize=11, color="#2f2a24", pad=10)
        axis.set_ylabel(ylabel, color="#2f2a24")
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", rotation=16, labelsize=9, colors="#2f2a24", pad=6)
        axis.tick_params(axis="y", labelsize=9, colors="#2f2a24")
        axis.set_facecolor("#fffdf8")
        axis.margins(x=0.12)
        if is_percent:
            axis.set_ylim(0, 100)

        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value,
                _format_bar_value(value, percent=is_percent),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#2f2a24",
            )

    fig.suptitle(title, fontsize=15, color="#1f1a17", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _sample_numeric_series(
    points: Sequence[Dict[str, float]],
    *,
    x_key: str,
    y_key: str,
    target_count: int = 24,
) -> tuple[List[float], List[float]]:
    sampled = _sample_points(points, target_count=target_count)
    xs = [float(point.get(x_key, 0.0)) for point in sampled]
    ys = [float(point.get(y_key, 0.0)) for point in sampled]
    return xs, ys


def _plot_single_strategy_performance(row: Dict[str, str], *, output_path: Path, title: str) -> Path:
    query_progress = _parse_series(row.get("query_progress_series"))
    proof_series = _parse_series(row.get("proof_overhead_series"))
    build_series = _parse_series(row.get("build_time_series"))
    strategy = row.get("strategy", "adaptive")
    color = _strategy_color(strategy)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.patch.set_facecolor("#f6f1e8")
    axes = axes.flatten()

    for axis in axes:
        axis.set_facecolor("#fffdf8")
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
        axis.set_axisbelow(True)

    if query_progress:
        xs, ys = _sample_numeric_series(query_progress, x_key="block", y_key="executed_queries")
        axes[0].plot(xs, ys, color=color, linewidth=2.2, marker="o", markersize=3.5)
    axes[0].set_title("Executed Queries by Block")
    axes[0].set_xlabel("Block")
    axes[0].set_ylabel("Executed Queries")

    if proof_series:
        xs, ys = _sample_numeric_series(proof_series, x_key="query_index", y_key="query_cpu_ms")
        axes[1].plot(xs, ys, color=color, linewidth=2.0)
    axes[1].set_title("Sampled Query CPU Time")
    axes[1].set_xlabel("Query Index")
    axes[1].set_ylabel("CPU ms")

    if proof_series:
        xs, ys = _sample_numeric_series(proof_series, x_key="query_index", y_key="proof_bytes")
        axes[2].plot(xs, ys, color=color, linewidth=2.0)
    axes[2].set_title("Sampled Proof Size")
    axes[2].set_xlabel("Query Index")
    axes[2].set_ylabel("Bytes")

    if build_series:
        xs, ys = _sample_numeric_series(build_series, x_key="epoch", y_key="epoch_build_ms")
        axes[3].bar(xs, ys, width=0.56, color=color, edgecolor="#2f2a24", linewidth=0.6, alpha=0.92)
    axes[3].set_title("Build Time by Epoch")
    axes[3].set_xlabel("Epoch")
    axes[3].set_ylabel("Milliseconds")

    fig.suptitle(title, fontsize=15, color="#1f1a17", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_single_strategy_onchain(row: Dict[str, str], *, output_path: Path, title: str) -> Path:
    metrics = [
        ("avg_anchor_finality_ms", "Finality"),
        ("avg_anchor_gas", "Gas"),
        ("avg_anchor_calldata_bytes", "Payload"),
        ("query_audit_anchor_ops", "Audit Anchors"),
    ]
    strategy = row.get("strategy", "adaptive")
    color = _strategy_color(strategy)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.patch.set_facecolor("#f6f1e8")
    axes = axes.flatten()

    for axis, (metric, label) in zip(axes, metrics):
        value = _to_float(row.get(metric))
        axis.set_facecolor("#fffdf8")
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
        axis.set_axisbelow(True)
        bars = axis.bar([label], [value], width=0.5, color=color, edgecolor="#2f2a24", linewidth=0.7, alpha=0.92)
        axis.set_title(label)
        axis.set_ylabel(label)
        bar = bars[0]
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"{value:.1f}" if abs(value) >= 10 else f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#2f2a24",
        )

    fig.suptitle(title, fontsize=15, color="#1f1a17", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_single_strategy_balance(row: Dict[str, str], *, output_path: Path, title: str) -> Path:
    strategy = row.get("strategy", "adaptive")
    color = _strategy_color(strategy)
    chosen_structures = _parse_mapping(row.get("chosen_structures"))
    query_type_counts = _parse_mapping(row.get("query_type_counts"))
    storage_series = _parse_series(row.get("storage_growth_series"))

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.patch.set_facecolor("#f6f1e8")
    axes = axes.flatten()

    for axis in axes:
        axis.set_facecolor("#fffdf8")
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
        axis.set_axisbelow(True)

    if chosen_structures:
        epochs = sorted((int(epoch), str(name)) for epoch, name in chosen_structures.items())
        x_labels = [str(epoch) for epoch, _ in epochs]
        names = [name for _, name in epochs]
        bar_colors = [_strategy_color(name) for name in names]
        axes[0].bar(x_labels, [1.0] * len(x_labels), color=bar_colors, edgecolor="#2f2a24", linewidth=0.6)
        axes[0].set_ylim(0, 1.2)
        axes[0].set_title("Chosen Structure by Logical Epoch")
        axes[0].set_xlabel("Logical Epoch")
        axes[0].set_ylabel("Selected")
        for index, name in enumerate(names):
            axes[0].text(index, 0.5, _strategy_label(name), ha="center", va="center", rotation=90, fontsize=8, color="#fffdf8")

    if query_type_counts:
        items = sorted(query_type_counts.items())
        axes[1].bar(
            [name for name, _ in items],
            [float(value) for _, value in items],
            color=color,
            edgecolor="#2f2a24",
            linewidth=0.6,
            alpha=0.92,
        )
        axes[1].set_title("Query Mix")
        axes[1].set_xlabel("Query Type")
        axes[1].set_ylabel("Count")

    trade_labels = ["Latency", "Proof", "Fallback"]
    trade_values = [
        _to_float(row.get("avg_query_ms")),
        _to_float(row.get("avg_proof_bytes")),
        _to_float(row.get("fallback_access_rate_percent")),
    ]
    peak = max(trade_values) if max(trade_values) > 0 else 1.0
    axes[2].bar(
        trade_labels,
        [value / peak for value in trade_values],
        color=["#1f4e79", "#c56a1a", "#a63d40"],
        edgecolor="#2f2a24",
        linewidth=0.6,
        alpha=0.92,
    )
    axes[2].set_title("Normalized Trade-off Profile")
    axes[2].set_ylabel("Normalized Score")

    if storage_series:
        xs, ys = _sample_numeric_series(storage_series, x_key="epoch", y_key="total_storage_bytes")
        axes[3].plot(xs, ys, color=color, linewidth=2.2, marker="o", markersize=3.5)
    axes[3].set_title("Storage Growth")
    axes[3].set_xlabel("Epoch")
    axes[3].set_ylabel("Bytes")

    fig.suptitle(title, fontsize=15, color="#1f1a17", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_strategy_balance(rows: Sequence[Dict[str, str]], *, output_path: Path, title: str) -> Path:
    if _is_aggregate(rows):
        fallback_key = "fallback_access_rate_percent_mean"
        latency_key = "avg_query_ms_mean"
        proof_key = "avg_proof_bytes_mean"
    else:
        fallback_key = "fallback_access_rate_percent"
        latency_key = "avg_query_ms"
        proof_key = "avg_proof_bytes"

    strategies = [row.get("strategy", f"run_{index + 1}") for index, row in enumerate(rows)]
    labels = [_strategy_label(name) for name in strategies]
    colors = [_strategy_color(name) for name in strategies]

    latency = [_to_float(row.get(latency_key)) for row in rows]
    proof = [_to_float(row.get(proof_key)) for row in rows]
    fallback_rate = [_to_float(row.get(fallback_key)) for row in rows]

    def normalize(values: Sequence[float]) -> List[float]:
        peak = max(values) if values else 1.0
        if peak <= 0:
            peak = 1.0
        return [value / peak for value in values]

    latency_norm = normalize(latency)
    proof_norm = normalize(proof)
    fallback_norm = normalize(fallback_rate)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#f6f1e8")
    ax.set_facecolor("#fffdf8")
    width = 0.18
    x_positions = list(range(len(labels)))
    ax.bar([x - width for x in x_positions], latency_norm, width=width, color="#1f4e79", label="Latency", alpha=0.9)
    ax.bar(x_positions, proof_norm, width=width, color="#c56a1a", label="Proof Size", alpha=0.9)
    ax.bar([x + width for x in x_positions], fallback_norm, width=width, color="#a63d40", label="Fallback Rate", alpha=0.9)
    ax.set_xticks(x_positions, labels, rotation=16)
    ax.set_ylabel("Normalized Score")
    ax.set_title(title, fontsize=14, color="#1f1a17")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.margins(x=0.08)
    for tick, color in zip(ax.get_xticklabels(), colors):
        tick.set_color(color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _plot_prediction_accuracy(rows: Sequence[Dict[str, str]], *, output_path: Path, title: str) -> Path | None:
    if _is_aggregate(rows):
        return None

    epoch_values: Dict[int, List[float]] = {}
    for row in rows:
        if row.get("strategy") != "adaptive":
            continue
        for point in _parse_series(row.get("hotspot_prediction_series")):
            if not _truthy(point.get("prediction_available")):
                continue
            epoch_value = point.get("logical_epoch", point.get("epoch", 0))
            epoch = int(float(epoch_value or 0))
            if epoch <= 0:
                continue
            epoch_values.setdefault(epoch, []).append(100.0 if _truthy(point.get("match")) else 0.0)

    if not epoch_values:
        return None

    epochs = sorted(epoch_values)
    values = [
        sum(epoch_values[epoch]) / len(epoch_values[epoch])
        for epoch in epochs
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#f6f1e8")
    ax.set_facecolor("#fffdf8")
    bars = ax.bar(
        [str(epoch) for epoch in epochs],
        values,
        width=0.58,
        color=_strategy_color("adaptive"),
        edgecolor="#2f2a24",
        linewidth=0.7,
        alpha=0.92,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Epoch")
    ax.set_title(title, fontsize=14, color="#1f1a17")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=9, colors="#2f2a24", pad=6)
    ax.tick_params(axis="y", labelsize=9, colors="#2f2a24")
    ax.margins(x=0.08)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            _format_bar_value(value, percent=True),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#2f2a24",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _first_row_per_strategy(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    selected: Dict[str, Dict[str, str]] = {}
    for row in rows:
        strategy = row.get("strategy", "")
        if strategy and strategy not in selected:
            selected[strategy] = row
    return list(selected.values())


def _sample_points(points: Sequence[Dict[str, float]], *, target_count: int = 20) -> List[Dict[str, float]]:
    if len(points) <= target_count:
        return list(points)
    stride = max(1, len(points) // target_count)
    sampled = [points[index] for index in range(0, len(points), stride)]
    if sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return sampled


def _plot_stream_timeline(rows: Sequence[Dict[str, str]], *, output_path: Path, title: str) -> Path | None:
    base_rows = _first_row_per_strategy(rows)
    if not base_rows:
        return None
    parsed = [(row, _parse_series(row.get("query_progress_series"))) for row in base_rows]
    if not any(series for _, series in parsed):
        return None

    fig, axes = plt.subplots(len(base_rows), 1, figsize=(14, 3.2 * len(base_rows)), sharex=False)
    fig.patch.set_facecolor("#f6f1e8")
    if len(base_rows) == 1:
        axes = [axes]

    for axis, (row, series) in zip(axes, parsed):
        sampled = _sample_points(series, target_count=18)
        x_labels = [f"{int(point.get('elapsed_wall_ms', 0) / 1000)}s" for point in sampled]
        values = [point.get("executed_queries", 0.0) for point in sampled]
        axis.bar(
            x_labels,
            values,
            width=0.58,
            color=_strategy_color(row.get("strategy", "")),
            edgecolor="#2f2a24",
            linewidth=0.6,
            alpha=0.92,
        )
        axis.set_title(f"{_strategy_label(row.get('strategy', ''))} Query Progress", fontsize=11)
        axis.set_ylabel("Executed Queries")
        axis.tick_params(axis="x", rotation=18, labelsize=8, pad=5)
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
        axis.set_axisbelow(True)
        axis.set_facecolor("#fffdf8")
        axis.margins(x=0.08)

    fig.suptitle(title, fontsize=15, color="#1f1a17", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_stream_overheads(rows: Sequence[Dict[str, str]], *, output_path: Path, title: str) -> Path | None:
    base_rows = _first_row_per_strategy(rows)
    if not base_rows:
        return None

    has_any_series = False
    for row in base_rows:
        if _parse_series(row.get("storage_growth_series")):
            has_any_series = True
            break
        if _parse_series(row.get("build_time_series")):
            has_any_series = True
            break
        if _parse_series(row.get("proof_overhead_series")):
            has_any_series = True
            break
    if not has_any_series:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.patch.set_facecolor("#f6f1e8")
    axes = axes.flatten()

    for axis in axes:
        axis.set_facecolor("#fffdf8")
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.22)
        axis.set_axisbelow(True)

    for row in base_rows:
        strategy = row.get("strategy", "")
        label = _strategy_label(strategy)
        color = _strategy_color(strategy)

        storage_series = _parse_series(row.get("storage_growth_series"))
        build_series = _parse_series(row.get("build_time_series"))
        proof_series = _parse_series(row.get("proof_overhead_series"))

        if storage_series:
            axes[0].plot(
                [point.get("epoch", 0.0) for point in storage_series],
                [point.get("total_storage_bytes", 0.0) for point in storage_series],
                marker="o",
                linewidth=2,
                color=color,
                label=label,
            )
        if build_series:
            axes[1].plot(
                [point.get("epoch", 0.0) for point in build_series],
                [point.get("epoch_build_ms", 0.0) for point in build_series],
                marker="o",
                linewidth=2,
                color=color,
                label=label,
            )
        if proof_series:
            sampled = _sample_points(proof_series, target_count=25)
            axes[2].plot(
                [point.get("query_index", 0.0) for point in sampled],
                [point.get("proof_bytes", 0.0) for point in sampled],
                linewidth=1.8,
                color=color,
                label=label,
            )
            axes[3].plot(
                [point.get("query_index", 0.0) for point in sampled],
                [point.get("proof_cpu_ms", 0.0) for point in sampled],
                linewidth=1.8,
                color=color,
                label=label,
            )

    axes[0].set_title("Storage Overhead Growth")
    axes[0].set_ylabel("Bytes")
    axes[1].set_title("Structure Build Time by Epoch")
    axes[1].set_ylabel("Milliseconds")
    axes[2].set_title("Proof Generation Size")
    axes[2].set_ylabel("Bytes")
    axes[3].set_title("Proof Serialization CPU Time")
    axes[3].set_ylabel("CPU ms")
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(frameon=False)

    fig.suptitle(title, fontsize=15, color="#1f1a17", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_benchmark_csv(
    csv_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    title: str | None = None,
) -> List[Path]:
    source = Path(csv_path)
    rows = _read_csv(source)
    if not rows:
        raise ValueError("cannot plot empty csv")

    output_root = Path(output_dir) if output_dir is not None else PLOTS_DIR
    output_root.mkdir(parents=True, exist_ok=True)

    performance_path = output_root / f"{source.stem}_performance.png"
    onchain_path = output_root / f"{source.stem}_onchain.png"
    balance_path = output_root / f"{source.stem}_balance.png"
    prediction_path = output_root / f"{source.stem}_prediction_accuracy.png"
    if len(rows) == 1:
        row = rows[0]
        outputs = [
            _plot_single_strategy_performance(
                row,
                output_path=performance_path,
                title=_figure_title(rows, title=title, suffix="Performance Profile"),
            ),
            _plot_single_strategy_onchain(
                row,
                output_path=onchain_path,
                title=_figure_title(rows, title=title, suffix="On-Chain Profile"),
            ),
            _plot_single_strategy_balance(
                row,
                output_path=balance_path,
                title=_figure_title(rows, title=title, suffix="Adaptive Strategy Profile"),
            ),
        ]
        prediction_output = _plot_prediction_accuracy(
            rows,
            output_path=prediction_path,
            title=_figure_title(rows, title=title, suffix="Adaptive Prediction Accuracy by Epoch"),
        )
        if prediction_output is not None:
            outputs.append(prediction_output)
    else:
        outputs = [
            _plot_metric_grid(
                rows,
                output_path=performance_path,
                title=_figure_title(rows, title=title, suffix="Performance Comparison"),
                onchain=False,
            ),
            _plot_metric_grid(
                rows,
                output_path=onchain_path,
                title=_figure_title(rows, title=title, suffix="On-Chain Anchor Comparison"),
                onchain=True,
            ),
            _plot_strategy_balance(
                rows,
                output_path=balance_path,
                title=_figure_title(rows, title=title, suffix="Strategy Trade-off View"),
            ),
        ]
        prediction_output = _plot_prediction_accuracy(
            rows,
            output_path=prediction_path,
            title=_figure_title(rows, title=title, suffix="Adaptive Prediction Accuracy by Epoch"),
        )
        if prediction_output is not None:
            outputs.append(prediction_output)
    if not _is_aggregate(rows):
        timeline_path = output_root / f"{source.stem}_timeline.png"
        overheads_path = output_root / f"{source.stem}_overheads.png"
        timeline_output = _plot_stream_timeline(
            rows,
            output_path=timeline_path,
            title=_figure_title(rows, title=title, suffix="Executed Queries Over Time"),
        )
        overheads_output = _plot_stream_overheads(
            rows,
            output_path=overheads_path,
            title=_figure_title(rows, title=title, suffix="Storage, Proof, and Build Overheads"),
        )
        if timeline_output is not None:
            outputs.append(timeline_output)
        if overheads_output is not None:
            outputs.append(overheads_output)
    return outputs
