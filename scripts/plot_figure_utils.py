from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from figure_paths import REPO_ROOT

# Set this before importing Matplotlib. Respect a cache location set by the caller.
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "logs" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


BYTES_PER_MB = 1024 * 1024
TEXT_COLOR = "#303030"

STRATEGY_ORDER = [
    "adaptive",
    "merkle_bplus",
    "merkle_trie",
    "fenwick_tree",
    "auth_set",
]

STRATEGY_LABELS = {
    "adaptive": "Adaptive",
    "merkle_bplus": "MB+",
    "merkle_trie": "MTrie",
    "fenwick_tree": "Fenwick",
    "auth_set": "AuthSet",
}

STRUCTURE_LABELS = {
    "merkle_bplus": "MB+",
    "merkle_trie": "MTrie",
    "fenwick_tree": "Fenwick",
    "auth_set": "AuthSet",
}

QUERY_TYPE_LABELS = {
    "agg_sum": "AggSum",
    "bool": "Bool",
    "exact": "Exact",
    "prefix_hash": "Prefix",
    "range": "Range",
}

EPOCH_COLORS = {
    30: "#D9EAF2",
    50: "#8FB7D3",
    80: "#476A92",
}

STRUCTURE_COLORS = {
    "merkle_bplus": "#476A92",
    "merkle_trie": "#8FB7D3",
    "fenwick_tree": "#94C59A",
    "auth_set": "#D9C7A3",
}

QUERY_TYPE_COLORS = {
    "agg_sum": "#D9EAF2",
    "bool": "#D8E9DA",
    "exact": "#E8D6C9",
    "prefix_hash": "#C9B8D8",
    "range": "#D8C96F",
}

STRATEGY_COLORS = {
    "adaptive": "#3D7A5B",
    "merkle_bplus": "#476A92",
    "merkle_trie": "#8FB7D3",
    "fenwick_tree": "#94C59A",
    "auth_set": "#D9C7A3",
}


def configure_plot_style(*, compact: bool = False, legend_size: int | None = None) -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred_fonts = [
        "Noto Serif CJK SC",
        "Noto Serif CJK JP",
        "Songti SC",
        "SimSun",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Source Han Serif SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Liberation Serif",
        "Times New Roman",
        "DejaVu Serif",
    ]
    font_family = [name for name in preferred_fonts if name in available_fonts] or ["DejaVu Serif"]
    plt.rcParams.update(
        {
            "font.family": font_family,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "font.size": 10 if compact else 12,
            "axes.labelsize": 10 if compact else 12,
            "xtick.labelsize": 9 if compact else 11,
            "ytick.labelsize": 9 if compact else 12,
            "legend.fontsize": legend_size if legend_size is not None else (9 if compact else 11),
        }
    )


def read_rows(csv_paths: Sequence[Path]) -> List[Dict[str, str]]:
    _set_csv_field_limit()
    rows: List[Dict[str, str]] = []
    for csv_path in csv_paths:
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def to_float(value: str | None) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def to_int(value: str | None) -> int:
    if value is None:
        return 0
    try:
        return int(float(value))
    except ValueError:
        return 0


def available_epochs(rows: Iterable[Dict[str, str]]) -> List[int]:
    epochs = {to_int(row.get("epochs")) for row in rows}
    return sorted(epoch for epoch in epochs if epoch > 0)


def available_strategies(rows: Iterable[Dict[str, str]]) -> List[str]:
    discovered = {row.get("strategy", "") for row in rows}
    ordered = [strategy for strategy in STRATEGY_ORDER if strategy in discovered]
    ordered.extend(sorted(strategy for strategy in discovered if strategy and strategy not in STRATEGY_ORDER))
    return ordered


def parse_json_mapping(cell: str | None) -> Dict[str, object]:
    if not cell:
        return {}
    try:
        payload = json.loads(cell)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def parse_json_series(cell: str | None) -> List[Dict[str, object]]:
    if not cell:
        return []
    try:
        payload = json.loads(cell)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def adaptive_rows_by_epoch(rows: Sequence[Dict[str, str]]) -> Dict[int, Dict[str, str]]:
    result: Dict[int, Dict[str, str]] = {}
    for row in rows:
        if row.get("strategy") == "adaptive":
            result[to_int(row.get("epochs"))] = row
    return dict(sorted(result.items()))


def style_spines(ax: plt.Axes, *, linewidth: float = 1.9) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TEXT_COLOR)
        spine.set_linewidth(linewidth)


def hotspot_counts(row: Dict[str, str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for point in parse_json_series(row.get("hotspot_prediction_series")):
        name = str(point.get("actual_hotspot", ""))
        if name:
            counts[name] = counts.get(name, 0) + 1
    return counts


def structure_counts(row: Dict[str, str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in parse_json_mapping(row.get("chosen_structures")).values():
        name = str(value)
        if name:
            counts[name] = counts.get(name, 0) + 1
    return counts


def nice_tick_interval(max_value: float) -> int:
    if max_value <= 100:
        return 20
    if max_value <= 250:
        return 50
    if max_value <= 600:
        return 100
    if max_value <= 1200:
        return 200
    magnitude = 10 ** math.floor(math.log10(max_value))
    return int(max(magnitude, round(max_value / 5 / magnitude) * magnitude))


def sample_values(values: Sequence[float], *, max_points: int, seed: int) -> List[float]:
    if len(values) <= max_points:
        return list(values)
    sampler = random.Random(seed)
    return sampler.sample(list(values), max_points)


def _set_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10
