from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from skyeye.core.models import HotnessForecast, Query, QueryType, StructureType


logger = logging.getLogger("learning.predictor")

QUERY_TYPE_ORDER = [
    QueryType.BOOL,
    QueryType.EXACT,
    QueryType.PREFIX_HASH,
    QueryType.RANGE,
    QueryType.AGG_SUM,
]

QUERY_TYPE_TO_STRUCTURE = {
    QueryType.BOOL: StructureType.AUTH_SET,
    QueryType.EXACT: StructureType.MERKLE_BPLUS,
    QueryType.PREFIX_HASH: StructureType.MERKLE_TRIE,
    QueryType.RANGE: StructureType.MERKLE_BPLUS,
    QueryType.AGG_SUM: StructureType.FENWICK_TREE,
}

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent / "PatchTST_self_supervised"
DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "patchtst_workload_distribution_cw64_tw1_patch16_stride8_fd8_epochs20_model1.pth"


class Predictor(Protocol):
    def forecast(self, recent_queries: List[Query], current_state: Dict[str, Any]) -> HotnessForecast:
        ...


@dataclass
class PatchTSTSelfSupervisedConfig:
    project_root: str
    checkpoint_path: str = ""
    seq_len: int = 64
    pred_len: int = 1
    patch_len: int = 16
    stride: int = 8
    query_window_size: int = 40
    feature_dim: int = 8
    n_layers: int = 3
    n_heads: int = 4
    d_model: int = 128
    d_ff: int = 256
    dropout: float = 0.1
    head_dropout: float = 0.0
    device: str = "cpu"
    debug: bool = False


def _is_truthy(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on", "debug"}


def _query_scores_to_structure_scores(query_type_scores: Dict[str, float]) -> Dict[str, float]:
    scores: Dict[str, float] = {
        StructureType.AUTH_SET.value: 0.0,
        StructureType.MERKLE_BPLUS.value: 0.0,
        StructureType.MERKLE_TRIE.value: 0.0,
        StructureType.FENWICK_TREE.value: 0.0,
    }
    for qtype in QUERY_TYPE_ORDER:
        scores[QUERY_TYPE_TO_STRUCTURE[qtype].value] += query_type_scores.get(qtype.value, 0.0)
    return scores


class EmpiricalFrequencyPredictor:
    """
    Deterministic fallback predictor used when the PatchTST model is unavailable
    or not yet trained for the new five-query-type workload.
    """

    def forecast(self, recent_queries: List[Query], current_state: Dict[str, Any]) -> HotnessForecast:
        if not recent_queries:
            query_type_scores = {qtype.value: 0.0 for qtype in QUERY_TYPE_ORDER}
            structure_scores = _query_scores_to_structure_scores(query_type_scores)
            structure_scores[StructureType.MERKLE_BPLUS.value] = 1.0
            return HotnessForecast(
                epoch_hint=current_state.get("latest_epoch"),
                structure_scores=structure_scores,
                query_type_scores=query_type_scores,
                extra={"mode": "empirical-frequency", "empty_history": True},
            )

        counts = Counter(query.qtype.value for query in recent_queries)
        total = float(len(recent_queries))
        query_type_scores = {
            qtype.value: counts.get(qtype.value, 0) / total
            for qtype in QUERY_TYPE_ORDER
        }
        return HotnessForecast(
            epoch_hint=current_state.get("latest_epoch"),
            structure_scores=_query_scores_to_structure_scores(query_type_scores),
            query_type_scores=query_type_scores,
            extra={"mode": "empirical-frequency", "sample_size": len(recent_queries)},
        )


class ResilientPredictor:
    def __init__(self, primary: Predictor, fallback: Optional[Predictor] = None) -> None:
        self.primary = primary
        self.fallback = fallback or EmpiricalFrequencyPredictor()
        self._last_warning = ""

    def forecast(self, recent_queries: List[Query], current_state: Dict[str, Any]) -> HotnessForecast:
        try:
            forecast = self.primary.forecast(recent_queries, current_state)
            forecast.extra.setdefault("fallback_used", False)
            return forecast
        except Exception as exc:
            warning = str(exc)
            if warning != self._last_warning:
                logger.warning("primary predictor unavailable, falling back to empirical predictor: %s", exc)
                self._last_warning = warning
            forecast = self.fallback.forecast(recent_queries, current_state)
            forecast.extra["fallback_used"] = True
            forecast.extra["primary_error"] = str(exc)
            return forecast


class PatchTSTSelfSupervisedPredictor:
    def __init__(self, config: PatchTSTSelfSupervisedConfig) -> None:
        self.config = config
        self._ready = False
        self._init_error = ""
        self._torch = None
        self._model = None
        self._num_patch = 0
        self._loaded_checkpoint = ""
        self._forecast_count = 0
        self._setup()

    @property
    def ready(self) -> bool:
        return self._ready

    def _debug(self, message: str) -> None:
        if self.config.debug:
            logger.debug("[PatchTST-SS] %s", message)

    def _setup(self) -> None:
        self._debug(
            f"setup start project_root={self.config.project_root} seq_len={self.config.seq_len} "
            f"pred_len={self.config.pred_len} patch_len={self.config.patch_len} stride={self.config.stride}"
        )
        try:
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on environment
            self._init_error = f"torch unavailable: {exc}"
            return

        project_root = Path(self.config.project_root).expanduser().resolve()
        if not project_root.exists():
            self._init_error = f"PatchTST self-supervised root not found: {project_root}"
            return

        try:
            if project_root == DEFAULT_PROJECT_ROOT:
                from .PatchTST_self_supervised.src.models.patchTST import PatchTST
            else:
                # An external checkout uses the original PatchTST package name.
                sys.path.insert(0, str(project_root))
                try:
                    from src.models.patchTST import PatchTST
                finally:
                    sys.path.pop(0)
        except Exception as exc:  # pragma: no cover - depends on environment
            self._init_error = f"import self-supervised PatchTST failed: {exc}"
            return

        nvars = self.config.feature_dim
        if self.config.patch_len <= 0 or self.config.stride <= 0 or self.config.seq_len <= 0:
            self._init_error = "invalid patch hyper-parameters"
            return
        if self.config.query_window_size <= 0:
            self._init_error = "invalid query window size"
            return
        if self.config.feature_dim < len(QUERY_TYPE_ORDER):
            self._init_error = "feature_dim must cover all query type distribution features"
            return
        self._num_patch = (max(self.config.seq_len, self.config.patch_len) - self.config.patch_len) // self.config.stride + 1

        model = PatchTST(
            c_in=nvars,
            target_dim=self.config.pred_len,
            patch_len=self.config.patch_len,
            stride=self.config.stride,
            num_patch=self._num_patch,
            n_layers=self.config.n_layers,
            n_heads=self.config.n_heads,
            d_model=self.config.d_model,
            shared_embedding=True,
            d_ff=self.config.d_ff,
            dropout=self.config.dropout,
            head_dropout=self.config.head_dropout,
            act="relu",
            head_type="prediction",
            res_attention=False,
        )

        try:
            if not self.config.checkpoint_path:
                self._init_error = "checkpoint not provided"
                return
            ckpt = Path(self.config.checkpoint_path).expanduser().resolve()
            if not ckpt.exists():
                self._init_error = f"checkpoint not found: {ckpt}"
                return
            state = torch.load(str(ckpt), map_location=self.config.device, weights_only=True)
            if isinstance(state, dict):
                if "state_dict" in state and isinstance(state["state_dict"], dict):
                    state = state["state_dict"]
                elif "model" in state and isinstance(state["model"], dict):
                    state = state["model"]
            model.load_state_dict(state, strict=True)
            self._loaded_checkpoint = str(ckpt)

            model.to(self.config.device)
            model.eval()
            self._torch = torch
            self._model = model
            self._ready = True
            self._init_error = ""
        except Exception as exc:  # pragma: no cover - depends on environment
            self._init_error = f"load checkpoint failed: {exc}"
            self._ready = False
            self._model = None
            self._torch = None

    def _query_bool_metadata(self, query: Query, *names: str) -> bool:
        for name in names:
            value = query.metadata.get(name)
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
        return False

    def _query_float_metadata(self, query: Query, *names: str) -> float:
        for name in names:
            value = query.metadata.get(name)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return 0.0

    def _aggregate_window(self, queries: List[Query]) -> List[float]:
        if not queries:
            return [0.0] * self.config.feature_dim

        counts = Counter(query.qtype.value for query in queries)
        total = float(len(queries))
        features = [
            counts.get(qtype.value, 0) / total
            for qtype in QUERY_TYPE_ORDER
        ]
        gf_ratio = sum(
            1.0
            for query in queries
            if self._query_bool_metadata(query, "gf", "used_gf", "used_gf_ads", "fallback_used")
        ) / total
        avg_latency = sum(
            self._query_float_metadata(query, "latency_ms", "query_ms", "cost", "cost_ms")
            for query in queries
        ) / total
        avg_proof_size = sum(
            self._query_float_metadata(query, "proof_size_bytes", "proof_size", "proof_bytes", "proofsize")
            for query in queries
        ) / total
        features.extend([gf_ratio, avg_latency, avg_proof_size])
        if len(features) < self.config.feature_dim:
            features.extend([0.0] * (self.config.feature_dim - len(features)))
        return features[: self.config.feature_dim]

    def _minmax_scale_columns(self, vectors: List[List[float]], columns: List[int]) -> None:
        for col in columns:
            values = [row[col] for row in vectors]
            lo = min(values)
            hi = max(values)
            denom = hi - lo
            if denom <= 1e-12:
                for row in vectors:
                    row[col] = 0.0
            else:
                for row in vectors:
                    row[col] = (row[col] - lo) / (denom + 1e-12)

    def _encode_recent_queries(self, recent_queries: List[Query]) -> List[List[float]]:
        seq_len = self.config.seq_len
        window_size = self.config.query_window_size
        tail = recent_queries[-seq_len * window_size :]
        windows = [
            tail[i : i + window_size]
            for i in range(0, len(tail), window_size)
            if tail[i : i + window_size]
        ]
        windows = windows[-seq_len:]
        vectors: List[List[float]] = [[0.0] * self.config.feature_dim for _ in range(seq_len)]
        offset = seq_len - len(windows)
        for i, window in enumerate(windows):
            vectors[offset + i] = self._aggregate_window(window)
        if self.config.feature_dim > len(QUERY_TYPE_ORDER) + 1:
            self._minmax_scale_columns(vectors, list(range(len(QUERY_TYPE_ORDER) + 1, self.config.feature_dim)))
        return vectors

    def _build_patch_input(self, seq_vectors: List[List[float]]) -> Any:
        if self._torch is None:
            raise RuntimeError("torch is not initialized")
        if len(seq_vectors) < self.config.patch_len:
            pad = [[0.0] * self.config.feature_dim for _ in range(self.config.patch_len - len(seq_vectors))]
            seq_vectors = pad + seq_vectors
        tx = self._torch.tensor([seq_vectors], dtype=self._torch.float32, device=self.config.device)
        return tx.unfold(dimension=1, size=self.config.patch_len, step=self.config.stride)

    def forecast(self, recent_queries: List[Query], current_state: Dict[str, Any]) -> HotnessForecast:
        if not self._ready or self._model is None or self._torch is None:
            raise RuntimeError(f"PatchTST predictor is not ready: {self._init_error}")

        self._forecast_count += 1
        tx = self._build_patch_input(self._encode_recent_queries(recent_queries))
        with self._torch.no_grad():
            out = self._model(tx)

        predicted_features = out[0, -1, : len(QUERY_TYPE_ORDER)]
        nonnegative = self._torch.clamp(predicted_features, min=0.0) + 1e-8
        probs = (nonnegative / nonnegative.sum()).detach().cpu().tolist()
        query_type_scores = {qtype.value: float(p) for qtype, p in zip(QUERY_TYPE_ORDER, probs)}
        structure_scores = _query_scores_to_structure_scores(query_type_scores)
        return HotnessForecast(
            epoch_hint=current_state.get("latest_epoch"),
            structure_scores=structure_scores,
            query_type_scores=query_type_scores,
            extra={
                "mode": "patchtst-self-supervised",
                "semantic_mode": "window-distribution-regression",
                "loaded_checkpoint": self._loaded_checkpoint,
                "forecast_count": self._forecast_count,
                "num_patch": self._num_patch,
                "seq_len": self.config.seq_len,
                "query_window_size": self.config.query_window_size,
                "feature_dim": self.config.feature_dim,
                "postprocess": "relu_eps_normalize_first_query_type_features",
            },
        )


def build_patchtst_predictor_from_env() -> Predictor:
    project_root = os.getenv("PATCHTST_PROJECT_ROOT", str(DEFAULT_PROJECT_ROOT))
    checkpoint_path = os.getenv("PATCHTST_CHECKPOINT", str(DEFAULT_CHECKPOINT_PATH))
    return build_patchtst_predictor(
        project_root=project_root,
        checkpoint_path=checkpoint_path,
        seq_len=int(os.getenv("PATCHTST_SEQ_LEN", "64")),
        pred_len=int(os.getenv("PATCHTST_PRED_LEN", "1")),
        patch_len=int(os.getenv("PATCHTST_PATCH_LEN", "16")),
        stride=int(os.getenv("PATCHTST_STRIDE", "8")),
        query_window_size=int(os.getenv("PATCHTST_QUERY_WINDOW_SIZE", "40")),
        feature_dim=int(os.getenv("PATCHTST_FEATURE_DIM", "8")),
        n_layers=int(os.getenv("PATCHTST_N_LAYERS", "3")),
        n_heads=int(os.getenv("PATCHTST_N_HEADS", "4")),
        d_model=int(os.getenv("PATCHTST_D_MODEL", "128")),
        d_ff=int(os.getenv("PATCHTST_D_FF", "256")),
        dropout=float(os.getenv("PATCHTST_DROPOUT", "0.1")),
        head_dropout=float(os.getenv("PATCHTST_HEAD_DROPOUT", "0.0")),
        device=os.getenv("PATCHTST_DEVICE", "cpu"),
        debug=_is_truthy(os.getenv("PATCHTST_DEBUG")),
    )


def build_patchtst_predictor(
    project_root: Optional[str] = None,
    checkpoint_path: str = "",
    seq_len: int = 64,
    pred_len: int = 1,
    patch_len: int = 16,
    stride: int = 8,
    query_window_size: int = 40,
    feature_dim: int = 8,
    n_layers: int = 3,
    n_heads: int = 4,
    d_model: int = 128,
    d_ff: int = 256,
    dropout: float = 0.1,
    head_dropout: float = 0.0,
    device: str = "cpu",
    debug: bool = False,
) -> Predictor:
    cfg = PatchTSTSelfSupervisedConfig(
        project_root=project_root or str(DEFAULT_PROJECT_ROOT),
        checkpoint_path=checkpoint_path or str(DEFAULT_CHECKPOINT_PATH),
        seq_len=seq_len,
        pred_len=pred_len,
        patch_len=patch_len,
        stride=stride,
        query_window_size=query_window_size,
        feature_dim=feature_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        d_model=d_model,
        d_ff=d_ff,
        dropout=dropout,
        head_dropout=head_dropout,
        device=device,
        debug=debug,
    )
    if cfg.debug and not logging.getLogger().handlers:
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    primary = PatchTSTSelfSupervisedPredictor(cfg)
    return ResilientPredictor(primary=primary, fallback=EmpiricalFrequencyPredictor())
