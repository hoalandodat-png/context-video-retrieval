"""Bộ xếp hạng lại tuyến tính học từ cặp đoạn đúng/sai (Pairwise Logistic Reranker).

Vector đặc trưng 10 chiều `phi(q, c)` giữ điểm chuẩn RRF làm tiên nghiệm `w_0`:
khi `w == w_0`, `w^T phi(c)` bằng đúng tổng điểm hợp nhất RRF phân tích.
Quá trình huấn luyện tối ưu hàm mất mát logistic theo cặp có phạt L2 quanh `w_0`,
chiếu không âm `w >= 0` và giữ nguyên thang trung bình của 6 kênh chính để không
làm trôi ngưỡng từ chối `min_rrf_score` và `min_peak_to_median_margin`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


FEATURE_NAMES: tuple[str, ...] = (
    "vote_image",
    "vote_asr",
    "vote_ocr",
    "vote_asr_sem",
    "vote_plateau",
    "vote_scene_ocr",
    "speech_corrob",
    "lex_coverage_aux",
    "visual_margin_aux",
    "multi_channel_aux",
)

PRIOR_WEIGHTS: np.ndarray = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
)


@dataclass(frozen=True)
class RerankTrainingQuery:
    qid: str
    target_vids: tuple[str, ...]
    features: np.ndarray  # shape: (M, 10)
    tious: np.ndarray     # shape: (M,)


def build_candidate_feature_vector(
    *,
    vote_image: float,
    vote_asr: float,
    vote_ocr: float,
    vote_asr_sem: float,
    vote_plateau: float,
    vote_scene_ocr: float,
    speech_corrob: float,
    best_lexical_cov: float,
    visual_margin: float,
    active_core_channels: int,
) -> np.ndarray:
    """Trích vector 10 đặc trưng có cùng đơn vị thang điểm RRF (~0.005 - 0.06)."""
    return np.array(
        [
            vote_image,
            vote_asr,
            vote_ocr,
            vote_asr_sem,
            vote_plateau,
            vote_scene_ocr,
            speech_corrob,
            0.008 * max(0.0, min(1.0, best_lexical_cov)),
            0.020 * max(0.0, visual_margin),
            0.004 if active_core_channels >= 2 else 0.0,
        ],
        dtype=np.float64,
    )


class PairwiseLinearReranker:
    """Bộ tính điểm tuyến tính `w^T phi(c)` huấn luyện bằng gradient descent có chiếu."""

    def __init__(self, weights: np.ndarray | list[float] | None = None) -> None:
        w = PRIOR_WEIGHTS.copy() if weights is None else np.asarray(weights, dtype=np.float64).copy()
        if w.shape != PRIOR_WEIGHTS.shape:
            raise ValueError(f"Kích thước trọng số không khớp: {w.shape} != {PRIOR_WEIGHTS.shape}")
        self.weights = w

    def score(self, feat: np.ndarray) -> float:
        return float(np.dot(self.weights, feat))

    def score_batch(self, feats: np.ndarray) -> np.ndarray:
        return np.asarray(feats @ self.weights, dtype=np.float64)

    def to_dict(self, metadata: dict[str, object] | None = None) -> dict[str, object]:
        payload: dict[str, object] = {
            "feature_names": list(FEATURE_NAMES),
            "prior_weights": [round(float(x), 6) for x in PRIOR_WEIGHTS],
            "weights": [round(float(x), 6) for x in self.weights],
        }
        if metadata:
            payload["metadata"] = metadata
        return payload

    def save(self, path: str | Path, metadata: dict[str, object] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(metadata), ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "PairwiseLinearReranker":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        names = tuple(raw.get("feature_names") or ())
        if names and names != FEATURE_NAMES:
            raise ValueError(f"Danh sách đặc trưng trong {path} lệch phiên bản mã nguồn")
        return cls(weights=raw["weights"])


_RERANKER_CACHE: dict[tuple[str, int], PairwiseLinearReranker] = {}


def get_cached_reranker(path: str | Path) -> PairwiseLinearReranker | None:
    p = Path(path)
    if not p.is_file():
        return None
    resolved = str(p.resolve())
    mtime = p.stat().st_mtime_ns
    key = (resolved, mtime)
    cached = _RERANKER_CACHE.get(key)
    if cached is None:
        cached = PairwiseLinearReranker.load(p)
        _RERANKER_CACHE.clear()
        _RERANKER_CACHE[key] = cached
    return cached


def _extract_training_pairs(
    queries: list[RerankTrainingQuery],
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh ma trận hiệu đặc trưng `(phi_pos - phi_neg)` và trọng số cặp từ `tIoU`."""
    diffs: list[np.ndarray] = []
    pair_weights: list[float] = []

    for q in queries:
        m = q.tious.shape[0]
        if m < 2:
            continue
        pos_idx = [i for i in range(m) if q.tious[i] >= 0.5]
        if not pos_idx:
            continue
        for i in pos_idx:
            ti = float(q.tious[i])
            for j in range(m):
                tj = float(q.tious[j])
                if ti - tj < 0.15:
                    continue
                if tj >= 0.7:
                    continue
                # Ưu tiên mạnh cặp phân biệt đúng/sai ở ngưỡng 0.5 và cặp tinh chỉnh biên >= 0.7
                tier_boost = 1.5 if (ti >= 0.7 and tj < 0.5) else (1.25 if ti >= 0.7 else 1.0)
                diffs.append(q.features[i] - q.features[j])
                pair_weights.append((ti - tj) * tier_boost)

    if not diffs:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.vstack(diffs), np.asarray(pair_weights, dtype=np.float64)


def train_pairwise_reranker(
    queries: list[RerankTrainingQuery],
    *,
    l2_reg: float = 1.5,
    logit_scale: float = 45.0,
    lr: float = 0.08,
    steps: int = 400,
) -> tuple[PairwiseLinearReranker, dict[str, float]]:
    """Huấn luyện trọng số `w` quanh tiên nghiệm `PRIOR_WEIGHTS` bằng projected gradient descent."""
    diffs, p_weights = _extract_training_pairs(queries)
    w = PRIOR_WEIGHTS.copy()
    if diffs.shape[0] == 0:
        return PairwiseLinearReranker(w), {"num_pairs": 0, "initial_loss": 0.0, "final_loss": 0.0}

    norm_pw = p_weights / float(np.sum(p_weights))

    def _loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        margins = logit_scale * (diffs @ vec)
        # log(1 + exp(-margins)) ổn định khi margin lớn
        loss_vec = np.logaddexp(0.0, -margins)
        data_loss = float(np.dot(norm_pw, loss_vec))
        reg_loss = 0.5 * l2_reg * float(np.sum((vec - PRIOR_WEIGHTS) ** 2))
        # sigmoid(-margins) = 1 / (1 + exp(margins))
        probs_neg = 1.0 / (1.0 + np.exp(np.clip(margins, -40.0, 40.0)))
        grad_data = -logit_scale * (diffs.T @ (norm_pw * probs_neg))
        grad_reg = l2_reg * (vec - PRIOR_WEIGHTS)
        return data_loss + reg_loss, grad_data + grad_reg

    init_loss, _ = _loss_and_grad(w)
    # Adam trên miền lồi kèm chiếu bảo toàn thang điểm RRF
    m_acc = np.zeros_like(w)
    v_acc = np.zeros_like(w)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        _, grad = _loss_and_grad(w)
        m_acc = beta1 * m_acc + (1.0 - beta1) * grad
        v_acc = beta2 * v_acc + (1.0 - beta2) * (grad * grad)
        m_hat = m_acc / (1.0 - beta1 ** step)
        v_hat = v_acc / (1.0 - beta2 ** step)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)

        # Chiếu miền hợp lệ: trọng số chính [0.25, 2.5], đặc trưng phụ [0.0, 0.6]
        w[:7] = np.clip(w[:7], 0.25, 2.50)
        w[7:] = np.clip(w[7:], 0.0, 0.60)
        # Bảo toàn thang điểm trung bình của 6 kênh RRF gốc để giữ ngưỡng từ chối ổn định
        mean_primary = float(np.mean(w[:6]))
        if mean_primary > 1e-6:
            w[:6] /= mean_primary

    final_loss, _ = _loss_and_grad(w)
    final_margins = diffs @ w
    init_margins = diffs @ PRIOR_WEIGHTS
    stats = {
        "num_pairs": int(diffs.shape[0]),
        "initial_loss": round(init_loss, 6),
        "final_loss": round(final_loss, 6),
        "initial_pair_acc": round(float(np.mean(init_margins > 0)), 4),
        "final_pair_acc": round(float(np.mean(final_margins > 0)), 4),
    }
    return PairwiseLinearReranker(w), stats
