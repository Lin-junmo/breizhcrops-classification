"""custom24 缓存的训练集拟合、缺失填补和模型输入构造。

说明：

* 所有统计量只在 ``split == "train"`` 的有效观测上拟合；
* 缺失窗口（mask=0）会为模型输入填补，但 RF 保留 mask/count 特征，
  Transformer 保留 attention mask；
* 不使用地块 ID、区域编号或标签作为预测特征。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

import numpy as np

from .custom24 import BIN_COUNT, SPECTRAL_BANDS


def validate_masks(mask: np.ndarray, name: str = "mask") -> None:
    """检查 mask 形状，并拒绝完全没有有效窗口的地块。"""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape[1] != BIN_COUNT:
        raise ValueError(f"{name}: expected [N,{BIN_COUNT}], got {mask.shape}")
    all_missing = np.where(mask.sum(axis=1) == 0)[0]
    if len(all_missing):
        raise ValueError(f"{name}: {len(all_missing)} parcels have no valid bins; "
                         f"first rows={all_missing[:10].tolist()}")


def fit_train_stats(
    X: np.ndarray,
    mask: np.ndarray,
    train_idx: np.ndarray,
) -> Dict[str, Any]:
    """仅在训练集有效窗口上拟合每个波段的中位数、均值和标准差。"""
    train_idx = np.asarray(train_idx, dtype=np.int64)
    m = np.asarray(mask[train_idx]).astype(bool)
    validate_masks(m, "train mask")
    Xtr = np.asarray(X[train_idx])
    medians = np.empty(len(SPECTRAL_BANDS), dtype=np.float64)
    means = np.empty(len(SPECTRAL_BANDS), dtype=np.float64)
    stds = np.empty(len(SPECTRAL_BANDS), dtype=np.float64)
    counts = np.empty(len(SPECTRAL_BANDS), dtype=np.int64)
    for b in range(len(SPECTRAL_BANDS)):
        vals = Xtr[:, :, b][m]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            raise ValueError(f"no valid training values for band {b}")
        medians[b] = float(np.median(vals))
        means[b] = float(vals.mean())
        std = float(vals.std())
        stds[b] = std if std > 1e-8 else 1.0
        counts[b] = int(vals.size)
    return {
        "bands": list(SPECTRAL_BANDS),
        "medians": medians.tolist(),
        "means": means.tolist(),
        "stds": stds.tolist(),
        "valid_counts": counts.tolist(),
        "fit_split": "train",
        "note": "median used for imputation; mean/std fitted on training valid bins only",
    }


def fill_missing(X: np.ndarray, mask: np.ndarray, medians: Iterable[float]) -> np.ndarray:
    """用各波段训练集中位数填补 mask=0 的窗口。"""
    X = np.asarray(X, dtype=np.float32)
    mask = np.asarray(mask).astype(bool)
    out = np.array(X, dtype=np.float32, copy=True)
    med = np.asarray(list(medians), dtype=np.float32)
    missing = ~mask
    for b in range(len(SPECTRAL_BANDS)):
        out[:, :, b][missing] = med[b]
    if not np.isfinite(out).all():
        raise ValueError("imputation left non-finite values")
    return out


def standardize_valid(X: np.ndarray, mask: np.ndarray,
                      means: Iterable[float], stds: Iterable[float]) -> np.ndarray:
    """使用训练集统计量标准化有效窗口，缺失窗口置为 0。"""
    X = np.asarray(X, dtype=np.float32)
    mask = np.asarray(mask).astype(bool)
    means = np.asarray(list(means), dtype=np.float32)
    stds = np.asarray(list(stds), dtype=np.float32)
    out = np.zeros_like(X, dtype=np.float32)
    for b in range(len(SPECTRAL_BANDS)):
        v = (X[:, :, b] - means[b]) / stds[b]
        out[:, :, b] = np.where(mask, v, 0.0).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("standardization left non-finite values")
    return out


def build_rf_features(X: np.ndarray, mask: np.ndarray, count: np.ndarray,
                      stats: Dict[str, Any]) -> Tuple[np.ndarray, list]:
    """返回 [N,240+24+24] 的 float32 特征及其名称。"""
    mask = np.asarray(mask).astype(np.uint8)
    count = np.asarray(count).astype(np.uint8)
    Xf = fill_missing(X, mask, stats["medians"])
    spectral = Xf.reshape(Xf.shape[0], BIN_COUNT * len(SPECTRAL_BANDS))
    features = np.concatenate(
        [spectral, mask.astype(np.float32), count.astype(np.float32)], axis=1
    )
    names = [f"t{t:02d}_{b}" for t in range(BIN_COUNT) for b in SPECTRAL_BANDS]
    names += [f"mask_{t:02d}" for t in range(BIN_COUNT)]
    names += [f"count_{t:02d}" for t in range(BIN_COUNT)]
    if features.shape[1] != 288:
        raise ValueError(f"expected 288 features, got {features.shape[1]}")
    if not np.isfinite(features).all():
        raise ValueError("RF features contain non-finite values")
    return features.astype(np.float32), names


def build_transformer_inputs(X: np.ndarray, mask: np.ndarray,
                             stats: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """构造 Transformer 输入：填补、标准化并返回有效位置 mask。"""
    validate_masks(mask)
    Xs = standardize_valid(fill_missing(X, mask, stats["medians"]), mask,
                           stats["means"], stats["stds"])
    return Xs.astype(np.float32), np.asarray(mask).astype(bool)
