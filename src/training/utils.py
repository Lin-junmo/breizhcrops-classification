"""训练随机种子与类别权重辅助函数。"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 随机种子，并关闭 cudnn 自动调优。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_class_weights(
    mode: str,
    y_train: np.ndarray,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """按 ``plain``、``weighted`` 或 ``sqrt`` 方案构造交叉熵类别权重。"""
    counts = np.bincount(y_train.astype(np.int64), minlength=9).astype(np.float64)
    present = counts > 0
    if mode == "plain":
        return None, {"mode": "plain", "counts": counts.tolist(), "weights": [1.0] * 9,
                      "formula": "no class weighting"}
    raw = np.zeros(9, dtype=np.float64)
    raw[present] = len(y_train) / (present.sum() * counts[present])
    if mode == "weighted":
        weights = raw
        formula = "w_c = N / (K_present * count_c); absent classes 0"
    elif mode == "sqrt":
        weights = np.sqrt(raw)
        formula = "w_c = sqrt(N / (K_present * count_c)); absent classes 0"
    else:
        raise ValueError(f"unknown ce mode: {mode}")
    return weights.astype(np.float32), {"mode": mode, "counts": counts.tolist(),
                                        "weights": weights.tolist(), "formula": formula}
