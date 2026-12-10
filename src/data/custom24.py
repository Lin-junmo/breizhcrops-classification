"""BreizhCrops 2017 L2A 的确定性 24 期半月预处理。

规则：

* 24 个窗口 = 每月两个区间，左闭右开：
  - 第 2m 个窗口：当月 1 日至 16 日；
  - 第 2m+1 个窗口：当月 16 日至下月 1 日；
  - 12 月第二个窗口截止到次年 1 月 1 日。
* 对每个窗口、每个波段，取有效观测的中位数。
* 有效观测要求：doa 有限且位于目标年份；10 个光谱波段均有限、非负且
  不全为零。CLD/EDG/SAT 不参与过滤；负值和全零行只统计并排除。
* ``X`` 保存中位数原始反射率乘以 ``1e-4``；缺失窗口为 NaN、mask=0、
  count=0。NaN 是显式占位符，不代表真实零反射率。
* ``Q`` 保存 CLD/EDG/SAT 的逐窗口中位数，供后续质量敏感性分析使用。
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd

from .official45 import (
    L2A_COLUMNS,
    SPECTRAL_BANDS,
    YEAR,
    collect_h5_keys,
    make_key_maps,
    resolve_h5_key,
)


BIN_COUNT = 24
NS_PER_DAY = 86_400_000_000_000
EPOCH = date(1970, 1, 1)
QUALITY_NAMES = ["CLD", "EDG", "SAT"]
DEFAULT_SCALE = 1e-4


def bin_boundaries(year: int = YEAR) -> List[Dict[str, Any]]:
    """返回 24 个窗口的起止日期，结束日期为右开区间端点。"""
    out: List[Dict[str, Any]] = []
    for month in range(1, 13):
        first = date(year, month, 1)
        mid = date(year, month, 16)
        nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
        out.append({"bin_index": (month - 1) * 2, "start": first.isoformat(),
                    "end_exclusive": mid.isoformat(), "period": f"{month:02d}-01-15"})
        out.append({"bin_index": (month - 1) * 2 + 1, "start": mid.isoformat(),
                    "end_exclusive": nxt.isoformat(), "period": f"{month:02d}-16-end"})
    return out


def date_to_bin(d: date, year: int = YEAR) -> int:
    if d.year != year:
        raise ValueError(f"date {d} is outside {year}")
    return (d.month - 1) * 2 + (1 if d.day >= 16 else 0)


def day_to_bin(day: int, year: int = YEAR) -> int:
    return date_to_bin(EPOCH + timedelta(days=int(day)), year=year)


def day_to_date(day: int) -> date:
    return EPOCH + timedelta(days=int(day))


def aggregate_raw(raw: np.ndarray, year: int = YEAR,
                  scale: float = DEFAULT_SCALE) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """将一个地块的原始 H5 数组聚合为 24 个窗口。

    返回 ``(X, mask, count, Q, stats)``：
    X 为 [24,10] float32（缺失为 NaN），mask/count 为 [24] uint8，
    Q 为 [24,3] float32（CLD/EDG/SAT 中位数，缺失为 NaN）。
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != len(L2A_COLUMNS):
        raise ValueError(f"expected raw shape (T,{len(L2A_COLUMNS)}), got {raw.shape}")
    T = int(raw.shape[0])
    X = np.full((BIN_COUNT, len(SPECTRAL_BANDS)), np.nan, dtype=np.float32)
    Q = np.full((BIN_COUNT, len(QUALITY_NAMES)), np.nan, dtype=np.float32)
    count = np.zeros(BIN_COUNT, dtype=np.uint8)
    stats: Dict[str, Any] = {
        "raw_observations": T,
        "valid_observations": 0,
        "nonfinite_spectral_rows": 0,
        "all_zero_rows": 0,
        "negative_rows": 0,
        "outside_year_rows": 0,
        "nonfinite_quality_values": 0,
        "spectral_min": None,
        "spectral_max": None,
        "gt_10000_values": 0,
        "gt_15000_values": 0,
    }
    if T == 0:
        return X, np.zeros(BIN_COUNT, dtype=np.uint8), count, Q, stats

    doa = raw[:, 0]
    spec = raw[:, 1:11]
    qual = raw[:, 11:14]
    finite_doa = np.isfinite(doa)
    finite_spec = np.isfinite(spec).all(axis=1)
    nonnegative = (spec >= 0).all(axis=1)
    all_zero = np.all(spec == 0, axis=1)
    in_year = np.isfinite(doa)
    if finite_doa.any():
        days_all = np.floor(doa[finite_doa] / NS_PER_DAY).astype(np.int64)
        in_year_sub = np.array([day_to_date(int(d)).year == year for d in days_all])
        in_year = np.zeros(T, dtype=bool)
        in_year[np.where(finite_doa)[0]] = in_year_sub
    valid = finite_doa & in_year & finite_spec & nonnegative & (~all_zero)

    finite_vals = spec[np.isfinite(spec)]
    if finite_vals.size:
        stats["spectral_min"] = float(finite_vals.min())
        stats["spectral_max"] = float(finite_vals.max())
    stats["nonfinite_spectral_rows"] = int((~finite_spec).sum())
    stats["all_zero_rows"] = int(all_zero.sum())
    stats["negative_rows"] = int((~nonnegative).sum())
    stats["outside_year_rows"] = int((~in_year).sum())
    stats["nonfinite_quality_values"] = int((~np.isfinite(qual)).sum())
    if finite_vals.size:
        stats["gt_10000_values"] = int((finite_vals > 10000).sum())
        stats["gt_15000_values"] = int((finite_vals > 15000).sum())
    stats["valid_observations"] = int(valid.sum())

    if not valid.any():
        return X, np.zeros(BIN_COUNT, dtype=np.uint8), count, Q, stats

    days = np.floor(doa[valid] / NS_PER_DAY).astype(np.int64)
    bins = np.array([day_to_bin(int(d), year=year) for d in days], dtype=np.int64)
    spec_valid = spec[valid]
    qual_valid = qual[valid]
    counts = np.bincount(bins, minlength=BIN_COUNT)
    if counts.max() > 255:
        raise ValueError(f"bin count {counts.max()} exceeds uint8; use uint16 variant")
    count[:] = counts.astype(np.uint8)
    for b in range(BIN_COUNT):
        m = bins == b
        if m.any():
            X[b] = (np.median(spec_valid[m], axis=0) * scale).astype(np.float32)
            Q[b] = np.nanmedian(qual_valid[m], axis=0).astype(np.float32)
    mask = (count > 0).astype(np.uint8)
    return X, mask, count, Q, stats


def load_cache(cache_dir: Path, mmap: bool = True) -> Dict[str, Any]:
    """读取 custom24 缓存数组、索引和元数据。"""
    cache_dir = Path(cache_dir)
    mode = "r" if mmap else None
    return {
        "X": np.load(cache_dir / "X.npy", mmap_mode=mode, allow_pickle=False),
        "mask": np.load(cache_dir / "mask.npy", mmap_mode=mode, allow_pickle=False),
        "count": np.load(cache_dir / "count.npy", mmap_mode=mode, allow_pickle=False),
        "Q": np.load(cache_dir / "Q.npy", mmap_mode=mode, allow_pickle=False),
        "id": np.load(cache_dir / "id.npy", mmap_mode=mode, allow_pickle=False),
        "label": np.load(cache_dir / "label.npy", mmap_mode=mode, allow_pickle=False),
        "region": np.load(cache_dir / "region.npy", mmap_mode=mode, allow_pickle=False),
        "split": np.load(cache_dir / "split.npy", mmap_mode=mode, allow_pickle=False),
        "T": np.load(cache_dir / "T.npy", mmap_mode=mode, allow_pickle=False),
        "valid_observations": np.load(cache_dir / "valid_observations.npy", mmap_mode=mode, allow_pickle=False),
        "index": pd.read_csv(cache_dir / "cache_index.csv"),
        "info": json.loads((cache_dir / "cache_info.json").read_text(encoding="utf-8")),
    }


def verify_cache(cache_dir: Path, data_root: Path, n_samples: int = 100,
                 seed: int = 42) -> Dict[str, Any]:
    """检查缓存结构，并从原始 H5 重算抽样行进行一致性验证。"""
    cache = load_cache(cache_dir, mmap=True)
    X, mask, count, Q = cache["X"], cache["mask"], cache["count"], cache["Q"]
    ids, region, split = cache["id"], cache["region"], cache["split"]
    index = cache["index"]
    N = len(ids)
    checks: Dict[str, Any] = {
        "n_rows": int(N),
        "X_shape": list(X.shape),
        "X_dtype": str(X.dtype),
        "mask_shape": list(mask.shape),
        "count_shape": list(count.shape),
        "Q_shape": list(Q.shape),
        "shape_ok": bool(X.shape == (N, BIN_COUNT, len(SPECTRAL_BANDS))
                         and mask.shape == (N, BIN_COUNT)
                         and count.shape == (N, BIN_COUNT)
                         and Q.shape == (N, BIN_COUNT, len(QUALITY_NAMES))),
        "ids_unique": bool(len(np.unique(ids)) == N),
        "index_rows_match": bool(len(index) == N and np.array_equal(index["row"].to_numpy(), np.arange(N))),
        "mask_count_consistent": bool(np.array_equal(np.asarray(mask), (np.asarray(count) > 0).astype(np.uint8))),
        "count_max": int(np.asarray(count).max()),
        "split_values": sorted(set(str(x) for x in split.tolist())),
        "region_values": sorted(set(str(x) for x in region.tolist())),
        "X_valid_finite": bool(np.isfinite(np.asarray(X[np.asarray(mask) == 1])).all()),
        "X_missing_nan": bool(np.isnan(np.asarray(X[np.asarray(mask) == 0])).all()),
        "Q_valid_finite": bool(np.isfinite(np.asarray(Q[np.asarray(mask) == 1])).all()),
        "Q_missing_nan": bool(np.isnan(np.asarray(Q[np.asarray(mask) == 0])).all()),
    }
    checks["all_checks"] = all(bool(checks[k]) for k in (
        "shape_ok", "ids_unique", "index_rows_match", "mask_count_consistent",
        "X_valid_finite", "X_missing_nan", "Q_valid_finite", "Q_missing_nan",
    ))
    rows = list(range(min(3, N)))
    if N > 3:
        rng = np.random.RandomState(seed)
        extra = rng.choice(N, size=min(max(int(n_samples) - len(rows), 0), N - len(rows)), replace=False)
        rows.extend(int(x) for x in extra)
    rows = sorted(set(rows))
    recompute = []
    mismatches = []
    for region_name, sub in index.iloc[rows].groupby("region", sort=True):
        h5_path = Path(data_root) / str(YEAR) / "L2A" / f"{region_name}.h5"
        with h5py.File(h5_path, "r") as h5:
            key_set, normalized = make_key_maps(collect_h5_keys(h5))
            for _, row in sub.iterrows():
                cache_row = int(row["row"])
                key = resolve_h5_key(row["source_path"], key_set, normalized)
                if key is None:
                    mismatches.append({"row": cache_row, "reason": "h5_key_missing"})
                    continue
                raw = np.asarray(h5[key])
                expected_x, expected_mask, expected_count, expected_q, expected_stats = aggregate_raw(raw)
                ok_x = bool(np.allclose(np.asarray(X[cache_row]), expected_x, equal_nan=True, atol=0, rtol=0))
                ok_mask = bool(np.array_equal(np.asarray(mask[cache_row]), expected_mask))
                ok_count = bool(np.array_equal(np.asarray(count[cache_row]), expected_count))
                ok_q = bool(np.allclose(np.asarray(Q[cache_row]), expected_q, equal_nan=True, atol=0, rtol=0))
                ok_valid = bool(int(cache["valid_observations"][cache_row]) == int(expected_stats["valid_observations"]))
                if not all((ok_x, ok_mask, ok_count, ok_q, ok_valid)):
                    mismatches.append({"row": cache_row, "id": int(row["id"]), "x": ok_x,
                                       "mask": ok_mask, "count": ok_count, "q": ok_q,
                                       "valid": ok_valid})
                recompute.append({"row": cache_row, "id": int(row["id"])})
    checks["recomputed_rows"] = len(recompute)
    checks["recompute_mismatches"] = mismatches
    checks["recompute_ok"] = bool(len(recompute) > 0 and not mismatches)
    checks["all_checks"] = bool(checks["all_checks"] and checks["recompute_ok"])
    return checks
