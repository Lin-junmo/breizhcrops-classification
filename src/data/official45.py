"""official45 固定长度输入管线。

采样规则与官方 ``get_default_transform`` 一致：从每个地块的原始观测序列中
选择 45 个索引，保留 10 个光谱波段，并乘以 ``1e-4``。本项目将全局随机数
生成器替换为按地块 ID 派生的 ``numpy.random.RandomState``，以获得可重复的
缓存；这不是对官方采样规则的修改。

HDF5 行序即时间顺序。已验证地块日期严格递增，因此排序后的 45 个索引仍保持
时间先后。``sample_official45`` 不依赖 torch，便于在基础环境中构建缓存。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd


REGIONS = ["frh01", "frh02", "frh03", "frh04"]
REGION_SPLIT = {"frh01": "train", "frh02": "train", "frh03": "val", "frh04": "test"}
YEAR = 2017
LEVEL = "L2A"
SEQUENCE_LENGTH = 45
SPECTRAL_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
L2A_COLUMNS = ["doa"] + SPECTRAL_BANDS + ["CLD", "EDG", "SAT"]
SPECTRAL_SLICE = slice(1, 11)  # 14 列 L2A 数组中的第 1..10 列
GLOBAL_SEED = 42
SEED_MULTIPLIER = 1_000_003
SEED_MODULUS = 2**32 - 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_mapping(data_root: Path) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, str]]:
    path = data_root / "classmapping.csv"
    mapping = pd.read_csv(path, index_col=0)
    mapping["code"] = mapping["code"].astype(str).str.strip().str.lstrip("\ufeff")
    mapping = mapping.sort_values(by="id").set_index("code")
    code_to_id = {str(code): int(cid) for code, cid in mapping["id"].items()}
    code_to_name = {str(code): str(name) for code, name in mapping["classname"].items()}
    return mapping, code_to_id, code_to_name


def load_labeled_index(
    data_root: Path,
    regions: Iterable[str] = REGIONS,
    mapping: Optional[pd.DataFrame] = None,
    max_per_region: Optional[int] = None,
) -> pd.DataFrame:
    """读取官方索引 CSV，仅保留属于九类映射的地块。

    返回顺序固定为区域顺序，再按原 CSV 行序；新增的 ``row`` 列是缓存中的
    全局行号。
    """
    if mapping is None:
        mapping, _, _ = load_mapping(data_root)
    pieces = []
    for region in regions:
        index_path = data_root / str(YEAR) / LEVEL / f"{region}.csv"
        idx = pd.read_csv(index_path)
        idx.columns = [str(c).strip().lstrip("\ufeff") for c in idx.columns]
        required = ["id", "CODE_CULTU", "path", "sequencelength"]
        missing = [c for c in required if c not in idx.columns]
        if missing:
            raise ValueError(f"{index_path}: missing columns {missing}")
        idx["CODE_CULTU"] = idx["CODE_CULTU"].astype(str).str.strip()
        idx = idx[idx["CODE_CULTU"].isin(mapping.index)].copy()
        idx["region"] = region
        idx["split"] = REGION_SPLIT[region]
        idx["source_index"] = str(index_path)
        idx["source_path"] = idx["path"].astype(str)
        idx["sequencelength"] = pd.to_numeric(idx["sequencelength"], errors="raise").astype(int)
        idx["id"] = pd.to_numeric(idx["id"], errors="raise").astype(np.int64)
        if max_per_region is not None:
            idx = idx.head(int(max_per_region)).copy()
        pieces.append(idx)
    if not pieces:
        raise ValueError("no regions selected")
    out = pd.concat(pieces, ignore_index=True)
    out["row"] = np.arange(len(out), dtype=np.int64)
    duplicated = int(out["id"].duplicated().sum())
    if duplicated:
        raise ValueError(f"duplicated parcel ids in labeled index: {duplicated}")
    return out


def collect_h5_keys(h5: h5py.File) -> List[str]:
    keys: List[str] = []

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            keys.append(name)

    h5.visititems(visit)
    return keys


def make_key_maps(keys: Iterable[str]) -> Tuple[set, Dict[str, str]]:
    key_set = set(keys)
    normalized = {k.lstrip("/"): k for k in keys}
    return key_set, normalized


def resolve_h5_key(path: str, key_set: set, normalized: Dict[str, str]) -> Optional[str]:
    path = str(path)
    if path in key_set:
        return path
    return normalized.get(path.lstrip("/"))


def derive_seed(global_seed: int, parcel_id: int) -> int:
    """按地块 ID 派生稳定随机种子，并记录在缓存元数据中。"""
    return int((int(global_seed) * SEED_MULTIPLIER + int(parcel_id)) % SEED_MODULUS)


def sample_official45(raw: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """按官方规则采样，并使用按地块控制的随机数生成器。

    返回 ``(x_45x10 float32, indices_45 int64)``。
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != 14:
        raise ValueError(f"expected L2A raw shape (T, 14), got {raw.shape}")
    T = int(raw.shape[0])
    if T <= 0:
        raise ValueError("empty time series")
    replace = T < SEQUENCE_LENGTH
    rs = np.random.RandomState(seed)
    idxs = rs.choice(T, SEQUENCE_LENGTH, replace=replace)
    idxs.sort()
    x = raw[:, SPECTRAL_SLICE] * 1e-4
    return np.asarray(x[idxs], dtype=np.float32), idxs.astype(np.int64)



def load_cache(cache_dir: Path, mmap: bool = True) -> Dict[str, Any]:
    cache_dir = Path(cache_dir)
    load = lambda name: np.load(cache_dir / name, mmap_mode="r" if mmap else None, allow_pickle=False)
    return {
        "X": load("X.npy"),
        "sample_indices": load("sample_indices.npy"),
        "id": load("id.npy"),
        "label": load("label.npy"),
        "region": load("region.npy"),
        "split": load("split.npy"),
        "T": load("T.npy"),
        "index": pd.read_csv(cache_dir / "cache_index.csv"),
        "info": json.loads((cache_dir / "cache_info.json").read_text(encoding="utf-8")),
    }


def verify_cache(
    cache_dir: Path,
    data_root: Path,
    n_samples: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """检查缓存形状、索引范围和 ID，并从 H5 重算抽样行。"""
    cache = load_cache(cache_dir, mmap=True)
    X, sidx, ids = cache["X"], cache["sample_indices"], cache["id"]
    T, region, split, index, info = cache["T"], cache["region"], cache["split"], cache["index"], cache["info"]
    N = len(ids)
    checks: Dict[str, Any] = {}
    checks["n_rows"] = int(N)
    checks["X_shape"] = list(X.shape)
    checks["X_dtype"] = str(X.dtype)
    checks["sample_indices_shape"] = list(sidx.shape)
    checks["sample_indices_dtype"] = str(sidx.dtype)
    checks["shape_ok"] = bool(X.shape == (N, SEQUENCE_LENGTH, len(SPECTRAL_BANDS)))
    checks["indices_shape_ok"] = bool(sidx.shape == (N, SEQUENCE_LENGTH))
    checks["ids_unique"] = bool(len(np.unique(ids)) == N)
    checks["index_rows_match"] = bool(len(index) == N and np.array_equal(index["row"].to_numpy(), np.arange(N)))
    checks["split_values"] = sorted(set(str(x) for x in split.tolist()))
    checks["region_values"] = sorted(set(str(x) for x in region.tolist()))
    checks["T_min"] = int(T.min())
    checks["T_max"] = int(T.max())
    checks["sample_indices_in_range"] = bool(np.all(sidx < T[:, None]))
    checks["X_finite"] = bool(np.isfinite(np.asarray(X)).all())
    checks["all_checks"] = all(bool(checks[k]) for k in (
        "shape_ok", "indices_shape_ok", "ids_unique", "index_rows_match",
        "sample_indices_in_range", "X_finite",
    ))

    global_seed = int(info.get("randomness", {}).get("global_seed", seed))
    rows = list(range(min(3, N)))
    if N > 3:
        rng = np.random.RandomState(seed)
        extra = rng.choice(N, size=min(max(int(n_samples) - len(rows), 0), N - len(rows)), replace=False)
        rows.extend(int(x) for x in extra)
    rows = sorted(set(rows))
    recompute = []
    mismatches = []
    for region_name, sub in index.iloc[rows].groupby("region", sort=True):
        h5_path = Path(data_root) / str(YEAR) / LEVEL / f"{region_name}.h5"
        with h5py.File(h5_path, "r") as h5:
            key_set, normalized = make_key_maps(collect_h5_keys(h5))
            for _, row in sub.iterrows():
                cache_row = int(row["row"])
                key = resolve_h5_key(row["source_path"], key_set, normalized)
                if key is None:
                    mismatches.append({"row": cache_row, "reason": "h5_key_missing"})
                    continue
                raw = np.asarray(h5[key])
                expected_x, expected_idx = sample_official45(
                    raw, derive_seed(global_seed, int(row["id"]))
                )
                ok_x = bool(np.array_equal(np.asarray(X[cache_row]), expected_x))
                ok_i = bool(np.array_equal(np.asarray(sidx[cache_row]), expected_idx.astype(sidx.dtype)))
                if not (ok_x and ok_i):
                    mismatches.append({"row": cache_row, "id": int(row["id"]),
                                       "x_match": ok_x, "idx_match": ok_i})
                recompute.append({"row": cache_row, "id": int(row["id"]),
                                  "x_match": ok_x, "idx_match": ok_i})
    checks["recomputed_rows"] = len(recompute)
    checks["recompute_mismatches"] = mismatches
    checks["recompute_ok"] = bool(len(recompute) > 0 and not mismatches)
    checks["all_checks"] = bool(checks["all_checks"] and checks["recompute_ok"])
    return checks
