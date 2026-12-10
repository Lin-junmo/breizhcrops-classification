#!/usr/bin/env python3
"""构建 BreizhCrops 2017 L2A 的确定性 official45 缓存。

脚本逐地块读取官方 H5，按官方光谱选择、``1e-4`` 缩放和45 步采样规则生成一次缓存。每个地块的随机选择固定，因此 RF 与 Transformer看到完全相同的 45×10 输入。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.official45 import (  # noqa: E402
    GLOBAL_SEED,
    L2A_COLUMNS,
    REGIONS,
    REGION_SPLIT,
    SEQUENCE_LENGTH,
    SPECTRAL_BANDS,
    collect_h5_keys,
    derive_seed,
    load_labeled_index,
    load_mapping,
    make_key_maps,
    resolve_h5_key,
    sample_official45,
    sha256_file,
    verify_cache,
)
from src.utils import human_bytes, save_json  # noqa: E402


def load_manifest(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {}
    return {str(r.get("path", "")): r for r in df.to_dict("records")}


def source_info(path: Path, manifest: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    row = manifest.get(str(path), {})
    return {
        "path": str(path),
        "exists": True,
        "size": path.stat().st_size,
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
        "sha256": row.get("sha256", ""),
        "source_url": row.get("url", ""),
    }



def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic BreizhCrops official-45 cache.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "official45.yaml"))
    parser.add_argument("--data-root", default=None, help="override data root")
    parser.add_argument("--output", default=None, help="override cache output directory")
    parser.add_argument("--max-per-region", type=int, default=None,
                        help="smoke mode: first N labeled parcels per region")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing cache directory")
    parser.add_argument("--verify-samples", type=int, default=100)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root or config["data"]["data_root"]).expanduser()
    output = Path(args.output or config["cache"]["output_dir"]).expanduser()
    if not data_root.is_absolute():
        data_root = (PROJECT_ROOT / data_root).resolve()
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    sequence_length = int(config["cache"].get("sequence_length", SEQUENCE_LENGTH))
    if sequence_length != SEQUENCE_LENGTH:
        raise ValueError(f"this cache is fixed to {SEQUENCE_LENGTH} steps, got {sequence_length}")
    global_seed = int(config.get("seed", GLOBAL_SEED))

    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise SystemExit(f"output directory is not empty: {output}; use --overwrite or a new path")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output / "build.log", mode="w", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )
    logging.info("=" * 78)
    logging.info("build official45 cache")
    logging.info("data_root=%s", data_root)
    logging.info("output=%s", output)
    logging.info("max_per_region=%s seed=%s", args.max_per_region, global_seed)

    np.random.seed(global_seed)
    import random
    random.seed(global_seed)

    mapping, code_to_id, code_to_name = load_mapping(data_root)
    index = load_labeled_index(data_root, REGIONS, mapping, args.max_per_region)
    index["label"] = index["CODE_CULTU"].map(code_to_id).astype(np.int16)
    index["classname"] = index["CODE_CULTU"].map(code_to_name)
    N = len(index)
    if N == 0:
        raise SystemExit("no labeled parcels selected")
    T_max = int(index["sequencelength"].max())
    if T_max > 255:
        raise ValueError(f"T max {T_max} exceeds uint8 sample-index cache; use uint16 variant")
    logging.info("rows=%d T_max=%d classes=%d", N, T_max, mapping["id"].nunique())
    logging.info("region counts=%s", index.groupby("region").size().to_dict())
    logging.info("split counts=%s", index.groupby("split").size().to_dict())

    X_path = output / "X.npy"
    try:
        X = np.lib.format.open_memmap(X_path, mode="w+", dtype=np.float32,
                                      shape=(N, SEQUENCE_LENGTH, len(SPECTRAL_BANDS)))
        sample_indices = np.empty((N, SEQUENCE_LENGTH), dtype=np.uint8)
        ids = np.empty(N, dtype=np.int64)
        labels = np.empty(N, dtype=np.int16)
        regions_arr = np.empty(N, dtype="<U8")
        splits_arr = np.empty(N, dtype="<U8")
        T_arr = np.empty(N, dtype=np.uint16)

        started = time.time()
        for region in REGIONS:
            sub = index[index["region"] == region]
            if sub.empty:
                continue
            h5_path = data_root / str(config["data"].get("year", 2017)) / "L2A" / f"{region}.h5"
            logging.info("[%s] reading %d parcels from %s", region, len(sub), h5_path)
            with h5py.File(h5_path, "r") as h5:
                key_set, normalized = make_key_maps(collect_h5_keys(h5))
                for i, row in enumerate(sub.itertuples(index=False), start=1):
                    key = resolve_h5_key(row.source_path, key_set, normalized)
                    if key is None:
                        raise RuntimeError(f"H5 key not found for {region} id={row.id}: {row.source_path}")
                    raw = np.asarray(h5[key])
                    expected_T = int(row.sequencelength)
                    if raw.ndim != 2 or raw.shape[1] != len(L2A_COLUMNS):
                        raise RuntimeError(f"bad shape for {region} id={row.id}: {raw.shape}")
                    if raw.shape[0] != expected_T:
                        raise RuntimeError(f"T mismatch for {region} id={row.id}: index={expected_T}, h5={raw.shape[0]}")
                    x, idx = sample_official45(raw, derive_seed(global_seed, int(row.id)))
                    pos = int(row.row)
                    X[pos] = x
                    sample_indices[pos] = idx.astype(np.uint8)
                    ids[pos] = int(row.id)
                    labels[pos] = int(row.label)
                    regions_arr[pos] = region
                    splits_arr[pos] = str(row.split)
                    T_arr[pos] = raw.shape[0]
                    if i % 20000 == 0:
                        elapsed = max(time.time() - started, 1e-6)
                        logging.info("[%s] %d/%d parcels, %.0f parcels/s", region, i, len(sub), i / elapsed)
        X.flush()
        del X
    except Exception:
        logging.exception("cache build failed; leaving output for inspection: %s", output)
        raise

    np.save(output / "sample_indices.npy", sample_indices)
    np.save(output / "id.npy", ids)
    np.save(output / "label.npy", labels)
    np.save(output / "region.npy", regions_arr)
    np.save(output / "split.npy", splits_arr)
    np.save(output / "T.npy", T_arr)

    cache_index = index[["row", "id", "label", "classname", "CODE_CULTU",
                         "region", "split", "sequencelength", "source_path"]].copy()
    cache_index = cache_index.rename(columns={"sequencelength": "T"})
    cache_index.to_csv(output / "cache_index.csv", index=False)


    manifest = load_manifest(PROJECT_ROOT / "outputs" / "audit" / "download_manifest.csv")
    arrays = {}
    for name in ["X.npy", "sample_indices.npy", "id.npy", "label.npy", "region.npy", "split.npy", "T.npy"]:
        p = output / name
        arrays[name] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    info = {
        "cache_format_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "year": int(config["data"].get("year", 2017)),
        "level": "L2A",
        "regions": REGIONS,
        "region_split": REGION_SPLIT,
        "smoke_max_per_region": args.max_per_region,
        "classmapping": {
            "path": str(data_root / "classmapping.csv"),
            "sha256": sha256_file(data_root / "classmapping.csv"),
            "n_classes": int(mapping["id"].nunique()),
            "n_codes": int(len(mapping)),
        },
        "official_transform": {
            "source": "BreizhCrops/breizhcrops/datasets/breizhcrops.py:339-366",
            "sequence_length": SEQUENCE_LENGTH,
            "spectral_bands": SPECTRAL_BANDS,
            "raw_columns": L2A_COLUMNS,
            "scale": 1e-4,
            "replace_rule": "replace=False if T>=45 else replace=True",
            "sort_after_sampling": True,
            "dtype": "float32",
        },
        "randomness": {
            "global_seed": global_seed,
            "rng": "numpy.random.RandomState",
            "seed_derivation": "seed = (global_seed * 1000003 + parcel_id) % (2**32 - 1)",
            "note": "official sampling rule retained; global numpy RNG replaced by per-parcel RandomState for reproducibility",
        },
        "counts": {
            "rows": int(N),
            "by_region": {str(k): int(v) for k, v in index.groupby("region").size().items()},
            "by_split": {str(k): int(v) for k, v in index.groupby("split").size().items()},
            "by_label": {str(int(k)): int(v) for k, v in index.groupby("label").size().items()},
            "T_min": int(T_arr.min()),
            "T_max": int(T_arr.max()),
            "T_mean": float(T_arr.mean()),
        },
        "arrays": arrays,
        "source_files": {
            region: {
                "h5": source_info(data_root / "2017" / "L2A" / f"{region}.h5", manifest),
                "index": source_info(data_root / "2017" / "L2A" / f"{region}.csv", manifest),
            } for region in REGIONS
        },
        "build_script": str(Path(__file__).resolve()),
        "build_script_sha256": sha256_file(Path(__file__).resolve()),
    }
    save_json(output / "cache_info.json", info)

    if not args.no_verify:
        logging.info("verifying cache with %d random rows", args.verify_samples)
        verification = verify_cache(output, data_root, n_samples=args.verify_samples, seed=global_seed)
        save_json(output / "verification.json", verification)
        info["verification"] = verification
        save_json(output / "cache_info.json", info)
        logging.info("verification all_checks=%s recomputed=%s mismatches=%d",
                     verification["all_checks"], verification["recomputed_rows"],
                     len(verification["recompute_mismatches"]))
        if not verification["all_checks"]:
            raise SystemExit(f"cache verification failed: {verification['recompute_mismatches']}")

    logging.info("cache complete: X=%s (%s), rows=%d, T=%d..%d",
                 X_path, human_bytes(X_path.stat().st_size), N, int(T_arr.min()), int(T_arr.max()))
    logging.info("cache_info=%s", output / "cache_info.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

