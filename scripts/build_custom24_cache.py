#!/usr/bin/env python3
"""构建 BreizhCrops 2017 L2A 的确定性 24 期半月缓存。

脚本逐地块读取 H5，将真实日期映射到固定日历窗口，计算逐窗口、逐波段中位数，并保存 mask/count 与质量字段中位数。缺失窗口使用NaN、mask=0、count=0。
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

from src.data.custom24 import (  # noqa: E402
    BIN_COUNT,
    DEFAULT_SCALE,
    QUALITY_NAMES,
    SPECTRAL_BANDS,
    aggregate_raw,
    bin_boundaries,
    verify_cache,
)
from src.data.official45 import (  # noqa: E402
    L2A_COLUMNS,
    REGION_SPLIT,
    REGIONS,
    YEAR,
    collect_h5_keys,
    load_labeled_index,
    load_mapping,
    make_key_maps,
    resolve_h5_key,
    sha256_file,
)
from src.utils import human_bytes, save_json  # noqa: E402


def load_manifest(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        return {str(r.get("path", "")): r for r in pd.read_csv(path).to_dict("records")}
    except Exception:
        return {}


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
    parser = argparse.ArgumentParser(description="Build deterministic BreizhCrops custom-24 cache.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "custom24.yaml"))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-per-region", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-samples", type=int, default=100)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_root = Path(args.data_root or config["data"]["data_root"]).expanduser()
    output = Path(args.output or config["cache"]["output_dir"]).expanduser()
    if not data_root.is_absolute():
        data_root = (PROJECT_ROOT / data_root).resolve()
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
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
    logging.info("build custom24 cache")
    logging.info("data_root=%s", data_root)
    logging.info("output=%s", output)
    logging.info("max_per_region=%s", args.max_per_region)
    logging.info("boundaries=%s", bin_boundaries(YEAR))

    mapping, code_to_id, code_to_name = load_mapping(data_root)
    index = load_labeled_index(data_root, REGIONS, mapping, args.max_per_region)
    index["label"] = index["CODE_CULTU"].map(code_to_id).astype(np.int16)
    index["classname"] = index["CODE_CULTU"].map(code_to_name)
    N = len(index)
    if N == 0:
        raise SystemExit("no labeled parcels selected")
    logging.info("rows=%d region counts=%s", N, index.groupby("region").size().to_dict())
    logging.info("split counts=%s", index.groupby("split").size().to_dict())

    X_path = output / "X.npy"
    Q_path = output / "Q.npy"
    try:
        X = np.lib.format.open_memmap(X_path, mode="w+", dtype=np.float32,
                                      shape=(N, BIN_COUNT, len(SPECTRAL_BANDS)))
        Q = np.lib.format.open_memmap(Q_path, mode="w+", dtype=np.float32,
                                      shape=(N, BIN_COUNT, len(QUALITY_NAMES)))
        mask = np.empty((N, BIN_COUNT), dtype=np.uint8)
        count = np.empty((N, BIN_COUNT), dtype=np.uint8)
        ids = np.empty(N, dtype=np.int64)
        labels = np.empty(N, dtype=np.int16)
        regions_arr = np.empty(N, dtype="<U8")
        splits_arr = np.empty(N, dtype="<U8")
        T_arr = np.empty(N, dtype=np.uint16)
        valid_obs = np.empty(N, dtype=np.uint16)
        bins_per_parcel = np.empty(N, dtype=np.uint8)
        region_stats: Dict[str, Dict[str, Any]] = {
            r: {"raw_observations": 0, "valid_observations": 0, "nonfinite_spectral_rows": 0,
                "all_zero_rows": 0, "negative_rows": 0, "outside_year_rows": 0,
                "nonfinite_quality_values": 0, "gt_10000_values": 0, "gt_15000_values": 0,
                "spectral_min": None, "spectral_max": None}
            for r in REGIONS
        }
        bin_obs = {r: np.zeros(BIN_COUNT, dtype=np.int64) for r in REGIONS}
        bin_parcels = {r: np.zeros(BIN_COUNT, dtype=np.int64) for r in REGIONS}
        started = time.time()

        for region in REGIONS:
            sub = index[index["region"] == region]
            if sub.empty:
                continue
            h5_path = data_root / str(YEAR) / "L2A" / f"{region}.h5"
            logging.info("[%s] reading %d parcels from %s", region, len(sub), h5_path)
            with h5py.File(h5_path, "r") as h5:
                key_set, normalized = make_key_maps(collect_h5_keys(h5))
                for i, row in enumerate(sub.itertuples(index=False), start=1):
                    key = resolve_h5_key(row.source_path, key_set, normalized)
                    if key is None:
                        raise RuntimeError(f"H5 key not found for {region} id={row.id}: {row.source_path}")
                    raw = np.asarray(h5[key])
                    if raw.ndim != 2 or raw.shape[1] != len(L2A_COLUMNS):
                        raise RuntimeError(f"bad shape for {region} id={row.id}: {raw.shape}")
                    if raw.shape[0] != int(row.sequencelength):
                        raise RuntimeError(f"T mismatch for {region} id={row.id}")
                    x, m, c, q, stats = aggregate_raw(raw)
                    pos = int(row.row)
                    X[pos] = x
                    Q[pos] = q
                    mask[pos] = m
                    count[pos] = c
                    ids[pos] = int(row.id)
                    labels[pos] = int(row.label)
                    regions_arr[pos] = region
                    splits_arr[pos] = str(row.split)
                    T_arr[pos] = raw.shape[0]
                    valid_obs[pos] = stats["valid_observations"]
                    bins_per_parcel[pos] = int(m.sum())
                    for k in ("raw_observations", "valid_observations", "nonfinite_spectral_rows",
                              "all_zero_rows", "negative_rows", "outside_year_rows",
                              "nonfinite_quality_values", "gt_10000_values", "gt_15000_values"):
                        region_stats[region][k] += int(stats[k])
                    for k in ("spectral_min", "spectral_max"):
                        v = stats[k]
                        if v is not None:
                            old = region_stats[region][k]
                            region_stats[region][k] = v if old is None else (min(old, v) if k == "spectral_min" else max(old, v))
                    bin_obs[region] += c.astype(np.int64)
                    bin_parcels[region] += (c > 0).astype(np.int64)
                    if i % 20000 == 0:
                        elapsed = max(time.time() - started, 1e-6)
                        logging.info("[%s] %d/%d parcels, %.0f parcels/s", region, i, len(sub), i / elapsed)
        X.flush()
        Q.flush()
        del X, Q
    except Exception:
        logging.exception("custom24 build failed; leaving output for inspection: %s", output)
        raise

    np.save(output / "mask.npy", mask)
    np.save(output / "count.npy", count)
    np.save(output / "id.npy", ids)
    np.save(output / "label.npy", labels)
    np.save(output / "region.npy", regions_arr)
    np.save(output / "split.npy", splits_arr)
    np.save(output / "T.npy", T_arr)
    np.save(output / "valid_observations.npy", valid_obs)



    cache_index = index[["row", "id", "label", "classname", "CODE_CULTU",
                         "region", "split", "sequencelength", "source_path"]].copy()
    cache_index = cache_index.rename(columns={"sequencelength": "T"})
    cache_index["valid_observations"] = valid_obs
    cache_index.to_csv(output / "cache_index.csv", index=False)

    boundaries = pd.DataFrame(bin_boundaries(YEAR))
    boundaries.to_csv(output / "bin_boundaries.csv", index=False)

    temporal_rows = []
    for region in REGIONS:
        sub = index[index["region"] == region]
        n_region = len(sub)
        total = int(bin_obs[region].sum())
        for b in range(BIN_COUNT):
            parcels = int(bin_parcels[region][b])
            temporal_rows.append({
                "region": region,
                "bin_index": b,
                "period": boundaries.loc[b, "period"],
                "start": boundaries.loc[b, "start"],
                "end_exclusive": boundaries.loc[b, "end_exclusive"],
                "total_valid_observations": int(bin_obs[region][b]),
                "parcels_with_obs": parcels,
                "region_parcels": n_region,
                "coverage_pct": 100.0 * parcels / n_region if n_region else float("nan"),
                "mean_obs_per_parcel": bin_obs[region][b] / n_region if n_region else float("nan"),
                "obs_share_pct": 100.0 * bin_obs[region][b] / total if total else float("nan"),
            })
    pd.DataFrame(temporal_rows).to_csv(output / "temporal_coverage.csv", index=False)

    anomaly_rows = []
    for region in REGIONS:
        st = region_stats[region]
        raw = int(st["raw_observations"])
        valid = int(st["valid_observations"])
        anomaly_rows.append({
            "region": region,
            "raw_observations": raw,
            "valid_observations": valid,
            "valid_pct": 100.0 * valid / raw if raw else float("nan"),
            "nonfinite_spectral_rows": int(st["nonfinite_spectral_rows"]),
            "all_zero_rows": int(st["all_zero_rows"]),
            "negative_rows": int(st["negative_rows"]),
            "outside_year_rows": int(st["outside_year_rows"]),
            "nonfinite_quality_values": int(st["nonfinite_quality_values"]),
            "gt_10000_values": int(st["gt_10000_values"]),
            "gt_15000_values": int(st["gt_15000_values"]),
            "spectral_min": st["spectral_min"],
            "spectral_max": st["spectral_max"],
        })
    pd.DataFrame(anomaly_rows).to_csv(output / "anomaly_summary.csv", index=False)

    X = np.load(X_path, mmap_mode="r")
    band_rows = []
    region_rows = []
    for region in REGIONS:
        rows = np.where(regions_arr == region)[0]
        n_region = len(rows)
        m = np.asarray(mask[rows])
        missing = int((m == 0).sum())
        tvals = T_arr[rows]
        bvals = bins_per_parcel[rows]
        region_rows.append({
            "region": region,
            "rows": n_region,
            "raw_observations": region_stats[region]["raw_observations"],
            "valid_observations": region_stats[region]["valid_observations"],
            "valid_pct": (100.0 * region_stats[region]["valid_observations"]
                          / region_stats[region]["raw_observations"]
                          if region_stats[region]["raw_observations"] else float("nan")),
            "T_min": int(tvals.min()) if n_region else None,
            "T_median": float(np.median(tvals)) if n_region else None,
            "T_mean": float(tvals.mean()) if n_region else None,
            "T_max": int(tvals.max()) if n_region else None,
            "mean_bins_per_parcel": float(bvals.mean()) if n_region else None,
            "median_bins_per_parcel": float(np.median(bvals)) if n_region else None,
            "parcels_all_24_bins": int((bvals == BIN_COUNT).sum()),
            "parcels_lt_18_bins": int((bvals < 18).sum()),
            "missing_bin_cells": missing,
            "total_bin_cells": int(n_region * BIN_COUNT),
            "missing_pct": 100.0 * missing / (n_region * BIN_COUNT) if n_region else float("nan"),
        })
        for bi, band in enumerate(SPECTRAL_BANDS):
            vals = np.asarray(X[rows, :, bi])[m == 1]
            band_rows.append({
                "region": region,
                "band": band,
                "total_bin_cells": int(n_region * BIN_COUNT),
                "valid_cells": int((m == 1).sum()),
                "missing_cells": int((m == 0).sum()),
                "missing_pct": 100.0 * (m == 0).sum() / (n_region * BIN_COUNT) if n_region else float("nan"),
                "min": float(np.min(vals)) if vals.size else None,
                "median": float(np.median(vals)) if vals.size else None,
                "max": float(np.max(vals)) if vals.size else None,
            })
    pd.DataFrame(region_rows).to_csv(output / "region_summary.csv", index=False)
    pd.DataFrame(band_rows).to_csv(output / "band_missing_summary.csv", index=False)


    manifest = load_manifest(PROJECT_ROOT / "outputs" / "audit" / "download_manifest.csv")
    arrays = {}
    for name in ["X.npy", "Q.npy", "mask.npy", "count.npy", "id.npy", "label.npy",
                 "region.npy", "split.npy", "T.npy", "valid_observations.npy"]:
        p = output / name
        arrays[name] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    info = {
        "cache_format_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "year": YEAR,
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
        "preprocessing": {
            "bin_count": BIN_COUNT,
            "bin_rule": "left-closed/right-open: [day 1, day 16), [day 16, next month day 1); December ends at next Jan 1",
            "boundaries": bin_boundaries(YEAR),
            "aggregation": "median per bin per spectral band",
            "scale": DEFAULT_SCALE,
            "scale_note": "X = median(raw reflectance) * 1e-4; no per-dataset standardization",
            "missing_value": "NaN",
            "validity_rule": "finite doa within year; all 10 bands finite, non-negative and not all zero; CLD/EDG/SAT not used as filters",
            "quality_fields": QUALITY_NAMES,
            "quality_output": "Q.npy stores per-bin CLD/EDG/SAT medians; not used for filtering",
            "no_clipping": True,
        },
        "randomness": {
            "global_seed": int(config.get("seed", 42)),
            "note": "aggregation is deterministic; seed is used only for verification sampling",
        },
        "counts": {
            "rows": int(N),
            "by_region": {str(k): int(v) for k, v in index.groupby("region").size().items()},
            "by_split": {str(k): int(v) for k, v in index.groupby("split").size().items()},
            "by_label": {str(int(k)): int(v) for k, v in index.groupby("label").size().items()},
            "valid_observations_total": int(valid_obs.sum()),
            "missing_bin_cells": int((mask == 0).sum()),
            "total_bin_cells": int(N * BIN_COUNT),
        },
        "arrays": arrays,
        "source_files": {
            region: {
                "h5": source_info(data_root / str(YEAR) / "L2A" / f"{region}.h5", manifest),
                "index": source_info(data_root / str(YEAR) / "L2A" / f"{region}.csv", manifest),
            } for region in REGIONS
        },
        "build_script": str(Path(__file__).resolve()),
        "build_script_sha256": sha256_file(Path(__file__).resolve()),
    }
    save_json(output / "cache_info.json", info)

    if not args.no_verify:
        logging.info("verifying cache with %d random rows", args.verify_samples)
        verification = verify_cache(output, data_root, n_samples=args.verify_samples,
                                    seed=int(config.get("seed", 42)))
        save_json(output / "verification.json", verification)
        info["verification"] = verification
        save_json(output / "cache_info.json", info)
        logging.info("verification all_checks=%s recomputed=%s mismatches=%d",
                     verification["all_checks"], verification["recomputed_rows"],
                     len(verification["recompute_mismatches"]))
        if not verification["all_checks"]:
            raise SystemExit(f"custom24 verification failed: {verification['recompute_mismatches']}")

    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    logging.info("custom24 complete: X=%s (%s), Q=%s (%s), rows=%d",
                 X_path, human_bytes(X_path.stat().st_size),
                 Q_path, human_bytes(Q_path.stat().st_size), N)
    logging.info("cache_info=%s", output / "cache_info.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
