#!/usr/bin/env python3
"""在 custom24 缓存上训练 RF，使用训练集填补并保留 mask/count 特征。"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.custom24 import BIN_COUNT, SPECTRAL_BANDS, load_cache  # noqa: E402
from src.data.custom24_modeling import (  # noqa: E402
    build_rf_features,
    fit_train_stats,
    validate_masks,
)
from src.evaluation.metrics import (  # noqa: E402
    DEFAULT_CLASS_NAMES,
    compute_metrics,
    save_evaluation_bundle,
    save_json,
)
from src.utils import human_bytes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train RF on custom24 cache.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "custom24_rf.yaml"))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="optional seed for RNG and RF random_state; default keeps config")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cache_dir = Path(args.cache_dir or config["cache"]["dir"]).expanduser()
    output_dir = Path(args.output_dir or (config["output"]["smoke_dir"] if args.smoke else config["output"]["root"])).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = (PROJECT_ROOT / cache_dir).resolve()
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )
    logging.info("=" * 78)
    logging.info("RF custom24")
    logging.info("cache=%s output=%s smoke=%s", cache_dir, output_dir, args.smoke)

    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    cache = load_cache(cache_dir, mmap=True)
    X, mask, count = cache["X"], cache["mask"], cache["count"]
    y, field_ids, regions, split = cache["label"], cache["id"], cache["region"], cache["split"]
    info = cache["info"]
    if not info.get("verification", {}).get("all_checks", False):
        raise SystemExit("custom24 cache verification missing/failed")
    if X.shape != (len(y), BIN_COUNT, len(SPECTRAL_BANDS)):
        raise SystemExit(f"unexpected X shape {X.shape}")
    validate_masks(mask, "custom24 mask")
    logging.info("rows=%d split=%s", len(y),
                 {s: int((split == s).sum()) for s in ("train", "val", "test")})

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]
    if args.smoke or args.max_train is not None:
        train_idx = train_idx[: int(args.max_train if args.max_train is not None else 5000)]
    if args.smoke or args.max_val is not None:
        val_idx = val_idx[: int(args.max_val if args.max_val is not None else 2000)]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise SystemExit("empty train/val")

    stats = fit_train_stats(X, mask, train_idx)
    save_json(output_dir / "imputation_scaler.json", stats)
    logging.info("train-only stats fitted; valid_counts=%s", stats["valid_counts"])


    def features_for(idx):
        Xs = np.asarray(X[idx])
        ms = np.asarray(mask[idx])
        cs = np.asarray(count[idx])
        feats, names = build_rf_features(Xs, ms, cs, stats)
        return feats, names

    X_train, names = features_for(train_idx)
    y_train = np.asarray(y[train_idx]).astype(np.int64)
    X_val, _ = features_for(val_idx)
    y_val = np.asarray(y[val_idx]).astype(np.int64)
    logging.info("features train=%s val=%s", X_train.shape, X_val.shape)
    n_estimators = int(args.n_estimators or (50 if args.smoke else config["rf"]["n_estimators"]))
    jobs = int(args.jobs if args.jobs is not None else config["rf"]["n_jobs"])
    params = {
        "n_estimators": n_estimators,
        "max_features": config["rf"].get("max_features", "sqrt"),
        "min_samples_leaf": int(config["rf"].get("min_samples_leaf", 2)),
        "class_weight": config["rf"].get("class_weight", "balanced"),
        "random_state": int(args.seed if args.seed is not None
                             else config["rf"].get("random_state", 42)),
        "n_jobs": jobs,
        "bootstrap": True,
    }
    logging.info("params=%s", params)
    present = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=present, y=y_train)
    class_weight_dict = {int(i): 0.0 for i in range(9)}
    for cid, w in zip(present.tolist(), cw.tolist()):
        class_weight_dict[int(cid)] = float(w)
    logging.info("class weights=%s", class_weight_dict)

    model = RandomForestClassifier(**params)
    started = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - started
    logging.info("fit %.2f s", train_seconds)
    val_started = time.time()
    val_pred = model.predict(X_val).astype(np.int64)
    val_score = model.predict_proba(X_val).astype(np.float32)
    val_seconds = time.time() - val_started
    val_metrics = compute_metrics(y_val, val_pred, labels=range(9), class_names=DEFAULT_CLASS_NAMES)
    logging.info("val OA=%.4f macro=%.4f weighted=%.4f kappa=%.4f",
                 val_metrics["oa"], val_metrics["macro_f1"],
                 val_metrics["weighted_f1"], val_metrics["kappa"])
    save_evaluation_bundle(output_dir, y_val, val_pred, val_score,
                           np.asarray(field_ids[val_idx]), np.asarray(regions[val_idx]),
                           val_metrics, prefix="val", title="RF custom24 validation (frh03)")


    test_metrics = None
    test_seconds = None
    if args.evaluate_test:
        if len(test_idx) == 0:
            raise SystemExit("empty test split")
        X_test, _ = features_for(test_idx)
        y_test = np.asarray(y[test_idx]).astype(np.int64)
        test_started = time.time()
        test_pred = model.predict(X_test).astype(np.int64)
        test_score = model.predict_proba(X_test).astype(np.float32)
        test_seconds = time.time() - test_started
        test_metrics = compute_metrics(y_test, test_pred, labels=range(9), class_names=DEFAULT_CLASS_NAMES)
        logging.info("TEST OA=%.4f macro=%.4f weighted=%.4f kappa=%.4f",
                     test_metrics["oa"], test_metrics["macro_f1"],
                     test_metrics["weighted_f1"], test_metrics["kappa"])
        save_evaluation_bundle(output_dir, y_test, test_pred, test_score,
                               np.asarray(field_ids[test_idx]), np.asarray(regions[test_idx]),
                               test_metrics, prefix="test", title="RF custom24 TEST (frh04)")

    model_path = output_dir / "model.joblib"
    dump_started = time.time()
    joblib.dump(model, model_path, compress=3)
    dump_seconds = time.time() - dump_started
    model_size = model_path.stat().st_size
    pd.DataFrame({"feature": names, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False
    ).to_csv(output_dir / "feature_importance.csv", index=False)

    run_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "RF custom24",
        "official_benchmark_reproduction": False,
        "protocol_note": "Custom development split: train=frh01+frh02, val=frh03, test=frh04.",
        "test_used_for_selection": False,
        "smoke": bool(args.smoke),
        "seed": seed,
        "cache_dir": str(cache_dir),
        "cache_verification": info.get("verification", {}),
        "cache_counts": info.get("counts", {}),
        "split": {
            "train_rows": int(len(train_idx)),
            "val_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
            "train_regions": sorted(set(str(x) for x in np.asarray(regions[train_idx]).tolist())),
            "val_regions": sorted(set(str(x) for x in np.asarray(regions[val_idx]).tolist())),
            "test_regions": sorted(set(str(x) for x in np.asarray(regions[test_idx]).tolist())),
        },
        "features": {
            "spectral_flat": BIN_COUNT * len(SPECTRAL_BANDS),
            "mask": BIN_COUNT,
            "count": BIN_COUNT,
            "total": 288,
            "no_id_or_region": True,
            "imputation": "train median per band",
        },
        "imputation_scaler": stats,
        "rf_params": params,
        "class_weights_balanced_formula": class_weight_dict,
        "timings": {"train_seconds": train_seconds, "val_inference_seconds": val_seconds,
                    "test_inference_seconds": test_seconds, "model_dump_seconds": dump_seconds},
        "model_size_bytes": int(model_size),
        "model_size_human": human_bytes(model_size),
        "validation_metrics": {k: val_metrics[k] for k in ("n_samples", "oa", "macro_f1", "weighted_f1", "kappa")},
        "test_metrics": None if test_metrics is None else {
            k: test_metrics[k] for k in ("n_samples", "oa", "macro_f1", "weighted_f1", "kappa")},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "cpu_count": os.cpu_count(),
            "ram_total_gib": psutil.virtual_memory().total / 2**30,
            "gpu": "not used by RF",
        },
        "artifacts": {"model": str(model_path), "imputation_scaler": str(output_dir / "imputation_scaler.json")},
    }
    save_json(output_dir / "run_info.json", run_info)
    config["seed"] = seed
    config["rf"]["random_state"] = params["random_state"]
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    logging.info("saved %s (%s); done", model_path, human_bytes(model_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
