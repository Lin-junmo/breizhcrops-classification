#!/usr/bin/env python3
"""对选定的 Transformer-45 checkpoint 做最终 FRH04 评价。

仅在 FRH03 上选定类别权重方案后运行。脚本确认 checkpoint 记录表明测试集
未参与选择，然后评价一次 FRH04 并保存预测和指标。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.official45 import load_cache  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    DEFAULT_CLASS_NAMES,
    compute_metrics,
    save_evaluation_bundle,
    save_json,
)
from src.models.temporal_transformer import TemporalTransformer  # noqa: E402


class EvalDataset(Dataset):
    def __init__(self, X, indices):
        self.X = X
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        return torch.from_numpy(np.array(self.X[j], dtype=np.float32, copy=True))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, probs = [], []
    for x in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p = torch.softmax(logits.float(), dim=-1)
        preds.append(p.argmax(-1).cpu().numpy())
        probs.append(p.cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)



def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate selected Transformer-45 on FRH04.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "outputs" / "cache" / "official45"))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "final_eval.log", mode="w", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )
    run_info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    if run_info.get("test_evaluated_in_this_script", False):
        raise SystemExit("this run already evaluated test; refusing to evaluate twice")
    if run_info.get("test_used_for_selection", False):
        raise SystemExit("checkpoint indicates test used for selection; refusing final eval")
    logging.info("selected run=%s", run_dir)
    logging.info("best epoch=%s best val=%s", run_info.get("best_epoch"), run_info.get("best_val_metrics"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA required")
    cache = load_cache(cache_dir, mmap=True)
    X, y, field_ids, regions, split = cache["X"], cache["label"], cache["id"], cache["region"], cache["split"]
    test_idx = np.where(split == "test")[0]
    if len(test_idx) == 0:
        raise SystemExit("empty test split")

    model_config = run_info["model_config"]
    keys = ["input_dim", "num_classes", "d_model", "n_heads", "n_layers", "d_ff",
            "dropout", "max_len", "norm_first", "activation"]
    model = TemporalTransformer(**{k: model_config[k] for k in keys if k in model_config}).to(device)
    checkpoint_path = Path(run_info["artifacts"]["best_model"])
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    model_size = checkpoint_path.stat().st_size
    n_params = sum(p.numel() for p in model.parameters())
    logging.info("model params=%d size=%s", n_params, model_size)

    loader = DataLoader(EvalDataset(X, test_idx), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    pred, probs = predict(model, loader, device)
    torch.cuda.synchronize()
    inference_seconds = time.time() - started
    y_true = np.asarray(y[test_idx]).astype(np.int64)
    ids = np.asarray(field_ids[test_idx])
    regions_arr = np.asarray(regions[test_idx])
    metrics = compute_metrics(y_true, pred, labels=range(9), class_names=DEFAULT_CLASS_NAMES)
    save_evaluation_bundle(output_dir, y_true, pred, probs, ids, regions_arr, metrics,
                           prefix="test", title="Transformer-45 final TEST (frh04)")
    info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "test_n": int(len(y_true)),
        "test_metrics": {k: metrics[k] for k in ("n_samples", "oa", "macro_f1", "weighted_f1", "kappa")},
        "inference_seconds": inference_seconds,
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
        "model_params": int(n_params),
        "model_size_bytes": int(model_size),
        "best_epoch": run_info.get("best_epoch"),
        "best_val_metrics": run_info.get("best_val_metrics"),
        "ce_mode": run_info.get("training_config", {}).get("ce_mode"),
        "test_used_for_selection": False,
        "test_evaluated_once": True,
        "official_benchmark_reproduction": False,
        "protocol_note": "FRH04 evaluated once after selecting CE mode on FRH03; custom development split.",
    }
    save_json(output_dir / "final_eval_info.json", info)
    logging.info("TEST OA=%.6f macro_f1=%.6f weighted_f1=%.6f kappa=%.6f",
                 metrics["oa"], metrics["macro_f1"], metrics["weighted_f1"], metrics["kappa"])
    logging.info("final eval done: %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
