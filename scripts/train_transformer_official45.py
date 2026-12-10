#!/usr/bin/env python3
"""训练 Transformer-45 基线，FRH03 用于验证，测试区域不参与选择。

选定类别权重方案和最佳 checkpoint 后，使用
``scripts/evaluate_transformer_official45.py`` 评价一次 FRH04。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.official45 import SEQUENCE_LENGTH, SPECTRAL_BANDS, load_cache  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    DEFAULT_CLASS_NAMES,
    compute_metrics,
    save_evaluation_bundle,
    save_json,
)
from src.models.temporal_transformer import TemporalTransformer  # noqa: E402
from src.training.utils import make_class_weights, set_seed  # noqa: E402
from src.utils import human_bytes  # noqa: E402


class CacheSubset(Dataset):
    def __init__(self, X: np.ndarray, indices: np.ndarray, y: np.ndarray) -> None:
        self.X = X
        self.indices = np.asarray(indices, dtype=np.int64)
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        x = np.array(self.X[j], dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.tensor(int(self.y[j]), dtype=torch.long)


def build_loaders(cache: Dict[str, Any], args: argparse.Namespace, batch_size: int,
                  num_workers: int) -> Tuple[DataLoader, DataLoader, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y, split = cache["X"], cache["label"], cache["split"]
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    if args.max_train is not None:
        train_idx = train_idx[: args.max_train]
    if args.max_val is not None:
        val_idx = val_idx[: args.max_val]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("empty train/val split")
    train_ds = CacheSubset(X, train_idx, y)
    val_ds = CacheSubset(X, val_idx, y)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, drop_last=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return train_loader, val_loader, train_idx, val_idx, y, split


def run_train_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device,
                    grad_clip: float, amp: bool) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        scaler.scale(loss).backward()
        if grad_clip and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * len(y)
        n += len(y)
    return total_loss / max(n, 1)


@torch.no_grad()
def run_eval_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                   device: torch.device, amp: bool) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    n = 0
    preds: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite validation loss")
        p = torch.softmax(logits.float(), dim=-1)
        preds.append(p.argmax(dim=-1).cpu().numpy())
        probs.append(p.cpu().numpy())
        targets.append(y.cpu().numpy())
        total_loss += float(loss) * len(y)
        n += len(y)
    return total_loss / max(n, 1), np.concatenate(targets), np.concatenate(preds), np.concatenate(probs)



def main() -> int:
    parser = argparse.ArgumentParser(description="Train Transformer-45 baseline (validation FRH03 only).")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "official45_transformer.yaml"))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--ce-mode", choices=["plain", "weighted", "sqrt"], default=None)
    parser.add_argument("--selection-metric", choices=["macro_f1", "weighted_f1", "loss"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    cache_dir = Path(args.cache_dir or config["cache"]["output_dir"]).expanduser()
    output_dir = Path(args.output_dir or config["output"]["run_dir"]).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = (PROJECT_ROOT / cache_dir).resolve()
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {output_dir}; use a new path")
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )
    logging.info("=" * 78)
    logging.info("Transformer-45 baseline")
    logging.info("cache=%s", cache_dir)
    logging.info("output=%s", output_dir)
    logging.info("config=%s", args.config)
    set_seed(seed)

    cache = load_cache(cache_dir, mmap=True)
    X, y, field_ids, regions = (
        cache["X"], cache["label"], cache["id"], cache["region"]
    )
    info = cache["info"]
    if not info.get("verification", {}).get("all_checks", False):
        raise SystemExit("cache verification missing/failed")
    if X.shape != (len(y), SEQUENCE_LENGTH, len(SPECTRAL_BANDS)):
        raise SystemExit(f"unexpected cache shape {X.shape}")

    ce_mode = args.ce_mode or config["training"].get("ce_mode", "weighted")
    batch_size = int(args.batch_size or config["training"].get("batch_size", 1024))
    num_workers = int(args.num_workers if args.num_workers is not None else config["training"].get("num_workers", 4))
    epochs = int(args.epochs if args.epochs is not None else (2 if args.smoke else config["training"].get("epochs", 80)))
    lr = float(args.lr if args.lr is not None else config["training"].get("lr", 1e-3))
    weight_decay = float(args.weight_decay if args.weight_decay is not None else config["training"].get("weight_decay", 1e-4))
    grad_clip = float(config["training"].get("grad_clip", 1.0))
    patience = int(args.patience if args.patience is not None else config["training"].get("patience", 10))
    selection_metric = args.selection_metric or config["training"].get("selection_metric", "macro_f1")
    amp = bool(args.amp or config["training"].get("amp", False))

    if args.smoke:
        args.max_train = args.max_train or 5000
        args.max_val = args.max_val or 2000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA is required for this training script")
    logging.info("device=%s %s", device, torch.cuda.get_device_name(0))
    logging.info("ce_mode=%s batch_size=%d epochs=%d lr=%g wd=%g patience=%d workers=%d amp=%s",
                 ce_mode, batch_size, epochs, lr, weight_decay, patience, num_workers, amp)
    torch.cuda.reset_peak_memory_stats()

    train_loader, val_loader, train_idx, val_idx, y_all, split_all = build_loaders(
        cache, args, batch_size, num_workers
    )
    logging.info("split sizes: train=%d val=%d", len(train_idx), len(val_idx))
    class_weights, class_weight_info = make_class_weights(ce_mode, np.asarray(y_all[train_idx]))
    logging.info("class weights=%s", class_weight_info)
    weights_tensor = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    model_config = {k: config["model"][k] for k in [
        "input_dim", "num_classes", "d_model", "n_heads", "n_layers", "d_ff",
        "dropout", "max_len", "norm_first", "activation"
    ] if k in config["model"]}
    model_config.update({"sequence_length": SEQUENCE_LENGTH, "bands": SPECTRAL_BANDS,
                         "positional_encoding": "sinusoidal order index, not real date gaps"})
    model = TemporalTransformer(**{k: model_config[k] for k in [
        "input_dim", "num_classes", "d_model", "n_heads", "n_layers", "d_ff",
        "dropout", "max_len", "norm_first", "activation"
    ]}).to(device)
    logging.info("model params=%d", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: List[Dict[str, Any]] = []
    per_class_history: List[Dict[str, Any]] = []
    best_value = float("-inf") if selection_metric != "loss" else float("inf")
    best_epoch = -1
    best_metrics: Optional[Dict[str, Any]] = None
    best_y_true = best_y_pred = best_probs = None
    best_val_loss = float("nan")
    no_improve = 0
    early_stopped = False
    best_path = output_dir / "best_model.pth"
    train_started = time.time()
    val_seconds_total = 0.0

    for epoch in range(epochs):
        epoch_started = time.time()
        train_loss = run_train_epoch(model, train_loader, criterion, optimizer, device, grad_clip, amp)
        val_started = time.time()
        val_loss, val_true, val_pred, val_probs = run_eval_epoch(model, val_loader, criterion, device, amp)
        val_seconds = time.time() - val_started
        val_seconds_total += val_seconds
        metrics = compute_metrics(val_true, val_pred, labels=range(9), class_names=DEFAULT_CLASS_NAMES)
        score = val_loss if selection_metric == "loss" else metrics[selection_metric]
        improved = (score < best_value) if selection_metric == "loss" else (score > best_value)
        epoch_seconds = time.time() - epoch_started
        logging.info(
            "epoch %d/%d train_loss=%.5f val_loss=%.5f OA=%.4f macro_f1=%.4f weighted_f1=%.4f kappa=%.4f score=%s %.5f time=%.1fs",
            epoch, epochs - 1, train_loss, val_loss, metrics["oa"], metrics["macro_f1"],
            metrics["weighted_f1"], metrics["kappa"], selection_metric, score, epoch_seconds,
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "oa": metrics["oa"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "kappa": metrics["kappa"],
            "selection_score": score,
            "improved": bool(improved),
            "epoch_seconds": epoch_seconds,
            "val_seconds": val_seconds,
        })
        for row in metrics["per_class"]:
            per_class_history.append({"epoch": epoch, **row})
        if improved:
            best_value = score
            best_epoch = epoch
            best_metrics = metrics
            best_val_loss = val_loss
            best_y_true = val_true.copy()
            best_y_pred = val_pred.copy()
            best_probs = val_probs.copy()
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": model_config,
                "epoch": epoch,
                "val_metrics": metrics,
                "val_loss": val_loss,
                "class_weight_info": class_weight_info,
                "seed": seed,
                "ce_mode": ce_mode,
                "selection_metric": selection_metric,
                "sequence_length": SEQUENCE_LENGTH,
                "bands": SPECTRAL_BANDS,
            }
            torch.save(checkpoint, best_path)
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                logging.info("early stopping at epoch %d (no improvement for %d epochs)", epoch, no_improve)
                early_stopped = True
                break


    train_seconds = time.time() - train_started
    torch.save({"model_state": model.state_dict(), "model_config": model_config,
                "epoch": len(history) - 1}, output_dir / "last_model.pth")
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(per_class_history).to_csv(output_dir / "val_per_class_history.csv", index=False)
    save_json(output_dir / "class_weight_info.json", class_weight_info)
    if best_metrics is None or best_y_true is None:
        raise RuntimeError("no validation epoch completed")
    save_json(output_dir / "best_val_metrics.json", best_metrics)
    save_evaluation_bundle(
        output_dir, best_y_true, best_y_pred, best_probs,
        np.asarray(field_ids[val_idx]), np.asarray(regions[val_idx]),
        best_metrics, prefix="val_best", title="Transformer-45 best validation (frh03)",
    )
    peak_gpu_mib = torch.cuda.max_memory_allocated() / 2**20
    model_size = best_path.stat().st_size
    n_params = sum(p.numel() for p in model.parameters())
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    run_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "Transformer official45 baseline",
        "official_benchmark_reproduction": False,
        "protocol_note": "Custom development split: train=frh01+frh02, val=frh03, test=frh04. Test is NOT evaluated here.",
        "test_used_for_selection": False,
        "test_evaluated_in_this_script": False,
        "smoke": bool(args.smoke),
        "seed": seed,
        "cache_dir": str(cache_dir),
        "cache_verification": info.get("verification", {}),
        "cache_counts": info.get("counts", {}),
        "split": {
            "train_rows": int(len(train_idx)),
            "val_rows": int(len(val_idx)),
            "train_regions": sorted(set(str(x) for x in np.asarray(regions[train_idx]).tolist())),
            "val_regions": sorted(set(str(x) for x in np.asarray(regions[val_idx]).tolist())),
        },
        "model_config": model_config,
        "model_params": int(n_params),
        "training_config": {
            "ce_mode": ce_mode,
            "batch_size": batch_size,
            "epochs_requested": epochs,
            "epochs_ran": len(history),
            "lr": lr,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "patience": patience,
            "selection_metric": selection_metric,
            "num_workers": num_workers,
            "amp": amp,
            "device": str(device),
        },
        "class_weight_info": class_weight_info,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": {k: best_metrics[k] for k in ("n_samples", "oa", "macro_f1", "weighted_f1", "kappa")},
        "early_stopped": early_stopped,
        "timings": {"train_seconds": train_seconds, "val_seconds_total": val_seconds_total},
        "peak_gpu_mib": peak_gpu_mib,
        "model_size_bytes": int(model_size),
        "model_size_human": human_bytes(model_size),
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "artifacts": {
            "best_model": str(best_path),
            "last_model": str(output_dir / "last_model.pth"),
            "history": str(output_dir / "history.csv"),
        },
    }
    save_json(output_dir / "run_info.json", run_info)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    logging.info("best epoch=%d val=%s", best_epoch,
                 {k: best_metrics[k] for k in ("oa", "macro_f1", "weighted_f1", "kappa")})
    logging.info("peak GPU MiB=%.1f model=%s", peak_gpu_mib, human_bytes(model_size))
    logging.info("done; run_info=%s", output_dir / "run_info.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

