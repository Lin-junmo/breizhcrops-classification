#!/usr/bin/env python3
"""训练 Transformer-24，使用训练集填补/标准化和 attention mask。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.custom24 import BIN_COUNT, SPECTRAL_BANDS, load_cache  # noqa: E402
from src.data.custom24_modeling import (  # noqa: E402
    build_transformer_inputs,
    fit_train_stats,
    validate_masks,
)
from src.evaluation.metrics import (  # noqa: E402
    DEFAULT_CLASS_NAMES,
    compute_metrics,
    save_evaluation_bundle,
    save_json,
)
from src.models.temporal_transformer import TemporalTransformer  # noqa: E402
from src.training.utils import make_class_weights, set_seed  # noqa: E402
from src.utils import human_bytes  # noqa: E402


class Custom24Dataset(Dataset):
    def __init__(self, X: np.ndarray, mask: np.ndarray, y: np.ndarray) -> None:
        self.X = X
        self.mask = mask
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return (torch.from_numpy(np.asarray(self.X[i], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.mask[i], dtype=np.bool_)),
                torch.tensor(int(self.y[i]), dtype=torch.long))


def run_train_epoch(model, loader, criterion, optimizer, device, grad_clip: float, amp: bool) -> float:
    model.train()
    total_loss, n = 0.0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for x, mask, y in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x, mask)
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
def run_eval_epoch(model, loader, criterion, device, amp: bool):
    model.eval()
    total_loss, n = 0.0, 0
    preds, probs, targets = [], [], []
    for x, mask, y in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x, mask)
            loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite validation loss")
        p = torch.softmax(logits.float(), dim=-1)
        preds.append(p.argmax(-1).cpu().numpy())
        probs.append(p.cpu().numpy())
        targets.append(y.cpu().numpy())
        total_loss += float(loss) * len(y)
        n += len(y)
    return total_loss / max(n, 1), np.concatenate(targets), np.concatenate(preds), np.concatenate(probs)



def main() -> int:
    parser = argparse.ArgumentParser(description="Train Transformer-24 baseline.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "custom24_transformer.yaml"))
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
    cache_dir = Path(args.cache_dir or config["cache"]["dir"]).expanduser()
    output_dir = Path(args.output_dir or (config["output"]["smoke_dir"] if args.smoke else config["output"]["run_dir"])).expanduser()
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
    logging.info("Transformer custom24")
    logging.info("cache=%s output=%s smoke=%s", cache_dir, output_dir, args.smoke)
    set_seed(seed)

    cache = load_cache(cache_dir, mmap=True)
    X, mask = cache["X"], cache["mask"]
    y, field_ids, regions, split = cache["label"], cache["id"], cache["region"], cache["split"]
    info = cache["info"]
    if not info.get("verification", {}).get("all_checks", False):
        raise SystemExit("custom24 cache verification failed")
    if X.shape != (len(y), BIN_COUNT, len(SPECTRAL_BANDS)):
        raise SystemExit(f"unexpected X shape {X.shape}")
    validate_masks(mask, "custom24 mask")

    ce_mode = args.ce_mode or config["training"].get("ce_mode", "plain")
    batch_size = int(args.batch_size or config["training"].get("batch_size", 1024))
    num_workers = int(args.num_workers if args.num_workers is not None else config["training"].get("num_workers", 4))
    epochs = int(args.epochs if args.epochs is not None else (2 if args.smoke else config["training"].get("epochs", 80)))
    lr = float(args.lr if args.lr is not None else config["training"].get("lr", 1e-3))
    wd = float(args.weight_decay if args.weight_decay is not None else config["training"].get("weight_decay", 1e-4))
    grad_clip = float(config["training"].get("grad_clip", 1.0))
    patience = int(args.patience if args.patience is not None else config["training"].get("patience", 10))
    selection_metric = args.selection_metric or config["training"].get("selection_metric", "macro_f1")
    amp = bool(args.amp or config["training"].get("amp", False))

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]
    if args.smoke:
        train_idx = train_idx[: args.max_train or 5000]
        val_idx = val_idx[: args.max_val or 2000]
    else:
        if args.max_train is not None:
            train_idx = train_idx[: args.max_train]
        if args.max_val is not None:
            val_idx = val_idx[: args.max_val]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise SystemExit("empty train/val")
    logging.info("split train=%d val=%d test=%d", len(train_idx), len(val_idx), len(test_idx))

    stats = fit_train_stats(X, mask, train_idx)
    save_json(output_dir / "input_stats.json", stats)
    logging.info("train-only input stats saved; valid counts=%s", stats["valid_counts"])

    X_train, m_train = build_transformer_inputs(np.asarray(X[train_idx]), np.asarray(mask[train_idx]), stats)
    X_val, m_val = build_transformer_inputs(np.asarray(X[val_idx]), np.asarray(mask[val_idx]), stats)
    y_train = np.asarray(y[train_idx]).astype(np.int64)
    y_val = np.asarray(y[val_idx]).astype(np.int64)
    logging.info("standardized inputs train=%s val=%s", X_train.shape, X_val.shape)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA required")
    logging.info("device=%s %s", device, torch.cuda.get_device_name(0))
    logging.info("ce_mode=%s batch=%d epochs=%d lr=%g wd=%g patience=%d workers=%d amp=%s",
                 ce_mode, batch_size, epochs, lr, wd, patience, num_workers, amp)

    train_loader = DataLoader(Custom24Dataset(X_train, m_train, y_train), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=True,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(Custom24Dataset(X_val, m_val, y_val), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=True,
                            persistent_workers=num_workers > 0)

    class_weights, class_weight_info = make_class_weights(ce_mode, y_train)
    logging.info("class weights=%s", class_weight_info)
    weights_tensor = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    model_keys = ["input_dim", "num_classes", "d_model", "n_heads", "n_layers", "d_ff",
                  "dropout", "max_len", "norm_first", "activation"]
    model_config = {k: config["model"][k] for k in model_keys if k in config["model"]}
    model_config.update({"sequence_length": BIN_COUNT, "bands": SPECTRAL_BANDS,
                         "positional_encoding": "sinusoidal order index, not real date gaps",
                         "mask_semantics": "src_key_padding_mask = ~mask; True positions ignored"})
    model = TemporalTransformer(**{k: model_config[k] for k in model_keys if k in model_config}).to(device)
    logging.info("model params=%d", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    torch.cuda.reset_peak_memory_stats()


    history: List[Dict[str, Any]] = []
    per_class_history: List[Dict[str, Any]] = []
    best_value = float("-inf") if selection_metric != "loss" else float("inf")
    best_epoch = -1
    best_metrics = None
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
        logging.info("epoch %d/%d train_loss=%.5f val_loss=%.5f OA=%.4f macro=%.4f weighted=%.4f kappa=%.4f score=%s %.5f time=%.1fs",
                     epoch, epochs - 1, train_loss, val_loss, metrics["oa"], metrics["macro_f1"],
                     metrics["weighted_f1"], metrics["kappa"], selection_metric, score, time.time() - epoch_started)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "oa": metrics["oa"], "macro_f1": metrics["macro_f1"],
                        "weighted_f1": metrics["weighted_f1"], "kappa": metrics["kappa"],
                        "selection_score": score, "improved": bool(improved),
                        "epoch_seconds": time.time() - epoch_started, "val_seconds": val_seconds})
        for row in metrics["per_class"]:
            per_class_history.append({"epoch": epoch, **row})
        if improved:
            best_value, best_epoch, best_metrics, best_val_loss = score, epoch, metrics, val_loss
            best_y_true, best_y_pred, best_probs = val_true.copy(), val_pred.copy(), val_probs.copy()
            torch.save({"model_state": model.state_dict(), "model_config": model_config,
                        "epoch": epoch, "val_metrics": metrics, "val_loss": val_loss,
                        "class_weight_info": class_weight_info, "input_stats": stats,
                        "seed": seed, "ce_mode": ce_mode, "selection_metric": selection_metric},
                       best_path)
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                logging.info("early stopping at epoch %d", epoch)
                early_stopped = True
                break



    train_seconds = time.time() - train_started
    torch.save({"model_state": model.state_dict(), "model_config": model_config,
                "epoch": len(history) - 1}, output_dir / "last_model.pth")
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(per_class_history).to_csv(output_dir / "val_per_class_history.csv", index=False)
    save_json(output_dir / "class_weight_info.json", class_weight_info)
    if best_metrics is None:
        raise RuntimeError("no validation epoch completed")
    save_json(output_dir / "best_val_metrics.json", best_metrics)
    save_evaluation_bundle(output_dir, best_y_true, best_y_pred, best_probs,
                           np.asarray(field_ids[val_idx]), np.asarray(regions[val_idx]),
                           best_metrics, prefix="val_best", title="Transformer-24 best validation (frh03)")
    peak_gpu_mib = torch.cuda.max_memory_allocated() / 2**20
    model_size = best_path.stat().st_size
    n_params = sum(p.numel() for p in model.parameters())
    run_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "Transformer custom24",
        "official_benchmark_reproduction": False,
        "protocol_note": "Custom development split: train=frh01+frh02, val=frh03, test=frh04. Test not evaluated here.",
        "test_used_for_selection": False,
        "test_evaluated_in_this_script": False,
        "smoke": bool(args.smoke),
        "seed": seed,
        "cache_dir": str(cache_dir),
        "cache_verification": info.get("verification", {}),
        "cache_counts": info.get("counts", {}),
        "split": {"train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
                  "test_rows": int(len(test_idx)),
                  "train_regions": sorted(set(str(x) for x in np.asarray(regions[train_idx]).tolist())),
                  "val_regions": sorted(set(str(x) for x in np.asarray(regions[val_idx]).tolist())),
                  "test_regions": sorted(set(str(x) for x in np.asarray(regions[test_idx]).tolist()))},
        "model_config": model_config,
        "model_params": int(n_params),
        "input_stats": stats,
        "training_config": {"ce_mode": ce_mode, "batch_size": batch_size, "epochs_requested": epochs,
                            "epochs_ran": len(history), "lr": lr, "weight_decay": wd,
                            "grad_clip": grad_clip, "patience": patience,
                            "selection_metric": selection_metric, "num_workers": num_workers,
                            "amp": amp, "device": str(device)},
        "class_weight_info": class_weight_info,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": {k: best_metrics[k] for k in ("n_samples", "oa", "macro_f1", "weighted_f1", "kappa")},
        "early_stopped": early_stopped,
        "timings": {"train_seconds": train_seconds, "val_seconds_total": val_seconds_total},
        "peak_gpu_mib": peak_gpu_mib,
        "model_size_bytes": int(model_size),
        "model_size_human": human_bytes(model_size),
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                        "numpy": np.__version__, "pandas": pd.__version__},
        "artifacts": {"best_model": str(best_path), "last_model": str(output_dir / "last_model.pth"),
                      "history": str(output_dir / "history.csv")},
    }
    save_json(output_dir / "run_info.json", run_info)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    logging.info("best epoch=%d val=%s peak_gpu=%.1f MiB model=%s",
                 best_epoch, {k: best_metrics[k] for k in ("oa", "macro_f1", "weighted_f1", "kappa")},
                 peak_gpu_mib, human_bytes(model_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

