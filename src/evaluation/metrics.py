"""统一的分类指标计算与混淆矩阵绘制。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ..utils import save_json


DEFAULT_CLASS_NAMES = [
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "sunflower",
    "orchards",
    "nuts",
    "permanent meadows",
    "temporary meadows",
]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[int] = range(9),
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    labels = list(labels)
    names = list(class_names) if class_names is not None else DEFAULT_CLASS_NAMES
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = []
    for i, label in enumerate(labels):
        per_class.append({
            "classid": int(label),
            "classname": names[i] if i < len(names) else str(label),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        })
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n_samples": int(len(y_true)),
        "oa": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "class_names": names,
    }


def metrics_to_frames(metrics: Dict[str, Any]) -> tuple:
    summary = {k: metrics[k] for k in ("n_samples", "oa", "macro_f1", "weighted_f1", "kappa")}
    per_class = pd.DataFrame(metrics["per_class"])
    return summary, per_class


def save_confusion_matrix(metrics: Dict[str, Any], path: Path, title: str = "Confusion matrix") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    names = metrics["class_names"]
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_evaluation_bundle(
    out_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
    field_ids: np.ndarray,
    regions: np.ndarray,
    metrics: Dict[str, Any],
    prefix: str,
    title: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{prefix}_y_true.npy", y_true)
    np.save(out_dir / f"{prefix}_y_pred.npy", y_pred)
    np.save(out_dir / f"{prefix}_field_ids.npy", field_ids)
    np.save(out_dir / f"{prefix}_regions.npy", regions)
    if y_score is not None:
        np.save(out_dir / f"{prefix}_y_score.npy", y_score)
    summary, per_class = metrics_to_frames(metrics)
    save_json(out_dir / f"{prefix}_metrics.json", metrics)
    pd.DataFrame([summary]).to_csv(out_dir / f"{prefix}_summary.csv", index=False)
    per_class.to_csv(out_dir / f"{prefix}_per_class.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=metrics["class_names"],
                 columns=metrics["class_names"]).to_csv(out_dir / f"{prefix}_confusion_matrix.csv")
    save_confusion_matrix(metrics, out_dir / f"{prefix}_confusion_matrix.png", title=title)
    lines = [f"{prefix} metrics", f"n={metrics['n_samples']}", f"OA={metrics['oa']:.6f}",
             f"Macro-F1={metrics['macro_f1']:.6f}", f"Weighted-F1={metrics['weighted_f1']:.6f}",
             f"Kappa={metrics['kappa']:.6f}", "", "classid\tclassname\tprecision\trecall\tf1\tsupport"]
    for row in metrics["per_class"]:
        lines.append(f"{row['classid']}\t{row['classname']}\t{row['precision']:.6f}\t"
                     f"{row['recall']:.6f}\t{row['f1']:.6f}\t{row['support']}")
    (out_dir / f"{prefix}_classification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
