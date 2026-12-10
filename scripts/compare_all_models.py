#!/usr/bin/env python3
"""统一比较 RF-45、Transformer-45、RF-24 和 Transformer-24 的测试结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def summary(path: Path) -> dict:
    return pd.read_csv(path).iloc[0].to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare four BreizhCrops models on identical test parcels.")
    parser.add_argument("--rf45", default=str(PROJECT_ROOT / "outputs/official45/rf"))
    parser.add_argument("--tf45", default=str(PROJECT_ROOT / "outputs/official45/transformer/ce_sqrt"))
    parser.add_argument("--rf24", default=str(PROJECT_ROOT / "outputs/custom24/rf"))
    parser.add_argument("--tf24", default=str(PROJECT_ROOT / "outputs/custom24/transformer/ce_plain"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs/reports"))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dirs = {
        "RF-45": Path(args.rf45).resolve(),
        "Transformer-45": Path(args.tf45).resolve(),
        "RF-24": Path(args.rf24).resolve(),
        "Transformer-24": Path(args.tf24).resolve(),
    }
    inputs = {"RF-45": "official45", "Transformer-45": "official45",
              "RF-24": "custom24", "Transformer-24": "custom24"}
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    ids = {name: np.load(d / "test_field_ids.npy") for name, d in dirs.items()}
    ytrue = {name: np.load(d / "test_y_true.npy") for name, d in dirs.items()}
    ref_name = "RF-45"
    for name in dirs:
        if not np.array_equal(ids[ref_name], ids[name]):
            raise SystemExit(f"test field IDs differ: {ref_name} vs {name}")
        if not np.array_equal(ytrue[ref_name], ytrue[name]):
            raise SystemExit(f"test labels differ: {ref_name} vs {name}")

    rows, per_class = [], []
    for name, d in dirs.items():
        info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
        if name in ("RF-45", "RF-24"):
            val = summary(d / "val_summary.csv")
            test = summary(d / "test_summary.csv")
            pc = pd.read_csv(d / "test_per_class.csv")
            params = None
        else:
            val = summary(d / "val_best_summary.csv")
            test = summary(d / "test_summary.csv")
            pc = pd.read_csv(d / "test_per_class.csv")
            params = int(info.get("model_params", 0))
        rows.append({
            "model": name, "input": inputs[name], "val_n": int(val["n_samples"]),
            "val_oa": float(val["oa"]), "val_macro_f1": float(val["macro_f1"]),
            "val_weighted_f1": float(val["weighted_f1"]), "val_kappa": float(val["kappa"]),
            "test_n": int(test["n_samples"]), "test_oa": float(test["oa"]),
            "test_macro_f1": float(test["macro_f1"]), "test_weighted_f1": float(test["weighted_f1"]),
            "test_kappa": float(test["kappa"]),
            "train_seconds": float(info.get("timings", {}).get("train_seconds", float("nan"))),
            "model_size_bytes": int(info.get("model_size_bytes", 0)),
            "model_params": params,
            "test_used_for_selection": bool(info.get("test_used_for_selection", False)),
        })
        for row in pc.to_dict("records"):
            per_class.append({"model": name, "input": inputs[name], **row})
    comparison = pd.DataFrame(rows)
    pc_df = pd.DataFrame(per_class)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    pc_df.to_csv(out / "per_class_comparison.csv", index=False)

    wide = pc_df.pivot(index=["classid", "classname"], columns="model", values="f1")
    wide = wide[list(dirs.keys())].reset_index()
    support = pc_df.groupby(["classid", "classname"])["support"].first().reset_index()
    wide = wide.merge(support, on=["classid", "classname"])
    wide.to_csv(out / "per_class_f1_wide.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    metrics = ["test_oa", "test_macro_f1", "test_weighted_f1", "test_kappa"]
    labels = ["OA", "Macro-F1", "Weighted-F1", "Kappa"]
    x = np.arange(len(metrics))
    width = 0.2
    for i, (_, row) in enumerate(comparison.iterrows()):
        ax.bar(x + (i - 1.5) * width, [row[m] for m in metrics], width, label=row["model"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test score")
    ax.set_title("Four-model test comparison (FRH04, identical parcels)")
    ax.legend(ncol=4)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(wide))
    width = 0.2
    for i, name in enumerate(dirs):
        ax.bar(x + (i - 1.5) * width, wide[name], width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(n={s})" for n, s in zip(wide["classname"], wide["support"])],
                       rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Test F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class test F1 across four models")
    ax.legend(ncol=4)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for ax, (name, d) in zip(axes.ravel(), dirs.items()):
        cm = pd.read_csv(d / "test_confusion_matrix.csv", index_col=0).to_numpy(dtype=float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices_4models.png", dpi=150)
    plt.close(fig)

    info = {
        "test_samples_identical": True,
        "test_n": int(len(ids[ref_name])),
        "models": list(dirs.keys()),
        "inputs": inputs,
        "rf45": str(dirs["RF-45"]), "tf45": str(dirs["Transformer-45"]),
        "rf24": str(dirs["RF-24"]), "tf24": str(dirs["Transformer-24"]),
        "test_used_for_selection": {name: bool(rows[i]["test_used_for_selection"])
                                    for i, name in enumerate(dirs)},
        "note": "Same test parcels/labels. 45-step and 24-period inputs are different preprocessing schemes.",
    }
    (out / "model_comparison_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    lines = [
        "# 四组模型统一比较",
        "",
        "同一测试地块、同一九类标签；四组 test_field_ids 与 test_y_true 已逐项校验一致。",
        "",
        "## 总体指标",
        "",
        "```text",
        comparison.to_string(index=False),
        "```",
        "",
        "## 逐类测试 F1（wide）",
        "",
        "```text",
        wide.to_string(index=False),
        "```",
        "",
        "## 解释边界",
        "",
        "- 这是自定义开发划分（train=frh01+frh02, val=frh03, test=frh04），不是官方 evaluation 复现。",
        "- FRH04 只在各模型/CE 方案通过 FRH03 选定后评估一次；没有根据测试结果调参。",
        "- 45 步与 24 期是不同输入方案；不能把差异单独归因于序列长度。",
        "- 两组 45 步模型共用 official45 缓存；两组 24 期模型共用 custom24 缓存。",
        "- 稀有类 sunflower/nuts 的 support 很小，逐类结论不可靠。",
        "- RF/Transformer 训练成本不可直接横向等价（CPU/GPU、模型规模差异大）。",
    ]
    (out / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(comparison.to_string(index=False))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
