"""Aggregate all 5 experiment groups into summary tables and report-ready figures.

Reads lightweight evaluation JSON files from `results/metrics/`:
  1. ngram_text_eval.json
  2. distilbert_text_eval.json
  3. ocr_distilbert_eval.json
  4. vlm_zeroshot_eval.json
  5. vlm_lora_eval.json
  + error_attribution.json (optional)

Writes:
  - `results/summary_table.md`
  - `results/summary_table.csv`
  - `results/figures/metrics_comparison.png`
  - `results/figures/confusion_matrices.png`
  - `results/figures/error_attribution.png` (when error_attribution.json exists)
  - `results/figures/lora_training_curve.png` (when vlm_lora_train_log.json exists)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.paths import REPO_ROOT, results_figures_dir, results_metrics_dir

ORDERED_FILES = [
    ("ngram_text_eval.json", "n-gram + LR", "Raw Text", "No"),
    ("distilbert_text_eval.json", "DistilBERT", "Raw Text", "No"),
    ("ocr_distilbert_eval.json", "OCR + DistilBERT", "Screenshot", "No"),
    ("vlm_zeroshot_eval.json", "Zero-shot VLM", "Screenshot", "Yes"),
    ("vlm_lora_eval.json", "LoRA VLM", "Screenshot", "Yes"),
]


def load_all_results() -> List[Dict[str, Any]]:
    mdir = results_metrics_dir()
    rows: List[Dict[str, Any]] = []
    for fname, short_name, modality, has_evidence in ORDERED_FILES:
        fpath = mdir / fname
        if not fpath.exists():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        tm = data.get("test", {})
        rows.append(
            {
                "Model": short_name,
                "Modality": modality,
                "N": tm.get("n", 0),
                "Scam Recall": tm.get("scam_recall", 0.0),
                "FPR": tm.get("false_positive_rate", 0.0),
                "Precision": tm.get("precision", 0.0),
                "F1": tm.get("f1", 0.0),
                "Accuracy": tm.get("accuracy", 0.0),
                "Evidence Output": has_evidence,
                "tp": tm.get("tp", 0),
                "fp": tm.get("fp", 0),
                "tn": tm.get("tn", 0),
                "fn": tm.get("fn", 0),
            }
        )
    return rows


def plot_metrics_comparison(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]})

    x = np.arange(len(df))
    width = 0.34
    labels = [f"{r.Model}\n({r.Modality})" for r in df.itertuples(index=False)]

    # Left: Scam Recall & F1 (higher is better)
    ax0 = axes[0]
    b1 = ax0.bar(x - width / 2, df["Scam Recall"] * 100, width, label="Scam Recall (%)", color="#2563EB")
    b2 = ax0.bar(x + width / 2, df["F1"] * 100, width, label="F1-Score (%)", color="#10B981")
    ax0.set_title("Scam Recall & F1-Score Comparison (Higher is Better)", fontsize=12, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=9)
    ax0.set_ylabel("Percentage (%)")
    ax0.set_ylim(0, 108)
    ax0.grid(axis="y", linestyle="--", alpha=0.4)
    ax0.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # Right: False Positive Rate (lower is better)
    ax1 = axes[1]
    b3 = ax1.bar(x, df["FPR"] * 100, width=0.52, color="#EF4444", alpha=0.88)
    ax1.set_title("Legit False Alarm Rate (FPR ↓)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r.Model for r in df.itertuples(index=False)], rotation=20, ha="right", fontsize=9)
    ax1.set_ylabel("False Positive Rate (%)")
    ymax = max(8.0, float((df["FPR"] * 100).max()) * 1.35)
    ax1.set_ylim(0, ymax)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout(pad=1.4)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(df: pd.DataFrame, out_path: Path) -> None:
    n_models = len(df)
    fig, axes = plt.subplots(1, n_models, figsize=(3.4 * n_models, 3.3))
    if n_models == 1:
        axes = [axes]

    for ax, r in zip(axes, df.itertuples(index=False)):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{r.Model}\n({r.Modality})", fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Legit", "Pred Scam"], fontsize=8)
        ax.set_yticklabels(["True Legit", "True Scam"], fontsize=8)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_error_attribution(attr: Dict[str, Any], out_path: Path) -> None:
    bd = attr["breakdown_of_ocr_pipeline_errors"]
    cats = ["Classifier Intrinsic\nErrors", "OCR-Induced\nErrors"]
    vals = [bd["classifier_intrinsic_errors"], bd["ocr_induced_errors"]]
    colors = ["#6366F1", "#F59E0B"]

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bars = ax.bar(cats, vals, width=0.5, color=colors)
    ax.set_title("OCR + DistilBERT Error Breakdown (Raw Text vs Screenshot)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Test Samples")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ymax = max(5, max(vals) * 1.25)
    ax.set_ylim(0, ymax)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.02, str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_lora_training_curve(log_data: Dict[str, Any], out_path: Path) -> None:
    history = log_data.get("history", [])
    val_hist = log_data.get("val_history", [])
    if not history:
        return
    steps = np.array([h.get("opt_step", i + 1) for i, h in enumerate(history)], dtype=float)
    losses = np.array([h.get("loss", 0.0) for h in history], dtype=float)
    epochs_arr = np.array([h.get("epoch", 1) for h in history], dtype=int)

    ncols = 2 if val_hist else 1
    fig, axes = plt.subplots(1, ncols, figsize=(12.2 if ncols == 2 else 7.2, 4.4))
    ax0 = axes[0] if ncols == 2 else axes

    ax0.plot(steps, losses, color="#93C5FD", alpha=0.45, linewidth=0.9, label="Step Loss")
    win = min(25, max(1, len(losses) // 10))
    if win > 1:
        kernel = np.ones(win) / win
        smooth = np.convolve(losses, kernel, mode="valid")
        ax0.plot(steps[win - 1 :], smooth, color="#2563EB", linewidth=2.0, label=f"Moving Avg (w={win})")
    ymax_loss = float(max(losses)) if len(losses) else 1.0
    n_epochs_total = max(int(log_data.get("epochs", 1)), int(max(epochs_arr)) if len(epochs_arr) else 1, len(val_hist))
    n_samples_total = int(log_data.get("train_samples", 7608))
    for ep in sorted(set(epochs_arr)):
        if ep > 1:
            idx = int(np.argmax(epochs_arr == ep))
            ax0.axvline(steps[idx], color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.6)
            label_y = ymax_loss * (0.60 if ep >= 3 else 0.86)
            ax0.text(steps[idx] + 12, label_y, f"Epoch {ep}", fontsize=8.5, color="#374151", fontweight="bold")
    ax0.set_title(f"LoRA SFT Training Loss ({n_epochs_total} Epochs, {n_samples_total:,} Samples)", fontsize=11.2, fontweight="bold")
    ax0.set_xlabel("Optimizer Step")
    ax0.set_ylabel("Cross-Entropy Loss")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=9)

    if ncols == 2:
        ax1 = axes[1]
        ep_x = [int(v["epoch"]) for v in val_hist]
        val_f1 = [float(v["f1"]) * 100 for v in val_hist]
        val_rec = [float(v["scam_recall"]) * 100 for v in val_hist]
        val_acc = [float(v["accuracy"]) * 100 for v in val_hist]
        ax1.plot(ep_x, val_f1, marker="o", linewidth=2.2, color="#10B981", label="Val F1 (%)")
        ax1.plot(ep_x, val_rec, marker="s", linewidth=2.0, color="#2563EB", label="Val Scam Recall (%)")
        ax1.plot(ep_x, val_acc, marker="^", linewidth=1.8, color="#8B5CF6", linestyle="--", label="Val Accuracy (%)")
        best_ep = log_data.get("best_epoch")
        if best_ep is not None and int(best_ep) in ep_x:
            bi = ep_x.index(int(best_ep))
            ax1.axvline(int(best_ep), color="#D97706", linestyle=":", linewidth=1.6, label=f"Best Epoch ({best_ep}: F1={val_f1[bi]:.2f}%)")
        for x0, y_f1, y_rec in zip(ep_x, val_f1, val_rec):
            ax1.text(x0, y_f1 - 0.35, f"{y_f1:.2f}%", ha="center", va="top", fontsize=8.5, color="#065F46", fontweight="bold")
            rec_dy = -0.38 if x0 in (3, 5) else 0.32
            rec_va = "top" if x0 in (3, 5) else "bottom"
            ax1.text(x0, y_rec + rec_dy, f"{y_rec:.2f}%", ha="center", va=rec_va, fontsize=8.5, color="#1E40AF")
        ax1.set_title("Per-Epoch Real Validation Performance (n=854)", fontsize=11.2, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Percentage (%)")
        ax1.set_xticks(ep_x)
        ymin = max(80.0, min(val_f1 + val_rec + val_acc) - 3.5)
        ax1.set_ylim(ymin, 101.8)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout(pad=1.2)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_per_type_recall(out_path: Path) -> None:
    """Compare per-scam-type recall across the 3 screenshot pipelines + raw-text DistilBERT."""
    mdir = results_metrics_dir()
    series_spec = [
        ("distilbert_text_eval.json", "DistilBERT (Raw Text)", "#6366F1"),
        ("ocr_distilbert_eval.json", "OCR + DistilBERT", "#F59E0B"),
        ("vlm_zeroshot_eval.json", "Zero-shot VLM", "#EF4444"),
        ("vlm_lora_eval.json", "LoRA VLM (Best Ep2)", "#10B981"),
    ]
    loaded = []
    for fname, label, color in series_spec:
        p = mdir / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            rbt = d.get("test", {}).get("recall_by_type", {})
            if rbt:
                loaded.append((label, color, rbt))
    if not loaded:
        return

    categories = ["bank_alert", "delivery", "impostor", "prize", "investment", "gift_card", "other"]
    cats_present = [c for c in categories if any(c in rbt for _, _, rbt in loaded)]
    cat_labels = [
        f"{c}\n(n={loaded[-1][2].get(c, {}).get('n', 0)})" for c in cats_present
    ]

    x = np.arange(len(cats_present))
    n_s = len(loaded)
    w = 0.78 / n_s
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    for i, (label, color, rbt) in enumerate(loaded):
        vals = [float(rbt.get(c, {}).get("recall", 0.0)) * 100 for c in cats_present]
        offset = (i - (n_s - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.92, label=label, color=color, alpha=0.92)
        if "LoRA" in label:
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%" if v >= 99.9 else f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=8, fontweight="bold", color="#065F46")

    n_100 = sum(1 for c in cats_present if float(loaded[-1][2].get(c, {}).get("recall", 0.0)) >= 0.999)
    ax.set_title(
        f"Per-Scam-Type Recall on Test Set (LoRA VLM: {n_100}/{len(cats_present)} Categories at 100%)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=9)
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize() -> None:
    rows = load_all_results()
    if not rows:
        print("No evaluation JSON files found under results/metrics/ yet.")
        return

    df = pd.DataFrame(rows)
    display_cols = ["Model", "Modality", "N", "Scam Recall", "FPR", "Precision", "F1", "Accuracy", "Evidence Output"]
    csv_out = REPO_ROOT / "results" / "summary_table.csv"
    df[display_cols].to_csv(csv_out, index=False)

    # Render clean Markdown table
    lines = [
        "# Check With Us 实验结果汇总表（Test Set）",
        "",
        "| 模型方法 | 输入模态 | 样本数 | 诈骗召回率 (Recall ↑) | 正常信息误报率 (FPR ↓) | Precision ↑ | F1 ↑ | Accuracy ↑ | 输出支持文字 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['Model']} | {r['Modality']} | {r['N']} | {r['Scam Recall']:.4f} | {r['FPR']:.4f} | "
            f"{r['Precision']:.4f} | {r['F1']:.4f} | {r['Accuracy']:.4f} | {r['Evidence Output']} |"
        )

    attr_path = results_metrics_dir() / "error_attribution.json"
    if attr_path.exists():
        attr = json.loads(attr_path.read_text(encoding="utf-8"))
        bd = attr["breakdown_of_ocr_pipeline_errors"]
        lines += [
            "",
            "## 原始文本 vs 截图 OCR 误差拆分",
            f"- 原始文本 DistilBERT 总错误数：**{attr['raw_text_total_errors']}**",
            f"- 截图 OCR + DistilBERT 总错误数：**{attr['ocr_pipeline_total_errors']}**",
            f"  - 其中分类模型本身错误：**{bd['classifier_intrinsic_errors']}**（占比 {bd['classifier_error_share']*100:.1f}%）",
            f"  - 其中 OCR 引入的错误：**{bd['ocr_induced_errors']}**（占比 {bd['ocr_error_share']*100:.1f}%）",
        ]
        if "vlm_rescue_on_ocr_errors" in attr:
            lines.append(f"- 端到端 VLM 在 OCR 错误样本上的挽回情况：`{attr['vlm_rescue_on_ocr_errors']}`")

    md_out = REPO_ROOT / "results" / "summary_table.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fdir = results_figures_dir()
    plot_metrics_comparison(df, fdir / "metrics_comparison.png")
    plot_confusion_matrices(df, fdir / "confusion_matrices.png")
    if attr_path.exists():
        plot_error_attribution(json.loads(attr_path.read_text(encoding="utf-8")), fdir / "error_attribution.png")
    train_log_path = results_metrics_dir() / "vlm_lora_train_log.json"
    if train_log_path.exists():
        plot_lora_training_curve(json.loads(train_log_path.read_text(encoding="utf-8")), fdir / "lora_training_curve.png")
    plot_per_type_recall(fdir / "per_type_recall.png")

    print(md_out.read_text(encoding="utf-8"))
    print(f"Saved summary -> {md_out}\nSaved figures -> {fdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize all metrics and generate report figures.")
    parser.parse_args()
    summarize()


if __name__ == "__main__":
    main()
