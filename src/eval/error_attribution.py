"""Disentangle OCR errors vs Classifier errors by comparing Raw Text vs Screenshot OCR predictions.

Directly satisfies the course evaluation requirement:
  "另测原始文本，区分 OCR 与分类错误"

Compares `pred_text_distilbert.csv` (raw text) against `pred_ocr_distilbert.csv` (screenshot OCR)
on the exact same 884 test samples, categorizing every error into:
  1. classifier_error_both_wrong : wrong on raw text AND wrong after OCR
  2. ocr_induced_error           : RIGHT on raw text, WRONG after OCR (pure OCR degradation)
  3. ocr_lucky_flip              : wrong on raw text, right after OCR (rare edge case)
  4. both_correct                : right on both raw text and OCR text

If `pred_vlm_lora_test.csv` (or `pred_vlm_zeroshot_test.csv`) is present, also measures how many
OCR-induced errors are rescued by the end-to-end VLM!
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import pandas as pd

from src.utils.metrics import save_json
from src.utils.paths import predictions_dir, results_metrics_dir


def run_error_attribution(storage_dir: str | None = None, max_examples: int = 15) -> Dict[str, Any]:
    pred_dir = predictions_dir(storage_dir)
    text_path = pred_dir / "pred_text_distilbert.csv"
    ocr_path = pred_dir / "pred_ocr_distilbert.csv"

    if not text_path.exists() or not ocr_path.exists():
        raise FileNotFoundError(
            f"Missing prediction files. Expected:\n  - {text_path}\n  - {ocr_path}\n"
            "Run train_distilbert.py and run_ocr_distilbert.py first."
        )

    df_text = pd.read_csv(text_path)
    df_ocr = pd.read_csv(ocr_path)
    merged = pd.merge(
        df_text[["sample_id", "y_true", "scam_type", "prob_scam", "y_pred"]],
        df_ocr[["sample_id", "raw_text", "ocr_text", "prob_scam", "y_pred"]],
        on="sample_id",
        suffixes=("_text", "_ocr"),
        how="inner",
    )

    text_ok = merged["y_pred_text"] == merged["y_true"]
    ocr_ok = merged["y_pred_ocr"] == merged["y_true"]

    both_correct = merged[text_ok & ocr_ok]
    classifier_err = merged[(~text_ok) & (~ocr_ok)]
    ocr_induced_err = merged[text_ok & (~ocr_ok)]
    ocr_lucky_flip = merged[(~text_ok) & ocr_ok]

    total_ocr_pipeline_errors = int((~ocr_ok).sum())
    n_classifier_err = int(len(classifier_err))
    n_ocr_induced = int(len(ocr_induced_err))

    summary: Dict[str, Any] = {
        "n_samples": int(len(merged)),
        "both_correct": int(len(both_correct)),
        "raw_text_total_errors": int((~text_ok).sum()),
        "ocr_pipeline_total_errors": total_ocr_pipeline_errors,
        "breakdown_of_ocr_pipeline_errors": {
            "classifier_intrinsic_errors": n_classifier_err,
            "ocr_induced_errors": n_ocr_induced,
            "classifier_error_share": round(n_classifier_err / max(total_ocr_pipeline_errors, 1), 4),
            "ocr_error_share": round(n_ocr_induced / max(total_ocr_pipeline_errors, 1), 4),
        },
        "ocr_lucky_flips": int(len(ocr_lucky_flip)),
        "ocr_induced_false_negatives_scam_missed": int((ocr_induced_err["y_true"] == "scam").sum()),
        "ocr_induced_false_positives_legit_flagged": int((ocr_induced_err["y_true"] == "legit").sum()),
    }

    # Optionally check how many OCR-induced errors are rescued by Zero-shot / LoRA VLM.
    vlm_rescue: Dict[str, Any] = {}
    for mode in ("zeroshot", "lora"):
        vlm_csv = pred_dir / f"pred_vlm_{mode}_test.csv"
        if vlm_csv.exists():
            df_vlm = pd.read_csv(vlm_csv)[["sample_id", "y_pred", "evidence"]]
            joined = pd.merge(ocr_induced_err, df_vlm, on="sample_id", how="inner")
            rescued = int((joined["y_pred"] == joined["y_true"]).sum())
            vlm_rescue[mode] = {
                "ocr_induced_evaluated": int(len(joined)),
                "rescued_by_vlm": rescued,
                "rescue_rate": round(rescued / max(len(joined), 1), 4),
            }
    if vlm_rescue:
        summary["vlm_rescue_on_ocr_errors"] = vlm_rescue

    # Export readable example cases for the technical report & PPT.
    examples: List[Dict[str, Any]] = []
    for row in ocr_induced_err.head(max_examples).itertuples(index=False):
        examples.append(
            {
                "sample_id": str(row.sample_id),
                "y_true": str(row.y_true),
                "scam_type": str(row.scam_type),
                "raw_text": str(row.raw_text),
                "ocr_text": str(row.ocr_text),
                "pred_raw_text": str(row.y_pred_text),
                "pred_ocr": str(row.y_pred_ocr),
                "prob_raw_text": round(float(row.prob_scam_text), 4),
                "prob_ocr": round(float(row.prob_scam_ocr), 4),
            }
        )

    out_summary = save_json(summary, results_metrics_dir() / "error_attribution.json")
    out_examples = save_json({"ocr_induced_examples": examples}, results_metrics_dir() / "ocr_error_examples.json")

    print("=== OCR vs Classifier Error Attribution ===")
    print(f"Total Test Samples         : {summary['n_samples']}")
    print(f"Raw-Text DistilBERT Errors : {summary['raw_text_total_errors']}")
    print(f"OCR+DistilBERT Total Errors: {summary['ocr_pipeline_total_errors']}")
    print(f"  - Classifier Intrinsic   : {n_classifier_err}")
    print(f"  - OCR-Induced Errors     : {n_ocr_induced}")
    if vlm_rescue:
        print(f"VLM Rescue on OCR Errors   : {vlm_rescue}")
    print(f"Saved -> {out_summary}\nSaved -> {out_examples}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze OCR vs Classifier errors on test set.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--max-examples", type=int, default=15, help="Number of OCR error examples to export")
    args = parser.parse_args()
    run_error_attribution(storage_dir=args.storage_dir, max_examples=args.max_examples)


if __name__ == "__main__":
    main()
