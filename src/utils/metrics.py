"""Unified evaluation metrics for all models in Check With Us.

Standardized metrics matching the course rubric:
- Scam Recall (诈骗召回率)
- False Positive Rate / False Hold Rate (正常信息误报率)
- Precision & F1-Score
- Confusion Matrix & per-scam-type recall
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np


def _to_binary_array(values: Iterable[Any]) -> np.ndarray:
    arr = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            arr.append(int(v))
        elif isinstance(v, (int, float, np.integer, np.floating)):
            arr.append(1 if int(v) == 1 else 0)
        else:
            s = str(v).strip().lower()
            arr.append(1 if s in {"scam", "1", "true", "yes", "spam"} else 0)
    return np.asarray(arr, dtype=np.int64)


def compute_binary_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    scam_types: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    yt = _to_binary_array(y_true)
    yp = _to_binary_array(y_pred)
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}")

    n = int(len(yt))
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())

    accuracy = (tp + tn) / n if n > 0 else 0.0
    scam_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * precision * scam_recall / (precision + scam_recall)) if (precision + scam_recall) > 0 else 0.0

    result: Dict[str, Any] = {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(float(accuracy), 4),
        "scam_recall": round(float(scam_recall), 4),
        "false_positive_rate": round(float(fpr), 4),
        "precision": round(float(precision), 4),
        "f1": round(float(f1), 4),
    }

    if scam_types is not None:
        st_arr = np.asarray([str(x) for x in scam_types])
        by_type: Dict[str, Dict[str, Any]] = {}
        unique_scam_types = sorted({t for t, y in zip(st_arr, yt) if y == 1})
        for t in unique_scam_types:
            mask = (st_arr == t) & (yt == 1)
            cnt = int(mask.sum())
            rec = float(yp[mask].mean()) if cnt > 0 else 0.0
            by_type[t] = {"n": cnt, "recall": round(rec, 4)}
        result["recall_by_type"] = by_type

    return result


def save_json(data: Dict[str, Any], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def format_metrics_summary(title: str, m: Dict[str, Any]) -> str:
    return (
        f"[{title}] n={m['n']} | "
        f"Scam Recall={m['scam_recall']:.4f} | "
        f"FPR(误报率)={m['false_positive_rate']:.4f} | "
        f"Precision={m['precision']:.4f} | "
        f"F1={m['f1']:.4f} | "
        f"Acc={m['accuracy']:.4f}"
    )
