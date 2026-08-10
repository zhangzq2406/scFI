from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import json
import os
import numpy as np


def _average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Simple AP implementation (no sklearn dependency).
    y_true: {0,1}
    y_score: float
    """
    order = np.argsort(-y_score)
    y_true = y_true[order]
    tp = np.cumsum(y_true == 1)
    fp = np.cumsum(y_true == 0)
    denom = tp + fp
    precision = tp / np.maximum(denom, 1)
    recall = tp / np.maximum(tp[-1], 1)

    ap = 0.0
    prev_recall = 0.0
    for i in range(len(y_true)):
        if y_true[i] == 1:
            ap += precision[i] * (recall[i] - prev_recall)
            prev_recall = recall[i]
    return float(ap)


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    AUC via rank statistic.
    """
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_ranks_pos = ranks[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def load_sparse_mask_npz(mask_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Load sparse mask saved by stage1_infer.py:
      npz fields: cell, gene, posterior, N, G, mode, thr/topk/q/fdr_...
    Returns:
      mask_bool: (N,G) bool
      meta: dict of other stored fields
    """
    z = np.load(mask_path, allow_pickle=True)
    N = int(z["N"])
    G = int(z["G"])
    cell = z["cell"].astype(np.int64)
    gene = z["gene"].astype(np.int64)

    mask = np.zeros((N, G), dtype=bool)
    if cell.size > 0:
        mask[cell, gene] = True

    meta = {}
    for k in z.files:
        if k in {"cell", "gene"}:
            continue
        meta[k] = z[k].item() if np.ndim(z[k]) == 0 else z[k]
    return mask, meta


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else 0.0


def compute_stage1_debug_stats(
    X: np.ndarray,
    posterior_dense: np.ndarray,
    true_dropout_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Debug diagnostics for stage1 posterior on observed zeros.

    Returns summary stats that help determine whether the posterior collapses,
    including class-wise posterior means and ranking metrics.
    """
    X = np.asarray(X)
    posterior_dense = np.asarray(posterior_dense, dtype=np.float32)
    true_dropout_mask = np.asarray(true_dropout_mask).astype(np.uint8)

    assert X.shape == posterior_dense.shape == true_dropout_mask.shape, (
        f"Shape mismatch: X{X.shape}, posterior{posterior_dense.shape}, true{true_dropout_mask.shape}"
    )

    is_zero = (X == 0)
    y_true = true_dropout_mask[is_zero].astype(np.int64)
    y_score = posterior_dense[is_zero].astype(np.float32)

    out: Dict[str, float] = {
        "num_zero": int(is_zero.sum()),
        "num_true_dropout_zero": int((y_true == 1).sum()),
        "num_true_non_dropout_zero": int((y_true == 0).sum()),
        "posterior_mean": float(y_score.mean()) if y_score.size > 0 else float("nan"),
        "posterior_median": float(np.median(y_score)) if y_score.size > 0 else float("nan"),
        "posterior_p90": float(np.quantile(y_score, 0.90)) if y_score.size > 0 else float("nan"),
        "posterior_p95": float(np.quantile(y_score, 0.95)) if y_score.size > 0 else float("nan"),
        "posterior_p99": float(np.quantile(y_score, 0.99)) if y_score.size > 0 else float("nan"),
        "true_p_dropout_given_zero_mean": float(y_true.mean()) if y_true.size > 0 else float("nan"),
    }

    dropout_scores = y_score[y_true == 1]
    non_dropout_scores = y_score[y_true == 0]

    out.update({
        "dropout_zero_posterior_mean": float(dropout_scores.mean()) if dropout_scores.size > 0 else float("nan"),
        "dropout_zero_posterior_median": float(np.median(dropout_scores)) if dropout_scores.size > 0 else float("nan"),
        "non_dropout_zero_posterior_mean": float(non_dropout_scores.mean()) if non_dropout_scores.size > 0 else float("nan"),
        "non_dropout_zero_posterior_median": float(np.median(non_dropout_scores)) if non_dropout_scores.size > 0 else float("nan"),
    })

    if y_true.size > 0 and len(np.unique(y_true)) >= 2:
        out["AUPRC"] = _average_precision_score(y_true, y_score)
        out["AUROC"] = _roc_auc_score(y_true, y_score)
    else:
        out["AUPRC"] = float("nan")
        out["AUROC"] = float("nan")

    for thr in [0.3, 0.5, 0.7, 0.9]:
        pred = (y_score >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        out[f"thr_{thr}_tp"] = tp
        out[f"thr_{thr}_fp"] = fp
        out[f"thr_{thr}_fn"] = fn
        out[f"thr_{thr}_precision"] = _safe_div(tp, tp + fp)
        out[f"thr_{thr}_recall"] = _safe_div(tp, tp + fn)
        out[f"thr_{thr}_f1"] = _safe_div(
            2.0 * out[f"thr_{thr}_precision"] * out[f"thr_{thr}_recall"],
            out[f"thr_{thr}_precision"] + out[f"thr_{thr}_recall"],
        )

    return out


def maybe_save_debug_stats(debug_stats: Dict[str, float], save_path: Optional[str] = None) -> None:
    if not save_path:
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(debug_stats, f, ensure_ascii=False, indent=2)


def print_stage1_debug_stats(debug_stats: Dict[str, float]) -> None:
    print("\n=== [DEBUG] Stage1 posterior diagnostics ===")
    keys_in_order = [
        "num_zero",
        "num_true_dropout_zero",
        "num_true_non_dropout_zero",
        "true_p_dropout_given_zero_mean",
        "posterior_mean",
        "posterior_median",
        "posterior_p90",
        "posterior_p95",
        "posterior_p99",
        "dropout_zero_posterior_mean",
        "dropout_zero_posterior_median",
        "non_dropout_zero_posterior_mean",
        "non_dropout_zero_posterior_median",
        "AUPRC",
        "AUROC",
    ]
    for k in keys_in_order:
        if k in debug_stats:
            print(f"{k}: {debug_stats[k]}")


def eval_mask_full_on_observed_zeros(
    X: np.ndarray,
    mask_bool: np.ndarray,
    true_dropout_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Full evaluation of a predicted dropout mask on *observed zeros only* (X==0).
    """
    X = np.asarray(X)
    mask_bool = np.asarray(mask_bool).astype(bool)
    true_dropout_mask = np.asarray(true_dropout_mask).astype(np.uint8)

    assert X.shape == mask_bool.shape == true_dropout_mask.shape, (
        f"Shape mismatch: X{X.shape}, mask{mask_bool.shape}, true{true_dropout_mask.shape}"
    )

    is_zero = (X == 0)
    num_zero = int(is_zero.sum())

    y = true_dropout_mask[is_zero].astype(np.uint8)
    yhat = mask_bool[is_zero].astype(np.uint8)

    TP = int(((yhat == 1) & (y == 1)).sum())
    FP = int(((yhat == 1) & (y == 0)).sum())
    FN = int(((yhat == 0) & (y == 1)).sum())
    TN = int(((yhat == 0) & (y == 0)).sum())

    selected = TP + FP
    true_dropout_zero = int((y == 1).sum())

    precision = _safe_div(TP, TP + FP)
    recall = _safe_div(TP, TP + FN)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    fdr = _safe_div(FP, TP + FP)
    fnr = _safe_div(FN, TP + FN)
    selected_over_zero = _safe_div(selected, num_zero)
    tp_over_true_dropout_zero = _safe_div(TP, true_dropout_zero)

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "FDR": fdr,
        "FNR": fnr,
        "selected": int(selected),
        "num_zero": int(num_zero),
        "selected_over_zero": selected_over_zero,
        "true_dropout_zero": int(true_dropout_zero),
        "TP_over_true_dropout_zero": tp_over_true_dropout_zero,
    }


def eval_mask_full_on_observed_zeros_from_npz(dataset, mask_npz_path: str):
    X = np.asarray(dataset.X if hasattr(dataset, "X") else dataset.get_X_numpy())
    true_dropout_mask = np.asarray(dataset.true_dropout_mask)

    npz = np.load(mask_npz_path, allow_pickle=True)
    cells = npz["cell"].astype(np.int64)
    genes = npz["gene"].astype(np.int64)
    N = int(npz["N"])
    G = int(npz["G"])

    mask_bool = np.zeros((N, G), dtype=bool)
    if cells.size > 0:
        mask_bool[cells, genes] = True

    return eval_mask_full_on_observed_zeros(X=X, mask_bool=mask_bool, true_dropout_mask=true_dropout_mask)


def eval_mask_full_from_npz(
    X: np.ndarray,
    mask_path: str,
    true_dropout_mask: np.ndarray,
) -> Dict[str, float]:
    mask_bool, meta = load_sparse_mask_npz(mask_path)
    metrics = eval_mask_full_on_observed_zeros(X, mask_bool, true_dropout_mask)
    for k in ["mode", "thr", "topk", "q", "fdr_alpha", "fdr_cutoff", "fdr_p_cutoff"]:
        if k in meta:
            try:
                metrics[k] = float(meta[k]) if np.ndim(meta[k]) == 0 else meta[k]
            except Exception:
                metrics[k] = meta[k]
    return metrics


def evaluate_stage1_on_synthetic(
    X: np.ndarray,
    posterior_dense: np.ndarray,
    true_dropout_mask: np.ndarray,
    save_debug_json_path: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """
    只在观测为 0 的位置评估：这符合你的任务定义（辨别 dropout 0）。
    X: (N,G) int
    posterior_dense: (N,G) float, 仅 zero 位置有效也行
    true_dropout_mask: (N,G) uint8/bool, 1 表示 true dropout
    """
    is_zero = (X == 0)
    y_true = true_dropout_mask[is_zero].astype(np.int64)
    y_score = posterior_dense[is_zero].astype(np.float32)

    ap = _average_precision_score(y_true, y_score)
    auc = _roc_auc_score(y_true, y_score)

    metrics = {"AUPRC": ap, "AUROC": auc, "n_eval": int(is_zero.sum())}
    for thr in [0.3, 0.5, 0.7, 0.9]:
        pred = (y_score >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        metrics[f"thr_{thr}_precision"] = float(prec)
        metrics[f"thr_{thr}_recall"] = float(rec)
        metrics[f"thr_{thr}_f1"] = float(_safe_div(2.0 * prec * rec, prec + rec))

    debug_stats = compute_stage1_debug_stats(X, posterior_dense, true_dropout_mask)
    metrics.update({f"debug_{k}": v for k, v in debug_stats.items()})

    if verbose:
        print_stage1_debug_stats(debug_stats)
    maybe_save_debug_stats(debug_stats, save_debug_json_path)
    return metrics


def eval_mask_on_zeros(X: np.ndarray, mask_sparse_path: str, true_dropout_mask: np.ndarray) -> dict:
    """
    在 x==0 的位置上评估 mask 的 precision/recall。
    mask_sparse_path: dropout_mask_sparse.npz（cell,gene）
    true_dropout_mask: (N,G) uint8/bool
    """
    d = np.load(mask_sparse_path, allow_pickle=True)
    cell = d["cell"].astype(np.int64)
    gene = d["gene"].astype(np.int64)

    N, G = X.shape
    is_zero = (X == 0)

    pred = np.zeros((N, G), dtype=np.uint8)
    pred[cell, gene] = 1

    y_true = true_dropout_mask[is_zero].astype(np.uint8)
    y_pred = pred[is_zero].astype(np.uint8)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)

    return {
        "mask_precision": float(prec),
        "mask_recall": float(rec),
        "mask_size": int(pred.sum()),
        "zero_count": int(is_zero.sum()),
        "mask_over_zero": float(pred.sum() / max(is_zero.sum(), 1)),
    }

