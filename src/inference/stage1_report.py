from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


EPS = 1e-8


def _save_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _save_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_sparse_prediction(mask_path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    z = np.load(mask_path, allow_pickle=True)
    N = int(z['N'])
    G = int(z['G'])
    cell = z['cell'].astype(np.int64)
    gene = z['gene'].astype(np.int64)

    pred_mask = np.zeros((N, G), dtype=np.uint8)
    pred_mask[cell, gene] = 1

    pred_score = None
    if 'posterior' in z.files:
        posterior = z['posterior'].astype(np.float32)
        pred_score = np.zeros((N, G), dtype=np.float32)
        pred_score[cell, gene] = posterior

    meta: Dict[str, Any] = {}
    for k in z.files:
        if k in {'cell', 'gene', 'posterior'}:
            continue
        v = z[k]
        meta[k] = v.item() if np.ndim(v) == 0 else v.tolist()
    return pred_mask, pred_score, meta


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = y_true.astype(np.uint8)
    y_pred = y_pred.astype(np.uint8)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn}


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else 0.0


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    c = _confusion(y_true, y_pred)
    tp, fp, fn, tn = c['TP'], c['FP'], c['FN'], c['TN']
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    balanced_acc = 0.5 * (recall + specificity)
    out: Dict[str, float] = {
        **c,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'F1': f1,
        'balanced_accuracy': balanced_acc,
        'selected_ratio': float(y_pred.mean()) if y_pred.size > 0 else 0.0,
        'positive_ratio': float(y_true.mean()) if y_true.size > 0 else 0.0,
    }
    return out


def _average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_true = y_true[order]
    tp = np.cumsum(y_true == 1)
    fp = np.cumsum(y_true == 0)
    denom = tp + fp
    precision = tp / np.maximum(denom, 1)
    total_pos = max(int((y_true == 1).sum()), 1)
    recall = tp / total_pos

    ap = 0.0
    prev_recall = 0.0
    for i in range(len(y_true)):
        if y_true[i] == 1:
            ap += precision[i] * (recall[i] - prev_recall)
            prev_recall = recall[i]
    return float(ap)


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_ranks_pos = ranks[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _threshold_scan(y_true: np.ndarray, y_score: np.ndarray, thresholds: Iterable[float]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        pred = (y_score >= thr).astype(np.uint8)
        m = _binary_metrics(y_true, pred)
        rows.append({
            'threshold': float(thr),
            'precision': m['precision'],
            'recall': m['recall'],
            'F1': m['F1'],
            'specificity': m['specificity'],
            'balanced_accuracy': m['balanced_accuracy'],
            'selected_ratio': m['selected_ratio'],
            'TP': m['TP'],
            'FP': m['FP'],
            'FN': m['FN'],
            'TN': m['TN'],
        })
    return rows


def _plot_hist_two(pred_a: np.ndarray, pred_b: np.ndarray, label_a: str, label_b: str, title: str, xlabel: str, out_path: str) -> None:
    plt.figure(figsize=(7, 5))
    plt.hist(pred_a, bins=50, alpha=0.6, label=label_a)
    plt.hist(pred_b, bins=50, alpha=0.6, label=label_b)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_ratio_hist(values: np.ndarray, out_path: str) -> None:
    plt.figure(figsize=(7, 5))
    plt.hist(values[np.isfinite(values)], bins=50, alpha=0.85)
    plt.title('Pred / True dropout ratio per cell')
    plt.xlabel('Pred / True ratio')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_posterior_hist(dropout_scores: np.ndarray, biozero_scores: np.ndarray, out_path: str) -> None:
    plt.figure(figsize=(7, 5))
    plt.hist(biozero_scores, bins=50, alpha=0.6, density=True, label='Biological zero')
    plt.hist(dropout_scores, bins=50, alpha=0.6, density=True, label='True dropout zero')
    plt.title('Posterior distribution on observed zeros')
    plt.xlabel('Posterior score')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_threshold_scan(rows: List[Dict[str, Any]], out_path: str) -> None:
    thr = np.asarray([r['threshold'] for r in rows], dtype=np.float32)
    plt.figure(figsize=(8, 5))
    for key in ['precision', 'recall', 'F1', 'selected_ratio']:
        plt.plot(thr, [r[key] for r in rows], label=key)
    plt.xlabel('Threshold')
    plt.ylabel('Value')
    plt.title('Threshold scan on observed zeros')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _true_mask_from_dataset(dataset) -> Optional[np.ndarray]:
    true_mask = getattr(dataset, 'true_dropout_mask', None)
    if true_mask is not None:
        return np.asarray(true_mask).astype(np.uint8)
    holdout_mask = getattr(dataset, 'eval_holdout_mask', None)
    if holdout_mask is not None:
        return np.asarray(holdout_mask).astype(np.uint8)
    return None


def _cell_type_ids_from_dataset(dataset) -> Optional[np.ndarray]:
    cell_type_ids = getattr(dataset, 'cell_type_ids', None)
    if cell_type_ids is None:
        return None
    arr = np.asarray(cell_type_ids)
    return arr if arr.ndim == 1 and arr.size > 0 else None


def _build_gene_bins(X: np.ndarray) -> Dict[str, np.ndarray]:
    gene_mean = np.asarray(X.mean(axis=0)).ravel()
    q1, q2 = np.quantile(gene_mean, [1/3, 2/3])
    return {
        'low': gene_mean <= q1,
        'mid': (gene_mean > q1) & (gene_mean <= q2),
        'high': gene_mean > q2,
    }


def _build_depth_bins(X: np.ndarray) -> Dict[str, np.ndarray]:
    depth = np.asarray(X.sum(axis=1)).ravel()
    q1, q2 = np.quantile(depth, [1/3, 2/3])
    return {
        'low': depth <= q1,
        'mid': (depth > q1) & (depth <= q2),
        'high': depth > q2,
    }


def _stratified_metrics_rows(X: np.ndarray, pred_mask: np.ndarray, true_mask: np.ndarray, groups: Dict[str, np.ndarray], axis: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name, selector in groups.items():
        if axis == 0:
            X_sub = X[selector]
            pred_sub = pred_mask[selector]
            true_sub = true_mask[selector]
        else:
            X_sub = X[:, selector]
            pred_sub = pred_mask[:, selector]
            true_sub = true_mask[:, selector]
        zero_sub = (X_sub == 0)
        y_true = true_sub[zero_sub]
        y_pred = pred_sub[zero_sub]
        if y_true.size == 0:
            continue
        m = _binary_metrics(y_true, y_pred)
        rows.append({
            'group': name,
            'num_positions': int(y_true.size),
            'num_true_dropout': int(y_true.sum()),
            'num_pred_dropout': int(y_pred.sum()),
            'precision': m['precision'],
            'recall': m['recall'],
            'F1': m['F1'],
            'specificity': m['specificity'],
            'balanced_accuracy': m['balanced_accuracy'],
            'selected_ratio': m['selected_ratio'],
        })
    return rows


def _metrics_summary_text(method_name: str, overall: Dict[str, Any], stats: Dict[str, Any]) -> str:
    lines = [
        f'# Stage1 evaluation summary: {method_name}',
        '',
        '## Overall metrics on observed zeros',
    ]
    for key in ['precision', 'recall', 'F1', 'specificity', 'balanced_accuracy', 'AUPRC', 'AUROC', 'selected_ratio']:
        if key in overall:
            lines.append(f'- {key}: {overall[key]}')
    lines.extend([
        '',
        '## Structural statistics',
        f"- pred_per_cell_mean: {stats.get('pred_per_cell_mean')}",
        f"- true_per_cell_mean: {stats.get('true_per_cell_mean')}",
        f"- pred_true_ratio_mean: {stats.get('pred_true_ratio_mean')}",
        f"- pred_selected_ratio_on_zeros: {stats.get('pred_selected_ratio_on_zeros')}",
    ])
    gap = stats.get('pred_true_ratio_mean', float('nan'))
    if isinstance(gap, (float, int)):
        if np.isfinite(gap) and gap > 1.15:
            lines.extend(['', '## Interpretation', '- Clear over-detection bias: predicted dropout count per cell exceeds truth on average.'])
        elif np.isfinite(gap) and gap < 0.85:
            lines.extend(['', '## Interpretation', '- Under-detection bias: predicted dropout count per cell is below truth on average.'])
        else:
            lines.extend(['', '## Interpretation', '- Per-cell predicted dropout count is roughly aligned with truth on average.'])
    return '\n'.join(lines) + '\n'


def run_stage1_evaluation(cfg: Dict[str, Any], dataset, stage1_compare: Dict[str, Any], logger=None) -> Dict[str, Any]:
    eval_cfg = cfg.get('stage1', {}).get('evaluation', {})
    enabled = bool(eval_cfg.get('enabled', True))
    if not enabled:
        return {'enabled': False}

    stage1_out_dir = cfg.get('stage1', {}).get('infer', {}).get('output_dir', 'results/runs/latest/artifacts/stage1')
    eval_dir = os.path.join(stage1_out_dir, 'evaluation')
    fig_dir = os.path.join(eval_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    X = np.asarray(dataset.X)
    zero_region = (X == 0)
    true_mask = _true_mask_from_dataset(dataset)
    cell_type_ids = _cell_type_ids_from_dataset(dataset)

    all_methods_rows: List[Dict[str, Any]] = []
    results: Dict[str, Any] = {'enabled': True, 'evaluation_dir': eval_dir, 'methods': {}}

    for method_name, item in stage1_compare.get('candidates', {}).items():
        mask_path = item.get('mask_path')
        if not mask_path or (not os.path.exists(mask_path)):
            continue
        method_dir = os.path.join(eval_dir, method_name)
        method_fig_dir = os.path.join(method_dir, 'figures')
        os.makedirs(method_fig_dir, exist_ok=True)

        pred_mask, pred_score, meta = _load_sparse_prediction(mask_path)
        if pred_mask.shape != X.shape:
            raise ValueError(f'Stage1 eval shape mismatch for {method_name}: pred={pred_mask.shape}, X={X.shape}')

        mask_stats: Dict[str, Any] = {
            'num_cells': int(pred_mask.shape[0]),
            'num_genes': int(pred_mask.shape[1]),
            'pred_selected_total': int(pred_mask.sum()),
            'num_zero': int(zero_region.sum()),
            'pred_selected_ratio_all': float(pred_mask.mean()),
            'pred_selected_ratio_on_zeros': float(pred_mask[zero_region].mean()) if zero_region.sum() > 0 else 0.0,
            'pred_per_cell_mean': float(pred_mask.sum(axis=1).mean()),
            'pred_per_cell_std': float(pred_mask.sum(axis=1).std()),
            'pred_per_gene_mean': float(pred_mask.sum(axis=0).mean()),
            'pred_per_gene_std': float(pred_mask.sum(axis=0).std()),
        }
        if pred_score is not None:
            score_zero = pred_score[zero_region]
            mask_stats.update({
                'score_zero_mean': float(score_zero.mean()) if score_zero.size > 0 else 0.0,
                'score_zero_median': float(np.median(score_zero)) if score_zero.size > 0 else 0.0,
                'score_zero_p90': float(np.quantile(score_zero, 0.90)) if score_zero.size > 0 else 0.0,
                'score_zero_p95': float(np.quantile(score_zero, 0.95)) if score_zero.size > 0 else 0.0,
                'score_zero_p99': float(np.quantile(score_zero, 0.99)) if score_zero.size > 0 else 0.0,
            })

        overall_metrics: Dict[str, Any] = {}
        threshold_rows: List[Dict[str, Any]] = []
        by_celltype_rows: List[Dict[str, Any]] = []
        by_gene_bin_rows: List[Dict[str, Any]] = []
        by_depth_bin_rows: List[Dict[str, Any]] = []

        if true_mask is not None:
            y_true_zero = true_mask[zero_region].astype(np.uint8)
            y_pred_zero = pred_mask[zero_region].astype(np.uint8)
            overall_metrics = _binary_metrics(y_true_zero, y_pred_zero)
            overall_metrics['scope'] = 'observed_zeros'
            overall_metrics['num_positions'] = int(y_true_zero.size)
            overall_metrics['num_true_dropout'] = int(y_true_zero.sum())
            overall_metrics['num_pred_dropout'] = int(y_pred_zero.sum())

            pred_per_cell = pred_mask.sum(axis=1).astype(np.float64)
            true_per_cell = true_mask.sum(axis=1).astype(np.float64)
            pred_per_gene = pred_mask.sum(axis=0).astype(np.float64)
            true_per_gene = true_mask.sum(axis=0).astype(np.float64)
            ratio_per_cell = pred_per_cell / np.maximum(true_per_cell, EPS)

            mask_stats.update({
                'true_selected_total': int(true_mask.sum()),
                'true_selected_ratio_all': float(true_mask.mean()),
                'true_selected_ratio_on_zeros': float(true_mask[zero_region].mean()) if zero_region.sum() > 0 else 0.0,
                'true_per_cell_mean': float(true_per_cell.mean()),
                'true_per_cell_std': float(true_per_cell.std()),
                'true_per_gene_mean': float(true_per_gene.mean()),
                'true_per_gene_std': float(true_per_gene.std()),
                'pred_true_ratio_mean': float(np.mean(ratio_per_cell)),
                'pred_true_ratio_median': float(np.median(ratio_per_cell)),
                'pred_true_mean_gap': float(pred_per_cell.mean() - true_per_cell.mean()),
            })

            _plot_hist_two(pred_per_cell, true_per_cell, 'Predicted per cell', 'True per cell', 'Per-cell dropout count', 'Number of dropout sites per cell', os.path.join(method_fig_dir, 'per_cell_dropout_count.png'))
            _plot_hist_two(pred_per_gene, true_per_gene, 'Predicted per gene', 'True per gene', 'Per-gene dropout count', 'Number of dropout sites per gene', os.path.join(method_fig_dir, 'per_gene_dropout_count.png'))
            _plot_ratio_hist(ratio_per_cell, os.path.join(method_fig_dir, 'pred_true_ratio_per_cell.png'))

            if pred_score is not None and len(np.unique(y_true_zero)) >= 2:
                y_score_zero = pred_score[zero_region].astype(np.float32)
                overall_metrics['AUPRC'] = _average_precision_score(y_true_zero, y_score_zero)
                overall_metrics['AUROC'] = _roc_auc_score(y_true_zero, y_score_zero)
                threshold_rows = _threshold_scan(y_true_zero, y_score_zero, np.linspace(0.0, 1.0, 21))
                _plot_threshold_scan(threshold_rows, os.path.join(method_fig_dir, 'threshold_scan.png'))
                dropout_scores = y_score_zero[y_true_zero == 1]
                biozero_scores = y_score_zero[y_true_zero == 0]
                _plot_posterior_hist(dropout_scores, biozero_scores, os.path.join(method_fig_dir, 'posterior_hist.png'))

            gene_groups = _build_gene_bins(X)
            by_gene_bin_rows = _stratified_metrics_rows(X, pred_mask, true_mask, gene_groups, axis=1)

            depth_groups = _build_depth_bins(X)
            by_depth_bin_rows = _stratified_metrics_rows(X, pred_mask, true_mask, depth_groups, axis=0)

            if cell_type_ids is not None:
                groups = {str(k): (cell_type_ids == k) for k in np.unique(cell_type_ids)}
                by_celltype_rows = _stratified_metrics_rows(X, pred_mask, true_mask, groups, axis=0)
        else:
            pred_per_cell = pred_mask.sum(axis=1).astype(np.float64)
            pred_per_gene = pred_mask.sum(axis=0).astype(np.float64)
            plt.figure(figsize=(7, 5))
            plt.hist(pred_per_cell, bins=50, alpha=0.85)
            plt.title('Predicted per-cell dropout count')
            plt.xlabel('Number of dropout sites per cell')
            plt.ylabel('Count')
            plt.tight_layout()
            plt.savefig(os.path.join(method_fig_dir, 'per_cell_dropout_count.png'), dpi=150)
            plt.close()

            plt.figure(figsize=(7, 5))
            plt.hist(pred_per_gene, bins=50, alpha=0.85)
            plt.title('Predicted per-gene dropout count')
            plt.xlabel('Number of dropout sites per gene')
            plt.ylabel('Count')
            plt.tight_layout()
            plt.savefig(os.path.join(method_fig_dir, 'per_gene_dropout_count.png'), dpi=150)
            plt.close()

        _save_json(os.path.join(method_dir, 'mask_stats.json'), mask_stats)
        _save_json(os.path.join(method_dir, 'mask_meta.json'), meta)
        if overall_metrics:
            _save_json(os.path.join(method_dir, 'metrics_overall.json'), overall_metrics)
        if threshold_rows:
            _save_csv(os.path.join(method_dir, 'threshold_scan.csv'), threshold_rows,
                      ['threshold', 'precision', 'recall', 'F1', 'specificity', 'balanced_accuracy', 'selected_ratio', 'TP', 'FP', 'FN', 'TN'])
        if by_celltype_rows:
            _save_csv(os.path.join(method_dir, 'metrics_by_celltype.csv'), by_celltype_rows,
                      ['group', 'num_positions', 'num_true_dropout', 'num_pred_dropout', 'precision', 'recall', 'F1', 'specificity', 'balanced_accuracy', 'selected_ratio'])
        if by_gene_bin_rows:
            _save_csv(os.path.join(method_dir, 'metrics_by_gene_bin.csv'), by_gene_bin_rows,
                      ['group', 'num_positions', 'num_true_dropout', 'num_pred_dropout', 'precision', 'recall', 'F1', 'specificity', 'balanced_accuracy', 'selected_ratio'])
        if by_depth_bin_rows:
            _save_csv(os.path.join(method_dir, 'metrics_by_depth_bin.csv'), by_depth_bin_rows,
                      ['group', 'num_positions', 'num_true_dropout', 'num_pred_dropout', 'precision', 'recall', 'F1', 'specificity', 'balanced_accuracy', 'selected_ratio'])

        with open(os.path.join(method_dir, 'summary.md'), 'w', encoding='utf-8') as f:
            f.write(_metrics_summary_text(method_name, overall_metrics, mask_stats))

        row = {
            'method': method_name,
            'selected': int(stage1_compare.get('selected_method') == method_name),
            'mask_path': mask_path,
            'pred_selected_total': mask_stats['pred_selected_total'],
            'pred_selected_ratio_on_zeros': mask_stats['pred_selected_ratio_on_zeros'],
            'pred_per_cell_mean': mask_stats['pred_per_cell_mean'],
        }
        if overall_metrics:
            row.update({
                'precision': overall_metrics.get('precision'),
                'recall': overall_metrics.get('recall'),
                'F1': overall_metrics.get('F1'),
                'AUPRC': overall_metrics.get('AUPRC'),
                'AUROC': overall_metrics.get('AUROC'),
            })
        if 'pred_true_ratio_mean' in mask_stats:
            row['pred_true_ratio_mean'] = mask_stats['pred_true_ratio_mean']
        all_methods_rows.append(row)

        results['methods'][method_name] = {
            'dir': method_dir,
            'metrics_overall': overall_metrics,
            'mask_stats': mask_stats,
            'threshold_scan_csv': os.path.join(method_dir, 'threshold_scan.csv') if threshold_rows else None,
        }

    if all_methods_rows:
        fields = sorted({k for row in all_methods_rows for k in row.keys()})
        _save_csv(os.path.join(eval_dir, 'summary_all_methods.csv'), all_methods_rows, fields)
        _save_json(os.path.join(eval_dir, 'summary_all_methods.json'), {'rows': all_methods_rows})

    results['summary_csv'] = os.path.join(eval_dir, 'summary_all_methods.csv')
    results['summary_json'] = os.path.join(eval_dir, 'summary_all_methods.json')
    if logger:
        logger.info(f'[Stage1][Eval] saved evaluation artifacts to {eval_dir}')
    return results
