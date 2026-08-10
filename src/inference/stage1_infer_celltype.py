from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np


def _safe_quantile(x: np.ndarray, q: float, default: float = 0.0) -> float:
    x = np.asarray(x)
    if x.size == 0:
        return float(default)
    return float(np.quantile(x, q))


def _build_celltype_dropout_mask(
    X: np.ndarray,
    cell_type_ids: np.ndarray,
    *,
    min_cells_per_type: int = 2,
    min_nonzero_count: int = 1,
    min_nonzero_frac: float = 0.10,
    min_gene_nonzero_median: float = 1.0,
    require_support_ge_cell_median: bool = False,
    score_power: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    More conservative rule-based dropout detection within each cell type.

    A zero x[n, g] is considered a dropout candidate only when the same gene has
    sufficiently strong support inside that cell type, which helps reduce cases
    where genuine biological zeros are incorrectly marked as dropout.

    Support criteria for gene g inside cell type c:
    - count_nonzero(c, g) >= min_nonzero_count
    - frac_nonzero(c, g) >= min_nonzero_frac
    - median_nonzero_expr(c, g) >= min_gene_nonzero_median
    - optional: median_nonzero_expr(c, g) >= median_of_gene_medians_within_type(c)

    Returns
    -------
    mask_bool : (N, G) bool
        Predicted dropout sites.
    dense_score : (N, G) float32
        Continuous support score on zero positions in [0, 1].
    stats : dict
        Summary statistics.
    """
    X = np.asarray(X)
    cell_type_ids = np.asarray(cell_type_ids, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got {X.shape}")
    if cell_type_ids.ndim != 1 or cell_type_ids.shape[0] != X.shape[0]:
        raise ValueError("cell_type_ids shape mismatch with X")

    N, G = X.shape
    mask = np.zeros((N, G), dtype=bool)
    dense_score = np.zeros((N, G), dtype=np.float32)

    uniq_types = np.unique(cell_type_ids)
    skipped_small = 0
    total_types = int(uniq_types.size)
    genes_passing_support = 0

    for ct in uniq_types:
        rows = np.where(cell_type_ids == ct)[0]
        n_ct = int(rows.size)
        if n_ct < int(min_cells_per_type):
            skipped_small += 1
            continue

        X_ct = X[rows]
        zero_pos = (X_ct == 0)
        nonzero_count = (X_ct > 0).sum(axis=0).astype(np.int64)
        nonzero_frac = nonzero_count / max(n_ct, 1)

        gene_nonzero_median = np.zeros(G, dtype=np.float32)
        for g in range(G):
            nz = X_ct[:, g][X_ct[:, g] > 0]
            if nz.size > 0:
                gene_nonzero_median[g] = float(np.median(nz))

        has_support = (
            (nonzero_count >= int(min_nonzero_count))
            & (nonzero_frac >= float(min_nonzero_frac))
            & (gene_nonzero_median >= float(min_gene_nonzero_median))
        )

        if require_support_ge_cell_median:
            support_floor = _safe_quantile(gene_nonzero_median[gene_nonzero_median > 0], 0.5, default=0.0)
            has_support = has_support & (gene_nonzero_median >= support_floor)
        else:
            support_floor = 0.0

        genes_passing_support += int(has_support.sum())

        if has_support.any():
            frac_score = np.clip((nonzero_frac - float(min_nonzero_frac)) / max(1.0 - float(min_nonzero_frac), 1e-8), 0.0, 1.0)
            med_base = np.maximum(gene_nonzero_median, 0.0)
            med_scale = med_base.max() if med_base.max() > 0 else 1.0
            med_score = np.clip(med_base / med_scale, 0.0, 1.0)
            score_gene = np.sqrt(frac_score * med_score)
            if score_power != 1.0:
                score_gene = np.power(score_gene, score_power)
            score_gene = np.where(has_support, score_gene, 0.0).astype(np.float32)

            mask_ct = zero_pos & has_support[None, :]
            dense_score_ct = zero_pos.astype(np.float32) * score_gene[None, :]
            mask[rows] = mask_ct
            dense_score[rows] = dense_score_ct

    zero_count = int((X == 0).sum())
    selected = int(mask.sum())
    stats = {
        'rule_total_cell_types': total_types,
        'rule_skipped_small_cell_types': int(skipped_small),
        'rule_min_cells_per_type': int(min_cells_per_type),
        'rule_min_nonzero_count': int(min_nonzero_count),
        'rule_min_nonzero_frac': float(min_nonzero_frac),
        'rule_min_gene_nonzero_median': float(min_gene_nonzero_median),
        'rule_require_support_ge_cell_median': bool(require_support_ge_cell_median),
        'rule_support_score_power': float(score_power),
        'rule_genes_passing_support_total': int(genes_passing_support),
        'rule_selected': selected,
        'rule_selected_ratio': float(selected / max(mask.size, 1)),
        'rule_zero_count': zero_count,
        'rule_selected_over_zero': float(selected / max(zero_count, 1)),
        'rule_score_mean_on_selected': float(dense_score[mask].mean()) if selected > 0 else 0.0,
    }
    return mask, dense_score, stats


def infer_celltype_dropout_mask(dataset, cfg_stage1: dict, logger=None) -> Dict[str, Any]:
    infer_cfg = cfg_stage1.get('infer', {})
    out_dir = infer_cfg.get('output_dir', 'results/experiments/predictions/stage1')
    os.makedirs(out_dir, exist_ok=True)

    if not hasattr(dataset, 'X'):
        raise ValueError('Cell-type rule inference requires dataset.X')
    X = np.asarray(dataset.X)
    cell_type_ids: Optional[np.ndarray] = getattr(dataset, 'cell_type_ids', None)
    if cell_type_ids is None:
        raise ValueError('Cell-type rule inference requires dataset.cell_type_ids, but it is None.')

    min_cells_per_type = int(infer_cfg.get('celltype_min_cells_per_type', 2))
    min_nonzero_count = int(infer_cfg.get('celltype_min_nonzero_count', 1))
    min_nonzero_frac = float(infer_cfg.get('celltype_min_nonzero_frac', 0.10))
    min_gene_nonzero_median = float(infer_cfg.get('celltype_min_gene_nonzero_median', 1.0))
    require_support_ge_cell_median = bool(infer_cfg.get('celltype_require_support_ge_cell_median', False))
    score_power = float(infer_cfg.get('celltype_support_score_power', 1.0))
    save_dense = bool(infer_cfg.get('save_dense_posterior', True))

    mask_bool, dense_score, stats = _build_celltype_dropout_mask(
        X,
        cell_type_ids,
        min_cells_per_type=min_cells_per_type,
        min_nonzero_count=min_nonzero_count,
        min_nonzero_frac=min_nonzero_frac,
        min_gene_nonzero_median=min_gene_nonzero_median,
        require_support_ge_cell_median=require_support_ge_cell_median,
        score_power=score_power,
    )

    cells, genes = np.where(mask_bool)
    posts = dense_score[cells, genes].astype(np.float32) if cells.size > 0 else np.zeros((0,), dtype=np.float32)
    N, G = X.shape

    mask_path = os.path.join(out_dir, 'dropout_mask_sparse_celltype_rule.npz')
    np.savez_compressed(
        mask_path,
        cell=cells.astype(np.int64),
        gene=genes.astype(np.int64),
        posterior=posts,
        N=int(N),
        G=int(G),
        mode='celltype_nonzero_support_conservative',
        thr=-1.0,
        topk=-1,
        q=-1.0,
        fdr_alpha=-1.0,
        fdr_p_cutoff=-1.0,
        **stats,
    )

    dense_path = None
    if save_dense:
        dense_path = os.path.join(out_dir, 'dropout_posterior_dense_celltype_rule.npy')
        np.save(dense_path, dense_score.astype(np.float32))

    if logger:
        logger.info(
            '[Stage1][CellTypeRule] '
            f"cell_types={stats['rule_total_cell_types']} skipped_small={stats['rule_skipped_small_cell_types']} "
            f"selected={stats['rule_selected']} zero_count={stats['rule_zero_count']} "
            f"ratio={stats['rule_selected_ratio']:.6f}"
        )

    return {
        'mask_path': mask_path,
        'dense_posterior_path': dense_path,
        'stage1_method': 'celltype_nonzero_support_conservative',
        'stage1_stats': stats,
    }
