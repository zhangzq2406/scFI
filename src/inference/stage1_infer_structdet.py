from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.stats import rankdata

EPS = 1e-8


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _bh_fdr_cutoff(pvals: np.ndarray, alpha: float) -> Tuple[Optional[float], np.ndarray]:
    p = np.asarray(pvals, dtype=np.float64)
    m = int(p.size)
    if m == 0:
        return None, np.zeros((0,), dtype=bool)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    order = np.argsort(p)
    p_sorted = p[order]
    thresh = alpha * (np.arange(1, m + 1, dtype=np.float64) / m)
    ok = p_sorted <= thresh
    if not np.any(ok):
        return None, np.zeros((m,), dtype=bool)
    kmax = int(np.max(np.where(ok)[0]))
    p_cutoff = float(p_sorted[kmax])
    reject = p <= p_cutoff
    return p_cutoff, reject


def _robust_center_scale_vector(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = max(1.4826 * mad, eps)
    return ((x - med) / scale).astype(np.float32)


def _robust_unit_scale_vector(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo = float(np.quantile(x, 0.05))
    hi = float(np.quantile(x, 0.95))
    if hi <= lo + eps:
        hi = lo + 1.0
    out = (x - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _log1p_libnorm(X: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    lib = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    Xn = X / lib * float(target_sum)
    return np.log1p(Xn).astype(np.float32)


def _compute_pca_embedding(X_log: np.ndarray, n_components: int) -> np.ndarray:
    X = np.asarray(X_log, dtype=np.float32)
    n, g = X.shape
    q = int(max(2, min(n_components, n - 1, g)))
    Xc = X - X.mean(axis=0, keepdims=True)
    try:
        from sklearn.decomposition import PCA
        emb = PCA(n_components=q, svd_solver='randomized', random_state=0).fit_transform(Xc)
        return np.asarray(emb, dtype=np.float32)
    except Exception:
        u, s, _ = np.linalg.svd(Xc, full_matrices=False)
        return (u[:, :q] * s[:q]).astype(np.float32)


def _build_knn(emb: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    emb = np.asarray(emb, dtype=np.float32)
    n = emb.shape[0]
    k_eff = int(max(1, min(k, n - 1)))
    try:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric='euclidean')
        nn.fit(emb)
        d, idx = nn.kneighbors(emb, return_distance=True)
        return idx[:, 1:].astype(np.int64), d[:, 1:].astype(np.float32)
    except Exception:
        idx = np.zeros((n, k_eff), dtype=np.int64)
        dist = np.zeros((n, k_eff), dtype=np.float32)
        for i in range(n):
            d2 = ((emb[i:i+1] - emb) ** 2).sum(axis=1)
            d2[i] = np.inf
            part = np.argpartition(d2, kth=k_eff)[:k_eff]
            order = np.argsort(d2[part])
            idx[i] = part[order]
            dist[i] = np.sqrt(d2[idx[i]]).astype(np.float32)
        return idx, dist


def _infer_cluster_ids(emb: np.ndarray, cell_type_ids: Optional[np.ndarray], n_clusters: int) -> np.ndarray:
    n = emb.shape[0]
    if cell_type_ids is not None:
        arr = np.asarray(cell_type_ids, dtype=np.int64)
        if arr.ndim == 1 and arr.shape[0] == n:
            return arr
    k = int(max(2, min(n_clusters, max(2, n // 20))))
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=k, n_init=10, random_state=0)
        return km.fit_predict(emb).astype(np.int64)
    except Exception:
        first = emb[:, 0]
        bins = np.quantile(first, np.linspace(0.0, 1.0, k + 1))
        bins[0] -= 1e-6; bins[-1] += 1e-6
        return np.clip(np.digitize(first, bins[1:-1], right=True), 0, k - 1).astype(np.int64)


def _compute_cluster_gene_stats(X_float: np.ndarray, X_log: np.ndarray, cluster_ids: np.ndarray) -> Dict[str, np.ndarray]:
    n_clusters = int(np.max(cluster_ids)) + 1 if cluster_ids.size > 0 else 1
    g = X_float.shape[1]
    detect = np.zeros((n_clusters, g), dtype=np.float32)
    nz_mean = np.zeros((n_clusters, g), dtype=np.float32)
    log_std = np.zeros((n_clusters, g), dtype=np.float32)
    for c in range(n_clusters):
        rows = np.where(cluster_ids == c)[0]
        if rows.size == 0:
            continue
        Xc = X_float[rows]
        Xcl = X_log[rows]
        nz = (Xc > 0)
        detect[c] = nz.mean(axis=0).astype(np.float32)
        denom = np.maximum(nz.sum(axis=0).astype(np.float32), 1.0)
        nz_mean[c] = Xc.sum(axis=0).astype(np.float32) / denom
        log_std[c] = Xcl.std(axis=0).astype(np.float32)
    return {'cluster_detect': detect, 'cluster_nz_mean': nz_mean, 'cluster_log_std': log_std}


def _score_structural_dropout(X: np.ndarray, *, cell_type_ids: Optional[np.ndarray] = None, knn_k: int = 30, pca_dim: int = 30, same_celltype_only: bool = False, cluster_count: int = 12, min_local_support: float = 0.02, min_gene_detectability: float = 0.005, support_weight: float = 0.30, local_cluster_support_weight: float = 0.20, expr_weight: float = 0.18, gene_weight: float = 0.12, cluster_prior_weight: float = 0.22, depth_weight: float = 0.08, dispersion_weight: float = 0.10, celltype_weight: float = 0.08, score_bias: float = 0.0, score_temperature: float = 1.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    X = np.asarray(X)
    X_float = X.astype(np.float32, copy=False)
    X_log = _log1p_libnorm(X_float)
    emb = _compute_pca_embedding(X_log, n_components=pca_dim)
    cluster_ids = _infer_cluster_ids(emb, cell_type_ids, n_clusters=cluster_count)
    knn_idx, knn_dist = _build_knn(emb, k=knn_k)
    if same_celltype_only and cell_type_ids is not None:
        cts = np.asarray(cell_type_ids, dtype=np.int64)
        for i in range(X.shape[0]):
            keep = (cts[knn_idx[i]] == cts[i])
            if np.any(keep):
                order = np.argsort(~keep)
                knn_idx[i] = knn_idx[i][order]
                knn_dist[i] = knn_dist[i][order]
    tau = max(float(np.median(knn_dist[knn_dist > 0])) if np.any(knn_dist > 0) else 1.0, 1e-6)
    weights = np.exp(-(knn_dist ** 2) / (tau ** 2)).astype(np.float32)
    weights_sum = np.maximum(weights.sum(axis=1, keepdims=True), EPS)
    gene_detect = (X_float > 0).mean(axis=0).astype(np.float32)
    gene_detect_score = _robust_unit_scale_vector(gene_detect)
    depth_score = _robust_unit_scale_vector(np.log1p(X_float.sum(axis=1).astype(np.float32)))
    ct_support_full = None
    if cell_type_ids is not None:
        cts = np.asarray(cell_type_ids, dtype=np.int64)
        ct_support_full = np.zeros_like(X_float, dtype=np.float32)
        for ct in np.unique(cts):
            rows = np.where(cts == ct)[0]
            ct_support_full[rows] = (X_float[rows] > 0).mean(axis=0, keepdims=True).astype(np.float32)
    cs = _compute_cluster_gene_stats(X_float, X_log, cluster_ids)
    cluster_detect, cluster_nz_mean, cluster_log_std = cs['cluster_detect'], cs['cluster_nz_mean'], cs['cluster_log_std']
    dense_score = np.zeros_like(X_float, dtype=np.float32)
    zero_mask = (X == 0)
    raw_list=[]; rr_list=[]; cc_list=[]
    for i in range(X.shape[0]):
        neigh = knn_idx[i]
        w = weights[i][:, None]
        Xn = X_float[neigh]
        support = ((Xn > 0).astype(np.float32) * w).sum(axis=0) / weights_sum[i, 0]
        expr_strength = np.log1p((Xn * w).sum(axis=0) / weights_sum[i, 0])
        local_disp = _robust_unit_scale_vector(X_log[neigh].var(axis=0).astype(np.float32))
        same_cluster = (cluster_ids[neigh] == cluster_ids[i])
        if np.any(same_cluster):
            wc = weights[i][same_cluster][:, None]
            Xc = X_float[neigh[same_cluster]]
            cluster_support_local = ((Xc > 0).astype(np.float32) * wc).sum(axis=0) / max(float(wc.sum()), EPS)
        else:
            cluster_support_local = support
        c = int(cluster_ids[i])
        cluster_prior = cluster_detect[c] * _robust_unit_scale_vector(np.log1p(cluster_nz_mean[c])) * (1.0 - _robust_unit_scale_vector(cluster_log_std[c]))
        expr_score = _robust_unit_scale_vector(expr_strength)
        ct_support = ct_support_full[i] if ct_support_full is not None else np.zeros((X.shape[1],), dtype=np.float32)
        zero_pos = np.where(zero_mask[i])[0]
        if zero_pos.size == 0:
            continue
        gate = ((support[zero_pos] >= float(min_local_support)) | (cluster_detect[c][zero_pos] >= max(float(min_gene_detectability), 0.05)) | (ct_support[zero_pos] >= 0.10)) & (gene_detect[zero_pos] >= float(min_gene_detectability))
        z = zero_pos[gate]
        if z.size == 0:
            continue
        raw = (float(support_weight) * support[z] + float(local_cluster_support_weight) * cluster_support_local[z] + float(expr_weight) * expr_score[z] + float(gene_weight) * gene_detect_score[z] + float(cluster_prior_weight) * cluster_prior[z] + float(depth_weight) * depth_score[i] + float(celltype_weight) * ct_support[z] - float(dispersion_weight) * local_disp[z]).astype(np.float32)
        raw_list.append(raw); rr_list.append(np.full(z.shape, i, dtype=np.int64)); cc_list.append(z.astype(np.int64))
    if raw_list:
        raw_all = np.concatenate(raw_list).astype(np.float32)
        rr = np.concatenate(rr_list); cc = np.concatenate(cc_list)
        raw_cs = _robust_center_scale_vector(raw_all)
        rank = ((rankdata(raw_cs, method='average') - 0.5) / max(float(raw_cs.size), 1.0)).astype(np.float32)
        blended = 0.65 * _sigmoid((raw_cs - float(score_bias)) / max(float(score_temperature), 1e-4)) + 0.35 * rank
        dense_score[rr, cc] = np.clip(blended, 0.0, 1.0).astype(np.float32)
        candidate_count = int(rr.size)
    else:
        candidate_count = 0
    score_zero = dense_score[zero_mask]
    stats = {'struct_knn_k': int(min(knn_k, max(1, X.shape[0]-1))), 'struct_pca_dim': int(min(max(2, pca_dim), max(2, min(X.shape[0]-1, X.shape[1])))), 'struct_cluster_count': int(np.max(cluster_ids)+1) if cluster_ids.size>0 else 0, 'struct_tau': float(tau), 'struct_zero_count': int(zero_mask.sum()), 'struct_candidate_count': int(candidate_count), 'struct_candidate_over_zero': float(candidate_count/max(int(zero_mask.sum()),1)), 'struct_score_mean_over_zero': float(score_zero.mean()) if score_zero.size>0 else 0.0, 'struct_score_p50_over_zero': float(np.quantile(score_zero,0.50)) if score_zero.size>0 else 0.0, 'struct_score_p90_over_zero': float(np.quantile(score_zero,0.90)) if score_zero.size>0 else 0.0, 'struct_score_p95_over_zero': float(np.quantile(score_zero,0.95)) if score_zero.size>0 else 0.0, 'struct_score_p99_over_zero': float(np.quantile(score_zero,0.99)) if score_zero.size>0 else 0.0, 'struct_gene_detect_mean': float(gene_detect.mean()), 'struct_depth_mean': float(depth_score.mean()), 'struct_same_celltype_only': bool(same_celltype_only)}
    return dense_score, stats


def _dense_to_sparse_mask(dense_score: np.ndarray, X: np.ndarray, *, mask_mode: str, threshold: float, topk_per_cell: int, q_per_cell: float, fdr_alpha: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    X = np.asarray(X); dense = np.asarray(dense_score, dtype=np.float32); zero_mask = (X==0); mask_mode = str(mask_mode).lower();
    mask_mode_alias = {'topk_per_cell': 'topk', 'q_per_cell': 'quantile_per_cell', 'quantile': 'quantile_per_cell', 'fdr': 'fdr_bh', 'bh_fdr': 'fdr_bh'}
    mask_mode = mask_mode_alias.get(mask_mode, mask_mode)
    thr = float(threshold); topk = int(topk_per_cell); q = float(np.clip(q_per_cell, 0.0, 1.0)); fdr_alpha = float(np.clip(fdr_alpha, 0.0, 1.0))
    mask = np.zeros_like(zero_mask, dtype=bool); fdr_p_cutoff=None
    if mask_mode == 'threshold':
        mask = zero_mask & (dense >= thr)
    elif mask_mode == 'topk':
        if topk <= 0:
            raise ValueError('mask_mode=topk but topk_per_cell <= 0')
        for i in range(X.shape[0]):
            zpos = np.where(zero_mask[i])[0]
            if zpos.size == 0: continue
            scores = dense[i, zpos]
            k = min(topk, int(scores.size))
            if k <= 0: continue
            sel = np.argpartition(scores, -k)[-k:]
            mask[i, zpos[sel]] = True
    elif mask_mode == 'quantile_per_cell':
        for i in range(X.shape[0]):
            zpos = np.where(zero_mask[i])[0]
            if zpos.size == 0: continue
            scores = dense[i, zpos]; keep = scores >= thr
            if keep.sum() == 0: continue
            zkeep = zpos[keep]; scores_keep = scores[keep]
            k = int(np.ceil(q * float(scores_keep.size)))
            if topk > 0: k = min(k, topk)
            k = min(k, int(scores_keep.size))
            if k <= 0: continue
            sel = np.argpartition(scores_keep, -k)[-k:]
            mask[i, zkeep[sel]] = True
    elif mask_mode == 'fdr_bh':
        p_cut, reject = _bh_fdr_cutoff(1.0 - np.clip(dense[zero_mask].astype(np.float64), 0.0, 1.0), alpha=fdr_alpha); fdr_p_cutoff = p_cut
        if reject.size > 0:
            rr, cc = np.where(zero_mask); mask[rr[reject], cc[reject]] = True
    else:
        raise ValueError(f'Unknown mask_mode: {mask_mode}')
    cells, genes = np.where(mask); posts = dense[cells, genes].astype(np.float32) if cells.size > 0 else np.zeros((0,), dtype=np.float32)
    stats = {'selected': int(cells.size), 'selected_ratio': float(mask.mean()), 'selected_over_zero': float(cells.size / max(int(zero_mask.sum()), 1)), 'score_mean_selected': float(posts.mean()) if posts.size > 0 else 0.0, 'fdr_p_cutoff': -1.0 if fdr_p_cutoff is None else float(fdr_p_cutoff)}
    return cells.astype(np.int64), genes.astype(np.int64), posts, stats


def infer_structural_dropout_mask(dataset, cfg_stage1: dict, logger=None) -> Dict[str, Any]:
    infer_cfg = cfg_stage1.get('infer', {}); out_dir = infer_cfg.get('output_dir', 'results/experiments/predictions/stage1'); os.makedirs(out_dir, exist_ok=True)
    X = np.asarray(dataset.X); cell_type_ids = getattr(dataset, 'cell_type_ids', None)
    dense_score, struct_stats = _score_structural_dropout(X, cell_type_ids=cell_type_ids, knn_k=int(infer_cfg.get('struct_knn_k',30)), pca_dim=int(infer_cfg.get('struct_pca_dim',30)), same_celltype_only=bool(infer_cfg.get('struct_same_celltype_only',False)), cluster_count=int(infer_cfg.get('struct_cluster_count',12)), min_local_support=float(infer_cfg.get('struct_min_local_support',0.02)), min_gene_detectability=float(infer_cfg.get('struct_min_gene_detectability',0.005)), support_weight=float(infer_cfg.get('struct_support_weight',0.30)), local_cluster_support_weight=float(infer_cfg.get('struct_local_cluster_support_weight',0.20)), expr_weight=float(infer_cfg.get('struct_expr_weight',0.18)), gene_weight=float(infer_cfg.get('struct_gene_weight',0.12)), cluster_prior_weight=float(infer_cfg.get('struct_cluster_prior_weight',0.22)), depth_weight=float(infer_cfg.get('struct_depth_weight',0.08)), dispersion_weight=float(infer_cfg.get('struct_dispersion_weight',0.10)), celltype_weight=float(infer_cfg.get('struct_celltype_weight',0.08)), score_bias=float(infer_cfg.get('struct_score_bias',0.0)), score_temperature=float(infer_cfg.get('struct_score_temperature',1.0)))
    cells, genes, posts, mask_stats = _dense_to_sparse_mask(dense_score, X, mask_mode=str(infer_cfg.get('mask_mode','threshold')), threshold=float(infer_cfg.get('threshold',0.20)), topk_per_cell=int(infer_cfg.get('topk_per_cell',0)), q_per_cell=float(infer_cfg.get('q_per_cell',0.5)), fdr_alpha=float(infer_cfg.get('fdr_alpha',0.2)))
    N,G = X.shape; stats = {**struct_stats, **mask_stats}; stats_no_dup = dict(stats); stats_no_dup.pop('fdr_p_cutoff', None)
    mask_path = os.path.join(out_dir, 'dropout_mask_sparse_structdet.npz')
    np.savez_compressed(mask_path, cell=cells, gene=genes, posterior=posts, N=int(N), G=int(G), mode='scope_structure_mixture_hybrid', thr=float(infer_cfg.get('threshold',0.20)), topk=int(infer_cfg.get('topk_per_cell',0)), q=float(infer_cfg.get('q_per_cell',0.5)), fdr_alpha=float(infer_cfg.get('fdr_alpha',0.2)), fdr_p_cutoff=float(stats.get('fdr_p_cutoff',-1.0)), **stats_no_dup)
    dense_path = os.path.join(out_dir, 'dropout_posterior_dense_structdet.npy') if bool(infer_cfg.get('save_dense_posterior', True)) else None
    if dense_path is not None: np.save(dense_path, dense_score.astype(np.float32))
    if logger: logger.info('[Stage1][StructDet] ' + f"selected={stats['selected']} zero_count={stats['struct_zero_count']} selected_over_zero={stats['selected_over_zero']:.6f} score_p50={stats['struct_score_p50_over_zero']:.6f} score_p95={stats['struct_score_p95_over_zero']:.6f}")
    return {'mask_path': mask_path, 'dense_posterior_path': dense_path, 'stage1_method': 'scope_structure_mixture_hybrid', 'stage1_stats': stats}
