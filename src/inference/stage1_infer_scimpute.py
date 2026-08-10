from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import newton
from scipy.special import digamma, polygamma
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

EPS = 1e-8
POINT = np.log10(1.01)


def _libnorm_log10(X: np.ndarray, scale: float = 1e6) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    lib = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    Xn = X / lib * float(scale)
    return np.log10(Xn + 1.01)


def _select_pca_dims(X: np.ndarray, min_var: float = 0.40, min_dim: int = 3, max_dim: int = 50) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    n, g = Xc.shape
    q = max(2, min(max_dim, n - 1, g))
    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=q, svd_solver='randomized', random_state=0)
        emb = pca.fit_transform(Xc)
        ratio = np.cumsum(pca.explained_variance_ratio_)
        npc = int(np.searchsorted(ratio, min_var, side='left') + 1) if ratio.size > 0 else min_dim
        npc = max(min_dim, min(npc, emb.shape[1]))
        return np.asarray(emb[:, :npc], dtype=np.float32)
    except Exception:
        u, s, _ = np.linalg.svd(Xc, full_matrices=False)
        emb = u[:, :q] * s[:q]
        return np.asarray(emb[:, :max(min_dim, min(q, emb.shape[1]))], dtype=np.float32)


def _infer_clusters(X_log: np.ndarray, kcluster: int, cell_type_ids: Optional[np.ndarray]) -> np.ndarray:
    n = X_log.shape[0]
    if cell_type_ids is not None:
        arr = np.asarray(cell_type_ids, dtype=np.int64)
        if arr.ndim == 1 and arr.shape[0] == n:
            return arr
    emb = _select_pca_dims(X_log)
    try:
        from sklearn.cluster import SpectralClustering
        k = int(max(1, min(kcluster, n - 1)))
        if k <= 1:
            return np.zeros(n, dtype=np.int64)
        sc = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', assign_labels='kmeans', random_state=0)
        return sc.fit_predict(emb).astype(np.int64)
    except Exception:
        from sklearn.cluster import KMeans
        k = int(max(1, min(kcluster, n - 1)))
        if k <= 1:
            return np.zeros(n, dtype=np.int64)
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb).astype(np.int64)


def _update_gamma_params(x: np.ndarray, wt: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    wt = np.asarray(wt, dtype=np.float64)
    tp_s = float(np.sum(wt))
    if tp_s <= EPS:
        return 0.5, 1.0
    tp_t = float(np.sum(wt * x))
    if tp_t <= EPS:
        return 0.5, 1.0
    x_safe = np.maximum(x, POINT)
    tp_u = float(np.sum(wt * np.log(np.maximum(x_safe, 1e-12))))
    tp_v = -tp_u / tp_s - np.log(tp_s / tp_t)
    if not np.isfinite(tp_v) or tp_v <= 0:
        alpha = 20.0
    else:
        alpha0 = (3 - tp_v + np.sqrt((tp_v - 3) ** 2 + 24 * tp_v)) / (12 * tp_v)
        alpha0 = float(np.clip(alpha0, 1e-3, 20.0))
        if alpha0 >= 20:
            alpha = 20.0
        else:
            def f(a: float) -> float:
                return np.log(a) - digamma(a) - tp_v
            def fp(a: float) -> float:
                return 1.0 / max(a, 1e-8) - polygamma(1, max(a, 1e-8))
            try:
                alpha = float(newton(f, alpha0, fprime=fp, tol=1e-6, maxiter=100))
            except Exception:
                alpha = alpha0
            alpha = float(np.clip(alpha, 1e-3, 20.0))
    beta = float((tp_s / tp_t) * alpha)
    beta = float(max(beta, 1e-6))
    return alpha, beta


def _fit_gamma_normal_mixture(x: np.ndarray, point: float = POINT, max_iter: int = 100, tol: float = 5e-1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.size == 0:
        return np.array([np.nan] * 5, dtype=np.float64)
    rate = max(float(np.mean(np.isclose(x, point))), 0.01)
    x_rm = x[x > point]
    mu = float(np.mean(x_rm)) if x_rm.size > 0 else float(np.mean(x))
    sigma = float(np.std(x_rm)) if x_rm.size > 1 else float(np.std(x))
    sigma = max(sigma, 1e-3)
    pars = np.array([rate, 0.5, 1.0, mu, sigma], dtype=np.float64)
    prev = 0.0
    for _ in range(max_iter):
        p1 = pars[0] * gamma_dist.pdf(np.maximum(x, point), a=max(pars[1], 1e-3), scale=1.0 / max(pars[2], 1e-6))
        p2 = (1.0 - pars[0]) * norm.pdf(x, loc=pars[3], scale=max(pars[4], 1e-3))
        denom = p1 + p2 + EPS
        wt1 = p1 / denom
        wt2 = 1.0 - wt1
        pars[0] = float(np.clip(np.mean(wt1), 1e-4, 1 - 1e-4))
        s2 = np.sum(wt2)
        if s2 > EPS:
            pars[3] = float(np.sum(wt2 * x) / s2)
            var = float(np.sum(wt2 * (x - pars[3]) ** 2) / s2)
            pars[4] = max(np.sqrt(max(var, 1e-8)), 1e-3)
        pars[1], pars[2] = _update_gamma_params(np.maximum(x, point), wt1)
        p_mix = np.clip(pars[0] * gamma_dist.pdf(np.maximum(x, point), a=max(pars[1], 1e-3), scale=1.0 / max(pars[2], 1e-6)) + (1.0 - pars[0]) * norm.pdf(x, loc=pars[3], scale=max(pars[4], 1e-3)), 1e-300, None)
        ll = float(np.sum(np.log10(p_mix)))
        if (ll - prev) ** 2 <= tol:
            break
        prev = ll
    return pars.astype(np.float64)


def _dropout_posterior(x: np.ndarray, pars: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(pars)):
        return np.zeros_like(x, dtype=np.float32)
    lam, alpha, beta, mu, sigma = [float(v) for v in pars]
    p1 = lam * gamma_dist.pdf(np.maximum(x, POINT), a=max(alpha, 1e-3), scale=1.0 / max(beta, 1e-6))
    p2 = (1.0 - lam) * norm.pdf(x, loc=mu, scale=max(sigma, 1e-3))
    out = p1 / (p1 + p2 + EPS)
    out = np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return out.astype(np.float32)


def infer_scimpute_dropout_mask(dataset, cfg_stage1: dict, logger=None) -> Dict[str, Any]:
    infer_cfg = cfg_stage1.get('infer', {})
    out_dir = infer_cfg.get('output_dir', 'results/experiments/predictions/stage1')
    os.makedirs(out_dir, exist_ok=True)

    X = np.asarray(dataset.X)
    if X.ndim != 2:
        raise ValueError(f'dataset.X must be 2D, got {X.shape}')
    N, G = X.shape
    X_log = _libnorm_log10(X)

    cell_type_ids = getattr(dataset, 'cell_type_ids', None)
    kcluster = int(infer_cfg.get('scimpute_kcluster', max(1, min(10, N // 50 if N >= 50 else 1))))
    drop_thre = float(infer_cfg.get('scimpute_threshold', infer_cfg.get('threshold', 0.5)))
    save_dense = bool(infer_cfg.get('save_dense_posterior', True))
    min_cells = int(infer_cfg.get('scimpute_min_cells_per_cluster', 2))
    min_gene_nonpoint = int(infer_cfg.get('scimpute_min_gene_nonpoint', 2))

    clusters = _infer_clusters(X_log, kcluster=kcluster, cell_type_ids=cell_type_ids)
    uniq = np.unique(clusters)
    dense = np.zeros((N, G), dtype=np.float32)
    n_fit_genes = 0
    skipped_small = 0

    for c in uniq:
        rows = np.where(clusters == c)[0]
        if rows.size < min_cells:
            skipped_small += 1
            continue
        Xc = X_log[rows].T  # G x n_cells_cluster
        for g in range(G):
            xg = Xc[g]
            nonpoint = int(np.sum(xg > POINT))
            if nonpoint < min_gene_nonpoint:
                continue
            try:
                pars = _fit_gamma_normal_mixture(xg)
            except Exception:
                continue
            post = _dropout_posterior(xg, pars)
            zero_mask = (X[rows, g] == 0)
            if np.any(zero_mask):
                dense[rows[zero_mask], g] = post[zero_mask]
            n_fit_genes += 1

    mask_bool = (X == 0) & (dense >= drop_thre)
    cells, genes = np.where(mask_bool)
    posts = dense[cells, genes].astype(np.float32) if cells.size > 0 else np.zeros((0,), dtype=np.float32)

    mask_path = os.path.join(out_dir, 'dropout_mask_sparse_scimpute.npz')
    np.savez_compressed(
        mask_path,
        cell=cells.astype(np.int64),
        gene=genes.astype(np.int64),
        posterior=posts,
        N=int(N),
        G=int(G),
        mode='scimpute_gamma_normal',
        threshold=float(drop_thre),
        n_clusters=int(len(uniq)),
        used_celltype_labels=bool(cell_type_ids is not None),
        fitted_gene_cluster_pairs=int(n_fit_genes),
        skipped_small_clusters=int(skipped_small),
    )

    dense_path = None
    if save_dense:
        dense_path = os.path.join(out_dir, 'dropout_posterior_dense_scimpute.npy')
        np.save(dense_path, dense)

    stats = {
        'scimpute_threshold': float(drop_thre),
        'scimpute_n_clusters': int(len(uniq)),
        'scimpute_used_celltype_labels': bool(cell_type_ids is not None),
        'scimpute_fitted_gene_cluster_pairs': int(n_fit_genes),
        'scimpute_skipped_small_clusters': int(skipped_small),
        'scimpute_selected': int(mask_bool.sum()),
        'scimpute_selected_ratio_all': float(mask_bool.mean()),
        'scimpute_selected_ratio_on_zeros': float(mask_bool[X == 0].mean()) if np.any(X == 0) else 0.0,
        'scimpute_posterior_mean_zero': float(dense[X == 0].mean()) if np.any(X == 0) else 0.0,
        'scimpute_posterior_p95_zero': float(np.quantile(dense[X == 0], 0.95)) if np.any(X == 0) else 0.0,
    }
    if logger:
        logger.info('[Stage1][scImpute] '
                    f"clusters={stats['scimpute_n_clusters']} used_celltypes={stats['scimpute_used_celltype_labels']} "
                    f"selected={stats['scimpute_selected']} ratio_zero={stats['scimpute_selected_ratio_on_zeros']:.6f}")

    return {
        'mask_path': mask_path,
        'dense_posterior_path': dense_path,
        'stage1_method': 'scimpute_gamma_normal_detector',
        'stage1_stats': stats,
    }
