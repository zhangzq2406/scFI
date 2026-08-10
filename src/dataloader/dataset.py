from __future__ import annotations
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset


def _nb_sample(mu: np.ndarray, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mu = np.clip(mu, 1e-8, None)
    theta = np.clip(theta, 1e-8, None)
    if theta.ndim == 1:
        theta = theta[None, :]
    lam = rng.gamma(shape=theta, scale=mu / theta)
    x = rng.poisson(lam).astype(np.int64)
    return x


def _calibrate_dropout_bias(target_rate: float, base: np.ndarray, max_iter: int = 50) -> float:
    lo, hi = -20.0, 20.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-(base + mid)))
        m = float(p.mean())
        if m < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _to_dense_numpy(X) -> np.ndarray:
    if hasattr(X, 'toarray'):
        return X.toarray()
    return np.asarray(X)


def _encode_categories(values) -> np.ndarray:
    arr = np.asarray(values)
    uniq, inv = np.unique(arr.astype(str), return_inverse=True)
    return inv.astype(np.int64)


def _extract_valid_cell_type_ids(obs_values):
    arr = np.asarray(obs_values)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    normalized = []
    valid_flags = []
    for v in arr:
        if v is None:
            normalized.append('')
            valid_flags.append(False)
            continue
        s = str(v).strip()
        is_valid = (s != '') and (s.lower() not in {'nan', 'none', 'null', 'na'})
        normalized.append(s if is_valid else '')
        valid_flags.append(is_valid)
    valid_flags = np.asarray(valid_flags, dtype=bool)
    if valid_flags.sum() == 0:
        return None
    if valid_flags.sum() != len(valid_flags):
        return None
    return _encode_categories(np.asarray(normalized, dtype=object))


def load_count_matrix_from_cfg(cfg: dict) -> Tuple[np.ndarray, Dict[str, Any]]:
    kind = cfg['data']['kind']
    meta = {'kind': kind}

    if kind == 'synthetic':
        rng = np.random.default_rng(int(cfg.get('seed', 0)))
        N = int(cfg['data'].get('synthetic_n_cells', 360))
        G = int(cfg['data'].get('synthetic_n_genes', 300))
        K = int(cfg.get('stage1', {}).get('model', {}).get('latent_dim', 12))
        n_types = int(cfg['data'].get('synthetic_n_cell_types', 3))
        cell_type_ids = np.repeat(np.arange(n_types, dtype=np.int64), np.ceil(N / n_types))[:N]
        rng.shuffle(cell_type_ids)
        l = rng.lognormal(mean=4.2, sigma=0.45, size=(N, 1)).astype(np.float32)
        beta = rng.normal(loc=-1.2, scale=0.55, size=(1, G)).astype(np.float32)
        U = rng.normal(0, 1, size=(N, K)).astype(np.float32) + rng.normal(0, 0.9, size=(n_types, K)).astype(np.float32)[cell_type_ids]
        W = rng.normal(0, 0.25, size=(K, G)).astype(np.float32)
        markers_per_type = max(20, G // (6 * n_types)); marker_shift = np.zeros((n_types, G), dtype=np.float32)
        for t in range(n_types):
            start = t * markers_per_type; end = min(G, start + markers_per_type); marker_shift[t, start:end] = rng.uniform(1.0, 2.0, size=(end-start,)).astype(np.float32)
        eta = beta + U @ W + marker_shift[cell_type_ids]
        eta = eta - eta.max(axis=1, keepdims=True)
        rho = np.exp(eta); rho = rho / (rho.sum(axis=1, keepdims=True) + 1e-8)
        mu = l * rho
        theta = rng.lognormal(mean=2.0, sigma=0.35, size=(G,)).astype(np.float32)
        x_nb = _nb_sample(mu, theta, rng)
        log_mu = np.log(np.clip(mu, 1e-8, None)).astype(np.float32)
        base = rng.normal(0, 0.35, size=(1, G)).astype(np.float32) + rng.normal(0, 0.25, size=(N, 1)).astype(np.float32) + rng.normal(0, 0.20, size=(n_types, 1)).astype(np.float32)[cell_type_ids] - 0.9 * log_mu
        target_rate = float(cfg['data'].get('synthetic_dropout_rate', 0.60))
        bias = _calibrate_dropout_bias(target_rate, base)
        pi = 1.0 / (1.0 + np.exp(-(base + bias)))
        D = (rng.random(size=(N, G)) < pi) & (x_nb > 0)
        X = x_nb.copy(); X[D] = 0
        meta.update({'N': N, 'G': G, 'data_mode': 'simulated', 'cell_type_ids': cell_type_ids.astype(np.int64), 'n_cell_types': int(n_types), 'cell_type_available': True, 'synthetic_target_dropout_rate': target_rate, 'synthetic_real_dropout_rate': float(D.mean()), 'theta_mean': float(theta.mean()), 'x_nb': x_nb.astype(np.int64), 'true_dropout_mask': D.astype(np.uint8)})
        return X.astype(np.int64), meta

    if kind == 'npy':
        path = cfg['data']['data_path']
        if not path:
            raise ValueError("data.kind='npy' but data.data_path is empty")
        X = np.load(path)
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f'Expected (N,G) matrix in npy, got shape {X.shape}')
        X = X.astype(np.int64)
        meta.update({'N': int(X.shape[0]), 'G': int(X.shape[1]), 'path': path})
        return X, meta

    if kind == 'h5ad':
        path = cfg['data']['data_path']
        if not path:
            raise ValueError("data.kind='h5ad' but data.data_path is empty")

        try:
            import scanpy as sc
        except Exception as e:
            raise ImportError('Reading h5ad requires scanpy/anndata.') from e

        adata = sc.read_h5ad(path)

        layer = cfg['data'].get('layer', '')
        X = adata.layers[layer] if layer else adata.X
        X = _to_dense_numpy(X).astype(np.int64)

        meta.update({
            'N': int(X.shape[0]),
            'G': int(X.shape[1]),
            'path': path,
            'layer': layer,
        })

        # optional cell type
        cell_type_key = cfg['data'].get('cell_type_key', '')
        if cell_type_key and cell_type_key in adata.obs.columns:
            cell_type_ids = _extract_valid_cell_type_ids(adata.obs[cell_type_key].to_numpy())
            meta['cell_type_key'] = cell_type_key
            if cell_type_ids is not None:
                meta['cell_type_ids'] = cell_type_ids
                meta['n_cell_types'] = int(np.max(cell_type_ids)) + 1 if cell_type_ids.size > 0 else 0
                meta['cell_type_available'] = True
            else:
                meta['cell_type_available'] = False
                meta['cell_type_unavailable_reason'] = 'empty_or_partial_missing_cell_type'

        mode = cfg['data'].get('mode', 'auto')
        truth_layer = cfg['data'].get('truth_layer', 'truth')
        mask_layer = cfg['data'].get('mask_layer', 'dropout_mask')

        has_truth = truth_layer in adata.layers
        has_mask = mask_layer in adata.layers
        has_dropout_mask_alias = 'dropout_mask' in adata.layers
        has_dropout_zero_mask = 'dropout_zero_mask' in adata.layers

        if mode == 'simulated' or (mode == 'auto' and has_truth):
            truth = _to_dense_numpy(adata.layers[truth_layer]).astype(np.int64)
            if truth.shape != X.shape:
                raise ValueError(f"truth layer shape mismatch: {truth.shape} vs {X.shape}")

            # Canonical semantics for simulated h5ad in this project:
            # true dropout = observed zero with positive truth.
            true_mask = ((X == 0) & (truth > 0)).astype(np.uint8)
            mask_source = 'reconstructed_from_X_and_truth'

            # Optional validation against an explicitly stored dropout-like layer.
            validate_layer = None
            if has_mask:
                validate_layer = mask_layer
            elif has_dropout_mask_alias:
                validate_layer = 'dropout_mask'
            elif has_dropout_zero_mask:
                validate_layer = 'dropout_zero_mask'

            if validate_layer is not None:
                stored_mask = (_to_dense_numpy(adata.layers[validate_layer]) > 0).astype(np.uint8)
                if stored_mask.shape != X.shape:
                    raise ValueError(f"mask layer shape mismatch: {stored_mask.shape} vs {X.shape}")
                meta['stored_mask_layer'] = validate_layer
                meta['stored_mask_matches_reconstructed'] = bool(np.array_equal(stored_mask, true_mask))
                # If the stored layer matches the canonical semantics, use it directly.
                if meta['stored_mask_matches_reconstructed']:
                    true_mask = stored_mask
                    mask_source = validate_layer

            meta['x_nb'] = truth
            meta['true_dropout_mask'] = true_mask
            meta['data_mode'] = 'simulated'
            meta['truth_layer'] = truth_layer
            meta['mask_layer'] = mask_layer
            meta['true_dropout_mask_source'] = mask_source
            meta['simulated_real_dropout_rate'] = float(true_mask.mean())

            return X, meta

        # ===== real h5ad: build holdout eval =====
        eval_cfg = cfg['data'].get('eval', {})
        holdout_frac = float(eval_cfg.get('holdout_frac', 0.1))
        holdout_seed = int(eval_cfg.get('seed', cfg.get('seed', 0)))
        strategy = eval_cfg.get('strategy', 'holdout_nonzero')

        rng = np.random.default_rng(holdout_seed)

        if strategy in {'none', 'off', 'disabled'}:
            meta['data_mode'] = 'real'
            meta['eval_strategy'] = 'none'
            meta['eval_holdout_frac'] = 0.0
            return X.astype(np.int64), meta

        if strategy == 'holdout_nonzero':
            candidate = (X > 0)
        elif strategy == 'holdout_zeros':
            candidate = (X == 0)
        else:
            raise ValueError(f"Unknown eval.strategy: {strategy}")

        idx = np.where(candidate)
        n_cand = len(idx[0])
        n_hold = int(n_cand * holdout_frac)

        holdout_mask = np.zeros_like(X, dtype=np.uint8)
        X_eval = X.copy()

        if n_hold > 0:
            sel = rng.choice(n_cand, size=n_hold, replace=False)
            rr = idx[0][sel]
            cc = idx[1][sel]
            holdout_mask[rr, cc] = 1
            X_eval[rr, cc] = 0

        meta['data_mode'] = 'real'
        meta['eval_X'] = X_eval.astype(np.int64)  # 训练/推理实际使用
        meta['eval_truth'] = X.astype(np.int64)  # 原始完整观测
        meta['eval_holdout_mask'] = holdout_mask  # 人工 holdout 区域
        meta['eval_strategy'] = strategy
        meta['eval_holdout_frac'] = holdout_frac

        return X_eval.astype(np.int64), meta

    raise ValueError(f'Unknown data.kind: {kind}')


class CountMatrixDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        true_dropout_mask: np.ndarray | None = None,
        cell_type_ids: np.ndarray | None = None,
        x_nb: np.ndarray | None = None,
        eval_truth: np.ndarray | None = None,
        eval_holdout_mask: np.ndarray | None = None,
        dropout_posterior: np.ndarray | None = None,
    ):
        if not isinstance(X, np.ndarray):
            X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f'X must be 2D (N,G), got {X.shape}')
        self.X = X.astype(np.int64, copy=False)
        self.n_cells = int(X.shape[0])
        self.n_genes = int(X.shape[1])
        self.true_dropout_mask = true_dropout_mask
        self.x_nb = None if x_nb is None else np.asarray(x_nb)
        if self.x_nb is not None and self.x_nb.shape != self.X.shape:
            raise ValueError('x_nb shape does not match X')
        self.cell_type_ids = None if cell_type_ids is None else np.asarray(cell_type_ids, dtype=np.int64)
        if self.cell_type_ids is not None and len(self.cell_type_ids) != self.n_cells:
            raise ValueError('cell_type_ids length does not match number of cells')
        self.eval_truth = None if eval_truth is None else np.asarray(eval_truth)
        if self.eval_truth is not None and self.eval_truth.shape != self.X.shape:
            raise ValueError('eval_truth shape does not match X')
        self.eval_holdout_mask = None if eval_holdout_mask is None else np.asarray(eval_holdout_mask, dtype=np.uint8)
        if self.eval_holdout_mask is not None and self.eval_holdout_mask.shape != self.X.shape:
            raise ValueError('eval_holdout_mask shape does not match X')
        self.dropout_posterior = None if dropout_posterior is None else np.asarray(dropout_posterior, dtype=np.float32)
        if self.dropout_posterior is not None and self.dropout_posterior.shape != self.X.shape:
            raise ValueError('dropout_posterior shape does not match X')
        self.n_cell_types = int(np.max(self.cell_type_ids)) + 1 if self.cell_type_ids is not None and self.cell_type_ids.size > 0 else 0

    def set_dropout_posterior(self, dropout_posterior: np.ndarray | None):
        self.dropout_posterior = None if dropout_posterior is None else np.asarray(dropout_posterior, dtype=np.float32)
        if self.dropout_posterior is not None and self.dropout_posterior.shape != self.X.shape:
            raise ValueError('dropout_posterior shape does not match X')

    def __len__(self):
        return self.n_cells

    def __getitem__(self, idx: int):
        x = torch.as_tensor(self.X[idx], dtype=torch.long)
        cell_idx = torch.tensor(idx, dtype=torch.long)
        out = {'cell_idx': cell_idx, 'x': x}
        if self.true_dropout_mask is not None:
            out['true_dropout'] = torch.as_tensor(self.true_dropout_mask[idx], dtype=torch.uint8)
        if self.cell_type_ids is not None:
            out['cell_type'] = torch.tensor(int(self.cell_type_ids[idx]), dtype=torch.long)
        if self.dropout_posterior is not None:
            out['dropout_posterior'] = torch.as_tensor(self.dropout_posterior[idx], dtype=torch.float32)
        return out
