from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except Exception:  # tqdm is optional
    tqdm = None


def _load_sparse_mask(mask_path: str, N: int, G: int) -> np.ndarray:
    d = np.load(mask_path, allow_pickle=True)
    if 'cell' in d and 'gene' in d:
        cell = d['cell'].astype(np.int64)
        gene = d['gene'].astype(np.int64)
    elif 'rows' in d and 'cols' in d:
        cell = d['rows'].astype(np.int64)
        gene = d['cols'].astype(np.int64)
    else:
        raise ValueError(f'Unsupported sparse mask format: {d.files}')

    mask = np.zeros((N, G), dtype=bool)
    if cell.size > 0:
        mask[cell, gene] = True
    return mask


def _load_dense_posterior(
    dense_posterior_path: Optional[str],
    N: int,
    G: int,
    logger=None,
) -> np.ndarray:
    if dense_posterior_path is None or (not os.path.exists(dense_posterior_path)):
        return np.zeros((N, G), dtype=np.float32)

    post = np.load(dense_posterior_path)
    post = np.asarray(post, dtype=np.float32)
    if post.shape != (N, G):
        raise ValueError(f"dense posterior shape mismatch: got {post.shape}, expected {(N, G)}")

    nan_count = int(np.isnan(post).sum())
    posinf_count = int(np.isposinf(post).sum())
    neginf_count = int(np.isneginf(post).sum())
    if logger and (nan_count > 0 or posinf_count > 0 or neginf_count > 0):
        logger.warning(
            f"[Stage2-CFM] dense posterior contains invalid values: "
            f"nan={nan_count} +inf={posinf_count} -inf={neginf_count}; sanitizing to [0, 1]."
        )

    post = np.nan_to_num(post, nan=0.0, posinf=1.0, neginf=0.0)
    post = np.clip(post, 0.0, 1.0)
    return post


def _normalize_total_np(X: np.ndarray, target_sum: float) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    lib = np.clip(X.sum(axis=1, keepdims=True), a_min=1.0, a_max=None)
    return X / lib * float(target_sum)


def _compute_gene_anchor_and_cap(
    X_norm: np.ndarray,
    anchor_mode: str = 'gene_median',
    gene_cap_quantile: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    _, G = X_norm.shape
    gene_anchor = np.zeros(G, dtype=np.float32)
    gene_cap = np.zeros(G, dtype=np.float32)

    for g in range(G):
        vals = X_norm[:, g]
        nz = vals[vals > 0]

        if nz.size == 0:
            gene_anchor[g] = 0.0
            gene_cap[g] = 0.0
            continue

        if anchor_mode == 'gene_mean':
            gene_anchor[g] = float(np.mean(nz))
        elif anchor_mode == 'gene_nonzero_q75':
            gene_anchor[g] = float(np.quantile(nz, 0.75))
        else:
            gene_anchor[g] = float(np.median(nz))

        gene_cap[g] = float(np.quantile(nz, gene_cap_quantile))
        if gene_cap[g] < gene_anchor[g]:
            gene_cap[g] = gene_anchor[g]

    return gene_anchor, gene_cap


def _posterior_weight(
    posterior: torch.Tensor,
    mask: torch.Tensor,
    posterior_thr: float,
    alpha_low: float,
    alpha_high: float,
    exponent: float,
) -> torch.Tensor:
    posterior = torch.clamp(posterior, min=0.0, max=1.0)
    thr = max(0.0, min(0.999999, float(posterior_thr)))
    denom = max(1.0 - thr, 1e-6)
    scaled = torch.clamp((posterior - thr) / denom, min=0.0, max=1.0)
    if exponent != 1.0:
        scaled = torch.pow(scaled, exponent)
    alpha = alpha_low + (alpha_high - alpha_low) * scaled
    return alpha * mask


def _sanitize_tensor(
    x: torch.Tensor,
    *,
    nan: float = 0.0,
    posinf: float = 0.0,
    neginf: float = 0.0,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
) -> torch.Tensor:
    x = torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)
    if clamp_min is not None or clamp_max is not None:
        min_v = clamp_min if clamp_min is not None else -float('inf')
        max_v = clamp_max if clamp_max is not None else float('inf')
        x = torch.clamp(x, min=min_v, max=max_v)
    return x


def _count_invalid_torch(x: torch.Tensor) -> tuple[int, int, int]:
    return (
        int(torch.isnan(x).sum().item()),
        int(torch.isposinf(x).sum().item()),
        int(torch.isneginf(x).sum().item()),
    )


def _safe_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()) if x.size > 0 else 0.0


def _discover_marker_genes(X_norm: np.ndarray, cell_type_ids: np.ndarray, top_k: int = 20) -> dict[int, np.ndarray]:
    labels = np.asarray(cell_type_ids, dtype=np.int64)
    marker_map: dict[int, np.ndarray] = {}
    all_types = np.unique(labels)
    for ct in all_types.tolist():
        in_ct = labels == ct
        out_ct = ~in_ct
        if in_ct.sum() < 3 or out_ct.sum() < 3:
            continue
        mean_in = X_norm[in_ct].mean(axis=0)
        mean_out = X_norm[out_ct].mean(axis=0)
        score = np.log1p(mean_in) - np.log1p(mean_out)
        support = (X_norm[in_ct] > 0).mean(axis=0)
        score = score * support
        order = np.argsort(score)[::-1]
        keep = order[score[order] > 0][:top_k]
        if keep.size > 0:
            marker_map[int(ct)] = keep.astype(np.int64)
    return marker_map


def _compute_anchor_diagnostics(
    X_norm: np.ndarray,
    X_imp_norm: np.ndarray,
    stage1_mask: np.ndarray,
    impute_mask: np.ndarray,
    dense_post: np.ndarray,
    cell_type_ids: Optional[np.ndarray],
    alpha_low: float,
    alpha_high: float,
    posterior_thr: float,
    posterior_exponent: float,
) -> dict:
    diag = {
        'selected_frac': float(impute_mask.mean()),
        'stage1_selected_frac': float(stage1_mask.mean()),
        'mean_posterior_on_selected': _safe_mean(dense_post[impute_mask]) if impute_mask.any() else 0.0,
        'mean_abs_change_on_selected_norm': _safe_mean(np.abs(X_imp_norm - X_norm)[impute_mask]) if impute_mask.any() else 0.0,
        'mean_abs_change_off_selected_norm': _safe_mean(np.abs(X_imp_norm - X_norm)[~impute_mask]) if (~impute_mask).any() else 0.0,
    }
    if impute_mask.any():
        scaled = np.clip((dense_post - posterior_thr) / max(1.0 - posterior_thr, 1e-6), 0.0, 1.0)
        if posterior_exponent != 1.0:
            scaled = np.power(scaled, posterior_exponent)
        alpha = alpha_low + (alpha_high - alpha_low) * scaled
        alpha = alpha * impute_mask.astype(np.float32)
        diag['alpha_mean_on_selected'] = _safe_mean(alpha[impute_mask])
        diag['anchor_dominance_on_selected'] = 1.0 - diag['alpha_mean_on_selected']

    if cell_type_ids is None:
        return diag

    labels = np.asarray(cell_type_ids, dtype=np.int64)
    uniq, counts = np.unique(labels, return_counts=True)
    if uniq.size < 2:
        return diag

    rare_threshold = max(10, int(0.05 * len(labels)))
    rare_types = uniq[counts <= rare_threshold]
    marker_map = _discover_marker_genes(X_norm, labels, top_k=20)
    marker_stats = {}
    for ct in uniq.tolist():
        genes = marker_map.get(int(ct))
        if genes is None or len(genes) == 0:
            continue
        in_ct = labels == ct
        out_ct = ~in_ct
        pre_sep = np.log1p(X_norm[in_ct][:, genes]).mean() - np.log1p(X_norm[out_ct][:, genes]).mean()
        post_sep = np.log1p(X_imp_norm[in_ct][:, genes]).mean() - np.log1p(X_imp_norm[out_ct][:, genes]).mean()
        ratio = float(post_sep / (pre_sep + 1e-8)) if pre_sep > 0 else 1.0
        marker_stats[str(int(ct))] = {
            'n_markers': int(len(genes)),
            'pre_sep': float(pre_sep),
            'post_sep': float(post_sep),
            'preservation_ratio': ratio,
            'is_rare': bool(int(ct) in set(rare_types.tolist())),
        }
    if marker_stats:
        ratios = np.array([v['preservation_ratio'] for v in marker_stats.values()], dtype=np.float64)
        diag['marker_preservation'] = {
            'mean_ratio': float(ratios.mean()),
            'min_ratio': float(ratios.min()),
            'types': marker_stats,
            'warning_flag': bool((ratios < 0.7).any()),
        }

    if rare_types.size > 0:
        global_pre = np.log1p(X_norm).mean(axis=0)
        global_post = np.log1p(X_imp_norm).mean(axis=0)
        rare_stats = {}
        for ct in rare_types.tolist():
            idx = labels == ct
            pre_cent = np.log1p(X_norm[idx]).mean(axis=0)
            post_cent = np.log1p(X_imp_norm[idx]).mean(axis=0)
            pre_dist = float(np.linalg.norm(pre_cent - global_pre))
            post_dist = float(np.linalg.norm(post_cent - global_post))
            rare_stats[str(int(ct))] = {
                'n_cells': int(idx.sum()),
                'pre_global_dist': pre_dist,
                'post_global_dist': post_dist,
                'retention_ratio': float(post_dist / (pre_dist + 1e-8)) if pre_dist > 0 else 1.0,
            }
        ret = np.array([v['retention_ratio'] for v in rare_stats.values()], dtype=np.float64)
        diag['rare_cell_retention'] = {
            'mean_ratio': float(ret.mean()),
            'min_ratio': float(ret.min()),
            'types': rare_stats,
            'warning_flag': bool((ret < 0.7).any()),
        }
    return diag


@torch.no_grad()
def stage2_impute_cfm(
    model,
    dataset,
    mask_path: str,
    cfg_stage2: dict,
    logger=None,
    dense_posterior_path: Optional[str] = None,
) -> Dict[str, str]:
    device = next(model.parameters()).device
    out_dir = cfg_stage2.get('output_dir', 'results/experiments/predictions/stage2')
    os.makedirs(out_dir, exist_ok=True)

    if hasattr(dataset, 'X'):
        X = np.asarray(dataset.X, dtype=np.float32)
    else:
        X = np.stack([dataset[i]['x'].numpy() for i in range(len(dataset))], axis=0).astype(np.float32)

    x_nan = int(np.isnan(X).sum())
    x_posinf = int(np.isposinf(X).sum())
    x_neginf = int(np.isneginf(X).sum())
    if x_nan > 0 or x_posinf > 0 or x_neginf > 0:
        raise ValueError(f"Input X contains invalid values: nan={x_nan} +inf={x_posinf} -inf={x_neginf}")

    N, G = X.shape
    target_sum = float(cfg_stage2.get('target_sum', getattr(model.normalizer, 'target_sum', 1e4)))
    stage1_mask = _load_sparse_mask(mask_path, N=N, G=G)
    dense_post = _load_dense_posterior(dense_posterior_path, N=N, G=G, logger=logger)

    zero_mask = (X == 0)
    impute_mask = stage1_mask & zero_mask
    X_norm = _normalize_total_np(X, target_sum=target_sum)

    if logger:
        logger.info(
            f"[Stage2-CFM] N={N} G={G} stage1_selected={int(stage1_mask.sum())} "
            f"final_impute={int(impute_mask.sum())} ratio={float(impute_mask.mean()):.6f} target_sum={target_sum:.1f}"
        )

    infer_cfg = cfg_stage2.get('infer', {})
    train_cfg = cfg_stage2.get('train', {})

    batch_size = int(infer_cfg.get('batch_size', train_cfg.get('batch_size', 64)))
    num_workers = int(train_cfg.get('num_workers', 0))
    n_steps = int(infer_cfg.get('n_steps', 80))
    show_progress = bool(infer_cfg.get('show_progress', True))
    progress_log_every = int(infer_cfg.get('progress_log_every', 0))

    clip_z = float(infer_cfg.get('clip_z', 5.0))
    z_cap_quantile = float(infer_cfg.get('z_cap_quantile', 0.995))
    z_cap_max = float(infer_cfg.get('z_cap_max', clip_z))

    anchor_mode = str(infer_cfg.get('anchor_mode', cfg_stage2.get('gene_prior_mode', 'gene_median')))
    gene_cap_quantile = float(infer_cfg.get('gene_cap_quantile', 0.90))

    posterior_thr = float(infer_cfg.get('posterior_thr', 0.30))
    posterior_exponent = float(infer_cfg.get('posterior_exponent', 1.5))
    alpha_low = float(infer_cfg.get('alpha_low', 0.70))
    alpha_high = float(infer_cfg.get('alpha_high', 0.95))
    init_noise_scale = float(infer_cfg.get('init_noise_scale', 0.5))
    blend_mode = str(infer_cfg.get('blend_mode', 'residual_delta')).lower()

    gene_anchor_np, gene_cap_np = _compute_gene_anchor_and_cap(
        X_norm,
        anchor_mode=anchor_mode,
        gene_cap_quantile=gene_cap_quantile,
    )
    gene_anchor_t = torch.as_tensor(gene_anchor_np, dtype=torch.float32, device=device).view(1, G)
    gene_cap_t = torch.as_tensor(gene_cap_np, dtype=torch.float32, device=device).view(1, G)


    gene_anchor_z_t = model.normalizer.transform(gene_anchor_t)
    # gene_anchor_z_t = model.normalizer.transform_norm_value(gene_anchor_t)


    gene_anchor_z_t = _sanitize_tensor(gene_anchor_z_t, nan=0.0, posinf=z_cap_max, neginf=0.0, clamp_min=0.0, clamp_max=z_cap_max)

    X_raw_t = torch.as_tensor(X, dtype=torch.float32)
    X_z_t = model.normalizer.transform(X_raw_t)
    X_z_t = _sanitize_tensor(X_z_t, nan=0.0, posinf=z_cap_max, neginf=0.0)
    z_obs = X_z_t[X_raw_t > 0]
    if z_obs.numel() > 0:
        z_cap_data = float(torch.quantile(z_obs, z_cap_quantile).item())
        z_cap = min(max(z_cap_data, 0.0), z_cap_max)
    else:
        z_cap = z_cap_max

    mask_tensor = torch.as_tensor(impute_mask.astype(np.float32), dtype=torch.float32)
    dense_post_tensor = torch.as_tensor(dense_post.astype(np.float32), dtype=torch.float32)

    if logger:
        logger.info(
            f"[Stage2-CFM] infer settings: n_steps={n_steps} clip_z={clip_z} "
            f"z_cap={z_cap:.4f} anchor_mode={anchor_mode} gene_cap_q={gene_cap_quantile} "
            f"posterior_thr={posterior_thr:.3f} alpha_low={alpha_low:.3f} alpha_high={alpha_high:.3f} "
            f"init_noise_scale={init_noise_scale:.3f} batch_size={batch_size} show_progress={show_progress}"
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    X_imp_norm = np.asarray(X_norm, dtype=np.float32).copy()
    X_imp_count = np.asarray(X, dtype=np.float32).copy()
    offset = 0
    change_on_selected = 0.0
    count_selected = 0
    invalid_batch_count = 0

    progress_iter = loader
    if show_progress and tqdm is not None:
        progress_iter = tqdm(
            loader,
            total=len(loader),
            desc='Stage2-CFM inference',
            unit='batch',
            dynamic_ncols=True,
            leave=True,
        )
    elif show_progress and tqdm is None and logger:
        logger.warning(
            "[Stage2-CFM] show_progress=True but tqdm is not installed; "
            "falling back to periodic log messages. Install with: pip install tqdm"
        )

    for batch_idx, batch in enumerate(progress_iter):
        x_raw = batch['x'].to(device).float()
        x = model.normalizer.transform(x_raw)
        x = _sanitize_tensor(x, nan=0.0, posinf=z_cap, neginf=0.0, clamp_min=0.0, clamp_max=z_cap)

        bsz = x.shape[0]
        batch_mask = mask_tensor[offset: offset + bsz].to(device)
        batch_impute_bool = batch_mask > 0.5
        cond_mask = 1.0 - batch_mask

        batch_post = dense_post_tensor[offset: offset + bsz].to(device)
        batch_post = _sanitize_tensor(batch_post, nan=0.0, posinf=1.0, neginf=0.0, clamp_min=0.0, clamp_max=1.0)
        post_hint = batch_post * batch_mask
        alpha_map = _posterior_weight(
            posterior=batch_post,
            mask=batch_mask,
            posterior_thr=posterior_thr,
            alpha_low=alpha_low,
            alpha_high=alpha_high,
            exponent=posterior_exponent,
        )
        alpha_map = _sanitize_tensor(alpha_map, nan=0.0, posinf=alpha_high, neginf=alpha_low, clamp_min=0.0, clamp_max=1.0)

        cell_type = batch.get('cell_type', None)
        if cell_type is not None:
            cell_type = cell_type.to(device).long()

        batch_anchor_z = gene_anchor_z_t.expand(bsz, -1)
        batch_anchor_norm = gene_anchor_t.expand(bsz, -1)
        batch_cap_norm = gene_cap_t.expand(bsz, -1)

        x_cur = x.clone()
        noise = init_noise_scale * torch.randn_like(x_cur)
        noise = _sanitize_tensor(noise, nan=0.0, posinf=0.0, neginf=0.0)
        x_init = batch_anchor_z + noise
        x_init = _sanitize_tensor(x_init, nan=0.0, posinf=z_cap, neginf=0.0, clamp_min=0.0, clamp_max=z_cap)
        x_cur[batch_impute_bool] = x_init[batch_impute_bool]

        dt = 1.0 / max(n_steps, 1)
        for i in range(n_steps):
            t = torch.full((bsz,), (float(i) + 0.5) / max(n_steps, 1), device=device)
            v = model(
                x_t=x_cur,
                t=t,
                x_obs=x,
                mask=batch_mask,
                cell_type=cell_type,
                posterior_hint=post_hint,
                cond_mask=cond_mask,
                anchor_z=batch_anchor_z,
            )

            v_nan, v_posinf, v_neginf = _count_invalid_torch(v)
            if v_nan > 0 or v_posinf > 0 or v_neginf > 0:
                invalid_batch_count += 1
                if logger:
                    logger.warning(
                        f"[Stage2-CFM] invalid model velocity at batch={batch_idx} step={i}: "
                        f"nan={v_nan} +inf={v_posinf} -inf={v_neginf}; sanitizing."
                    )
                v = _sanitize_tensor(v, nan=0.0, posinf=0.0, neginf=0.0)

            x_cur = x_cur + dt * v * batch_mask
            x_cur = _sanitize_tensor(x_cur, nan=0.0, posinf=z_cap, neginf=0.0, clamp_min=0.0, clamp_max=z_cap)
            x_cur = x_cur * batch_mask + x * (1.0 - batch_mask)

        x_out = x.clone()
        x_out[batch_impute_bool] = x_cur[batch_impute_bool]
        x_out = _sanitize_tensor(x_out, nan=0.0, posinf=z_cap, neginf=0.0, clamp_min=0.0, clamp_max=z_cap)

        x_out_norm = model.normalizer.inverse(x_out)
        x_out_norm = _sanitize_tensor(x_out_norm, nan=0.0, posinf=0.0, neginf=0.0, clamp_min=0.0)

        if blend_mode == 'residual_delta':
            delta_norm = x_out_norm - batch_anchor_norm
            x_blend_norm = batch_anchor_norm + alpha_map * delta_norm
        elif blend_mode == 'clip_only':
            x_blend_norm = x_out_norm
        else:
            x_blend_norm = alpha_map * x_out_norm + (1.0 - alpha_map) * batch_anchor_norm
        x_blend_norm = _sanitize_tensor(x_blend_norm, nan=0.0, posinf=0.0, neginf=0.0, clamp_min=0.0)

        x_out_norm = x_out_norm * (1.0 - batch_mask) + x_blend_norm * batch_mask
        x_out_norm = x_out_norm * (1.0 - batch_mask) + torch.minimum(x_out_norm, batch_cap_norm) * batch_mask
        x_out_norm = _sanitize_tensor(x_out_norm, nan=0.0, posinf=0.0, neginf=0.0, clamp_min=0.0)

        lib_obs = x_raw.sum(dim=1)
        x_out_count = model.normalizer.to_count_scale(x_out_norm, lib_obs)
        x_out_count = _sanitize_tensor(x_out_count, nan=0.0, posinf=0.0, neginf=0.0, clamp_min=0.0)
        x_out_count = x_out_count * batch_mask + x_raw * (1.0 - batch_mask)
        x_out_count = _sanitize_tensor(x_out_count, nan=0.0, posinf=0.0, neginf=0.0, clamp_min=0.0)

        delta = torch.abs(x_out_count - x_raw) * batch_mask
        change_on_selected += float(delta.sum().item())
        count_selected += int(batch_mask.sum().item())

        X_imp_norm[offset: offset + bsz] = x_out_norm.detach().cpu().numpy().astype(np.float32)
        X_imp_count[offset: offset + bsz] = x_out_count.detach().cpu().numpy().astype(np.float32)
        offset += bsz

        if progress_log_every > 0 and logger and ((batch_idx + 1) % progress_log_every == 0 or (batch_idx + 1) == len(loader)):
            logger.info(
                f"[Stage2-CFM][InferProgress] batch={batch_idx + 1}/{len(loader)} "
                f"cells={offset}/{N} selected_changed={count_selected}"
            )

        if show_progress and tqdm is not None:
            progress_iter.set_postfix({
                'cells': f'{offset}/{N}',
                'selected': int(count_selected),
            })

    for arr_name, arr in [('normalized', X_imp_norm), ('countscale', X_imp_count)]:
        pre_save_nan = int(np.isnan(arr).sum())
        pre_save_posinf = int(np.isposinf(arr).sum())
        pre_save_neginf = int(np.isneginf(arr).sum())
        if pre_save_nan > 0 or pre_save_posinf > 0 or pre_save_neginf > 0:
            if logger:
                logger.warning(
                    f"[Stage2-CFM] invalid values before save ({arr_name}): "
                    f"nan={pre_save_nan} +inf={pre_save_posinf} -inf={pre_save_neginf}; sanitizing."
                )
            arr[:] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            arr[:] = np.clip(arr, 0.0, None)

    imputed_norm_path = os.path.join(out_dir, 'imputed_normalized.npy')
    imputed_count_path = os.path.join(out_dir, 'imputed_countscale.npy')
    legacy_imputed_path = os.path.join(out_dir, 'imputed.npy')
    np.save(imputed_norm_path, X_imp_norm.astype(np.float32))
    np.save(imputed_count_path, X_imp_count.astype(np.float32))
    np.save(legacy_imputed_path, X_imp_count.astype(np.float32))

    diagnostics = _compute_anchor_diagnostics(
        X_norm=np.asarray(X_norm, dtype=np.float32),
        X_imp_norm=np.asarray(X_imp_norm, dtype=np.float32),
        stage1_mask=np.asarray(stage1_mask, dtype=bool),
        impute_mask=np.asarray(impute_mask, dtype=bool),
        dense_post=np.asarray(dense_post, dtype=np.float32),
        cell_type_ids=getattr(dataset, 'cell_type_ids', None),
        alpha_low=alpha_low,
        alpha_high=alpha_high,
        posterior_thr=posterior_thr,
        posterior_exponent=posterior_exponent,
    )
    diagnostics.update({
        'invalid_velocity_batches': int(invalid_batch_count),
        'n_steps': int(n_steps),
        'anchor_mode': anchor_mode,
        'gene_cap_quantile': float(gene_cap_quantile),
        'posterior_thr': float(posterior_thr),
        'alpha_low': float(alpha_low),
        'alpha_high': float(alpha_high),
        'blend_mode': blend_mode,
    })
    diagnostics_path = os.path.join(out_dir, 'diagnostics.json')
    with open(diagnostics_path, 'w', encoding='utf-8') as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    if logger:
        changed = float(np.abs(X_imp_count - X).sum())
        mean_change_selected = change_on_selected / max(count_selected, 1)
        logger.info(f"[Stage2-CFM] saved normalized imputed: {imputed_norm_path}")
        logger.info(f"[Stage2-CFM] saved count-scale imputed: {imputed_count_path}")
        logger.info(f"[Stage2-CFM] saved legacy imputed alias: {legacy_imputed_path}")
        logger.info(f"[Stage2-CFM] saved diagnostics: {diagnostics_path}")
        logger.info(f"[Stage2-CFM] total_abs_change={changed:.4f}")
        logger.info(f"[Stage2-CFM] mean_abs_change_on_selected={mean_change_selected:.6f}")
        logger.info(f"[Stage2-CFM] invalid_velocity_batches={invalid_batch_count}")
        if diagnostics.get('marker_preservation', {}).get('warning_flag'):
            logger.warning('[Stage2-CFM] marker preservation warning: some cell-type markers were strongly shrunk by anchor/blend.')
        if diagnostics.get('rare_cell_retention', {}).get('warning_flag'):
            logger.warning('[Stage2-CFM] rare-cell retention warning: some rare cell types moved too close to the global mean after imputation.')

    return {
        'imputed_path': legacy_imputed_path,
        'imputed_normalized_path': imputed_norm_path,
        'imputed_countscale_path': imputed_count_path,
        'diagnostics_path': diagnostics_path,
        'dense_posterior_path': dense_posterior_path,
        'mask_path': mask_path,
    }
