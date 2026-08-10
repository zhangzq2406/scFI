from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import DataLoader


def _bh_fdr_cutoff(pvals: np.ndarray, alpha: float) -> Tuple[Optional[float], np.ndarray]:
    p = np.asarray(pvals, dtype=np.float64)
    m = int(p.size)
    if m == 0:
        return None, np.zeros((0,), dtype=bool)

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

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


def _nb_zero_prob(mu: torch.Tensor, theta: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mu = torch.clamp(torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=0.0), min=0.0)
    theta = torch.clamp(torch.nan_to_num(theta, nan=1.0, posinf=1e4, neginf=eps), min=eps)
    if theta.dim() == 1:
        theta = theta.unsqueeze(0).expand_as(mu)
    else:
        theta = theta.expand_as(mu)
    frac = theta / (theta + mu + eps)
    out = torch.pow(frac, theta)
    return torch.nan_to_num(out, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def _assert_finite(name: str, tensor: torch.Tensor):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        raise RuntimeError(f"[Stage1 infer] invalid values in {name}")


@torch.no_grad()
def infer_stage1_dropout_mask(model: torch.nn.Module, dataset, cfg_stage1: dict, logger=None) -> Dict[str, Any]:
    device = next(model.parameters()).device
    model.eval()

    infer_cfg = cfg_stage1.get("infer", {})
    out_dir = infer_cfg.get("output_dir", "results/experiments/predictions/stage1")
    os.makedirs(out_dir, exist_ok=True)

    train_cfg = cfg_stage1.get("train", {})
    batch_size = int(train_cfg.get("batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 0))

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=False)

    mask_mode = str(infer_cfg.get("mask_mode", "threshold")).lower()
    mask_mode_alias = {
        'topk_per_cell': 'topk',
        'q_per_cell': 'quantile_per_cell',
        'quantile': 'quantile_per_cell',
        'fdr': 'fdr_bh',
        'bh_fdr': 'fdr_bh',
    }
    mask_mode = mask_mode_alias.get(mask_mode, mask_mode)
    thr = float(infer_cfg.get("threshold", 0.6))
    topk = int(infer_cfg.get("topk_per_cell", 0))
    q_per_cell = float(infer_cfg.get("q_per_cell", 0.5))
    q_per_cell = max(0.0, min(1.0, q_per_cell))
    save_dense = bool(infer_cfg.get("save_dense_posterior", False))
    fdr_alpha = float(infer_cfg.get("fdr_alpha", 0.2))
    fdr_alpha = max(0.0, min(1.0, fdr_alpha))

    N = len(dataset)
    G = int(getattr(dataset, "n_genes", None) or 0)
    if G <= 0:
        s0 = dataset[0]
        if isinstance(s0, dict) and "x" in s0:
            G = int(s0["x"].shape[-1])
        else:
            raise ValueError("Cannot infer number of genes (G) from dataset. Please set dataset.n_genes")

    dense_posterior = np.zeros((N, G), dtype=np.float32) if save_dense else None
    cells_all: List[np.ndarray] = []
    genes_all: List[np.ndarray] = []
    post_all: List[np.ndarray] = []
    num_zero_total = 0
    zero_posts_collect: List[np.ndarray] = []
    collect_for_bh = (mask_mode == "fdr_bh")
    bh_pvals_collect: List[np.ndarray] = []

    for batch in loader:
        cell_idx = batch["cell_idx"].to(device)
        x = batch["x"].to(device)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        out = model(cell_idx, x)
        mu, pi, theta = out["mu"], out["pi"], out["theta"]
        _assert_finite("mu", mu)
        _assert_finite("pi", pi)
        _assert_finite("theta", theta)

        post = model.dropout_posterior_for_zeros(mu, pi, theta)
        post = torch.nan_to_num(post, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        _assert_finite("dropout posterior", post)
        is_zero = (x == 0)

        num_zero_total += int(is_zero.sum().item())
        zp = post[is_zero].detach().cpu().numpy().astype(np.float32)
        if zp.size > 0:
            zero_posts_collect.append(zp)

        if save_dense and dense_posterior is not None:
            post_zero = torch.where(is_zero, post, torch.zeros_like(post))
            dense_posterior[cell_idx.detach().cpu().numpy(), :] = post_zero.detach().cpu().numpy().astype(np.float32)

        if collect_for_bh:
            if hasattr(model, "nb_zero_prob") and callable(getattr(model, "nb_zero_prob")):
                p0 = model.nb_zero_prob(mu, theta)
            else:
                p0 = _nb_zero_prob(mu, theta)
            p0 = torch.nan_to_num(p0, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            p0_zero = p0[is_zero].detach().cpu().numpy().astype(np.float64)
            if p0_zero.size > 0:
                bh_pvals_collect.append(np.clip(p0_zero, 0.0, 1.0))

    if len(zero_posts_collect) > 0:
        zp_all = np.concatenate(zero_posts_collect, axis=0)
        stats = {
            "num_zero": int(num_zero_total),
            "post_mean": float(zp_all.mean()),
            "post_median": float(np.median(zp_all)),
            "post_p90": float(np.quantile(zp_all, 0.90)),
            "post_p95": float(np.quantile(zp_all, 0.95)),
            "post_p99": float(np.quantile(zp_all, 0.99)),
            "post_max": float(zp_all.max()),
            "thr_0.3": int((zp_all >= 0.3).sum()),
            "thr_0.5": int((zp_all >= 0.5).sum()),
            "thr_0.6": int((zp_all >= 0.6).sum()),
            "thr_0.7": int((zp_all >= 0.7).sum()),
        }
    else:
        stats = {"num_zero": int(num_zero_total)}

    fdr_p_cutoff: Optional[float] = None
    if mask_mode == "fdr_bh":
        if len(bh_pvals_collect) == 0:
            fdr_p_cutoff = None
            if logger:
                logger.info("[Stage1][BH-FDR] no observed zeros found, mask will be empty.")
        else:
            p_all = np.concatenate(bh_pvals_collect, axis=0)
            p_cut, _ = _bh_fdr_cutoff(p_all, alpha=fdr_alpha)
            fdr_p_cutoff = p_cut
            if logger:
                logger.info(f"[Stage1][BH-FDR] alpha={fdr_alpha} p_cutoff={('None' if fdr_p_cutoff is None else f'{fdr_p_cutoff:.6g}')}")

    loader2 = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=False)

    for batch in loader2:
        cell_idx = batch["cell_idx"].to(device)
        x = batch["x"].to(device)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        out = model(cell_idx, x)
        mu, pi, theta = out["mu"], out["pi"], out["theta"]
        post = model.dropout_posterior_for_zeros(mu, pi, theta)
        post = torch.nan_to_num(post, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        is_zero = (x == 0)

        if mask_mode == "threshold":
            mask = (is_zero & (post >= thr))
        elif mask_mode == "topk":
            if topk <= 0:
                raise ValueError("mask_mode=topk but topk_per_cell <= 0")
            mask = torch.zeros_like(is_zero, dtype=torch.bool)
            for i in range(x.shape[0]):
                zpos = torch.nonzero(is_zero[i], as_tuple=False).squeeze(1)
                if zpos.numel() == 0:
                    continue
                scores = post[i, zpos]
                k = min(topk, int(scores.numel()))
                if k <= 0:
                    continue
                sel = torch.topk(scores, k=k, largest=True).indices
                mask[i, zpos[sel]] = True
        elif mask_mode == "quantile_per_cell":
            mask = torch.zeros_like(is_zero, dtype=torch.bool)
            for i in range(x.shape[0]):
                zpos = torch.nonzero(is_zero[i], as_tuple=False).squeeze(1)
                if zpos.numel() == 0:
                    continue
                scores = post[i, zpos]
                keep = (scores >= thr)
                if keep.sum().item() == 0:
                    continue
                zpos_keep = zpos[keep]
                scores_keep = scores[keep]
                k = int(np.ceil(q_per_cell * float(scores_keep.numel())))
                if topk > 0:
                    k = min(k, int(topk))
                k = min(k, int(scores_keep.numel()))
                if k <= 0:
                    continue
                sel = torch.topk(scores_keep, k=k, largest=True).indices
                mask[i, zpos_keep[sel]] = True
        elif mask_mode == "fdr_bh":
            if fdr_p_cutoff is None:
                mask = torch.zeros_like(is_zero, dtype=torch.bool)
            else:
                if hasattr(model, "nb_zero_prob") and callable(getattr(model, "nb_zero_prob")):
                    p0 = model.nb_zero_prob(mu, theta)
                else:
                    p0 = _nb_zero_prob(mu, theta)
                p0 = torch.nan_to_num(p0, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                mask = (is_zero & (p0 <= float(fdr_p_cutoff)))
        else:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")

        nz = torch.nonzero(mask, as_tuple=False)
        if nz.numel() > 0:
            i_batch = nz[:, 0]
            g_idx = nz[:, 1]
            cells_all.append(cell_idx[i_batch].detach().cpu().numpy())
            genes_all.append(g_idx.detach().cpu().numpy())
            post_all.append(post[i_batch, g_idx].detach().cpu().numpy().astype(np.float32))

    if len(cells_all) == 0:
        cells = np.zeros((0,), dtype=np.int64)
        genes = np.zeros((0,), dtype=np.int64)
        posts = np.zeros((0,), dtype=np.float32)
    else:
        cells = np.concatenate(cells_all).astype(np.int64)
        genes = np.concatenate(genes_all).astype(np.int64)
        posts = np.concatenate(post_all).astype(np.float32)

    mask_path = os.path.join(out_dir, "dropout_mask_sparse.npz")
    save_dict: Dict[str, Any] = dict(
        cell=cells, gene=genes, posterior=posts, N=int(N), G=int(G), mode=mask_mode,
        thr=float(thr), topk=int(topk), q=float(q_per_cell), fdr_alpha=float(fdr_alpha),
        fdr_p_cutoff=(-1.0 if fdr_p_cutoff is None else float(fdr_p_cutoff)),
    )
    save_dict.update(stats)
    np.savez_compressed(mask_path, **save_dict)

    dense_path = None
    if save_dense and dense_posterior is not None:
        dense_posterior = np.nan_to_num(dense_posterior, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        dense_path = os.path.join(out_dir, "dropout_posterior_dense.npy")
        np.save(dense_path, dense_posterior)

    if logger:
        extra = ""
        if mask_mode == "quantile_per_cell":
            extra = f" q={q_per_cell} (apply: threshold -> quantile -> topk)"
        if mask_mode == "fdr_bh":
            extra = f" fdr_alpha={fdr_alpha}"
        logger.info(f"[Stage1] zero posterior stats: {stats}")
        logger.info(f"[Stage1] mask_mode={mask_mode} thr={thr} topk={topk}{extra}")

    return {
        "mask_path": mask_path,
        "dense_posterior_path": dense_path,
        "stage1_method": "zinb_posterior",
        "stage1_stats": stats,
    }
