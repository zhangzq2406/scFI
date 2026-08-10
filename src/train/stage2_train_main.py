from __future__ import annotations

import copy
import os
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.model.stage2_cfm import Stage2CFM, Stage2Normalizer


def _normalize_total_np(X: np.ndarray, target_sum: float) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    lib = np.clip(X.sum(axis=1, keepdims=True), a_min=1.0, a_max=None)
    return X / lib * float(target_sum)


def _build_normalizer_from_dataset(dataset, target_sum: float = 1e4) -> Stage2Normalizer:
    X = np.asarray(dataset.X, dtype=np.float32)
    X_norm = _normalize_total_np(X, target_sum=target_sum)
    X_log = np.log1p(np.clip(X_norm, a_min=0.0, a_max=None))
    obs = X_log[X_norm > 0]
    if obs.size == 0:
        mean = 0.0
        std = 1.0
    else:
        mean = float(obs.mean())
        std = float(obs.std())
        if std < 1e-3:
            std = 1.0
    max_log = float(np.percentile(X_log, 99.9) + 0.5)
    max_log = max(max_log, float(X_log.max()) if X_log.size > 0 else 1.0)
    return Stage2Normalizer(mean=mean, std=std, max_log=max_log, target_sum=float(target_sum))


def _build_gene_prior_from_dataset(dataset, mode: str = 'gene_median', target_sum: float = 1e4) -> np.ndarray:
    X = np.asarray(dataset.X, dtype=np.float32)
    X_norm = _normalize_total_np(X, target_sum=target_sum)
    G = X.shape[1]
    gene_prior = np.zeros(G, dtype=np.float32)
    for g in range(G):
        vals = X_norm[:, g]
        nz = vals[vals > 0]
        if nz.size == 0:
            gene_prior[g] = 0.0
        elif mode == 'gene_mean':
            gene_prior[g] = float(np.mean(nz))
        elif mode == 'gene_nonzero_q75':
            gene_prior[g] = float(np.quantile(nz, 0.75))
        else:
            gene_prior[g] = float(np.median(nz))
    return gene_prior


def _random_cond_target_split(obs_mask: torch.Tensor, cond_prob: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    rand = torch.rand_like(obs_mask)
    cond_mask = ((rand < cond_prob) & (obs_mask > 0.5)).float()
    target_mask = (obs_mask > 0.5).float() * (1.0 - cond_mask)

    no_target = target_mask.sum(dim=1) <= 0
    if no_target.any():
        rows = torch.nonzero(no_target, as_tuple=False).squeeze(1)
        for i in rows.tolist():
            idx = torch.nonzero(obs_mask[i] > 0.5, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            j = idx[torch.randint(0, idx.numel(), (1,), device=obs_mask.device)]
            cond_mask[i, j] = 0.0
            target_mask[i, j] = 1.0

    no_cond = cond_mask.sum(dim=1) <= 0
    if no_cond.any():
        rows = torch.nonzero(no_cond, as_tuple=False).squeeze(1)
        for i in rows.tolist():
            idx = torch.nonzero(target_mask[i] > 0.5, as_tuple=False).squeeze(1)
            if idx.numel() <= 1:
                continue
            j = idx[torch.randint(0, idx.numel(), (1,), device=obs_mask.device)]
            target_mask[i, j] = 0.0
            cond_mask[i, j] = 1.0

    return cond_mask, target_mask


def _split_dataset_indices(n: int, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    val_frac = float(val_frac)
    if n <= 1 or val_frac <= 0.0:
        idx = np.arange(n, dtype=np.int64)
        return idx, np.zeros((0,), dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_frac))
    n_val = min(max(n_val, 1), n - 1)
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])
    return train_idx.astype(np.int64), val_idx.astype(np.int64)


class Stage2Trainer:
    def __init__(self, model: Stage2CFM, optimizer: torch.optim.Optimizer, device: torch.device, cfg_stage2: dict, logger=None):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg_stage2
        self.logger = logger
        self.lambda_cons = float(cfg_stage2.get('lambda_cons', 0.5))
        self.lambda_recon = float(cfg_stage2.get('lambda_recon', 0.5))
        self.cond_prob = float(cfg_stage2.get('cond_prob', 0.5))
        self.grad_clip = float(cfg_stage2.get('grad_clip', 5.0))
        self.log_interval = int(cfg_stage2.get('log_interval', 50))
        self.path_sigma = float(cfg_stage2.get('path_sigma', 0.05))
        self.init_noise_scale = float(cfg_stage2.get('init_noise_scale', 0.5))
        self.global_step = 0

        train_cfg = cfg_stage2.get('train', {})
        hint_cfg = train_cfg.get('posterior_hint', {})
        noise_cfg = hint_cfg.get('noise', {})
        self.posterior_hint_strategy = str(hint_cfg.get('strategy', train_cfg.get('posterior_hint_strategy', 'posterior_soft'))).lower()
        self.posterior_hint_dropout_prob = float(hint_cfg.get('hint_dropout_prob', noise_cfg.get('hint_dropout_prob', 0.0)))
        self.posterior_hint_fp_rate = float(hint_cfg.get('false_positive_rate', noise_cfg.get('false_positive_rate', noise_cfg.get('flip_prob', 0.05))))
        self.posterior_hint_fn_rate = float(hint_cfg.get('false_negative_rate', noise_cfg.get('false_negative_rate', noise_cfg.get('flip_prob', 0.10))))
        self.posterior_hint_pos_low = float(hint_cfg.get('positive_low', noise_cfg.get('positive_low', noise_cfg.get('soft_low', 0.70))))
        self.posterior_hint_pos_high = float(hint_cfg.get('positive_high', noise_cfg.get('positive_high', noise_cfg.get('soft_high', 1.00))))
        self.posterior_hint_fp_low = float(hint_cfg.get('fp_low', noise_cfg.get('fp_low', 0.05)))
        self.posterior_hint_fp_high = float(hint_cfg.get('fp_high', noise_cfg.get('fp_high', 0.30)))
        self.target_sampling_mode = str(train_cfg.get('target_sampling_mode', 'posterior_mixed')).lower()
        self.posterior_target_only_zeros = bool(train_cfg.get('posterior_target_only_zeros', True))
        self.posterior_temperature = float(train_cfg.get('posterior_temperature', 1.0))
        self.posterior_target_cap = float(train_cfg.get('posterior_target_cap', 1.0))
        self.posterior_min_prob = float(train_cfg.get('posterior_min_prob', 0.0))
        self.posterior_target_weight = float(train_cfg.get('posterior_target_weight', 0.85))
        self.aux_nonzero_cond_prob = float(train_cfg.get('aux_nonzero_cond_prob', self.cond_prob))
        self.posterior_hint_use_batch_posterior = bool(hint_cfg.get('use_batch_posterior', True))

        weight_cfg = train_cfg.get('loss_weighting', {})
        self.loss_weighting_enabled = bool(weight_cfg.get('enabled', True))
        self.loss_weight_base = float(weight_cfg.get('base_weight', 0.25))
        self.loss_weight_posterior_scale = float(weight_cfg.get('posterior_scale', 0.75))
        self.loss_weight_posterior_power = float(weight_cfg.get('posterior_power', 1.0))
        self.loss_weight_normalize = bool(weight_cfg.get('normalize_by_weight_sum', True))

    def _build_posterior_hint(self, target_mask: torch.Tensor, batch_posterior: torch.Tensor | None = None) -> torch.Tensor:
        target_mask = target_mask.float()
        strategy = self.posterior_hint_strategy
        if strategy in {'oracle', 'oracle_binary', 'target_mask'}:
            hint = target_mask.clone()
        elif strategy in {'posterior', 'posterior_soft'}:
            if batch_posterior is None:
                hint = target_mask.clone()
            else:
                hint = torch.nan_to_num(batch_posterior.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0) * target_mask
        elif strategy in {'noisy', 'noisy_soft', 'noisy_target_mask'}:
            base = target_mask.clone() if batch_posterior is None or (not self.posterior_hint_use_batch_posterior) else torch.nan_to_num(batch_posterior.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0) * target_mask
            hint = base.clone()
            pos_scale = torch.empty_like(hint).uniform_(self.posterior_hint_pos_low, self.posterior_hint_pos_high)
            hint = hint * pos_scale

            if self.posterior_hint_fn_rate > 0:
                fn_mask = (torch.rand_like(hint) < self.posterior_hint_fn_rate) & (target_mask > 0.5)
                hint = torch.where(fn_mask, torch.zeros_like(hint), hint)

            if self.posterior_hint_fp_rate > 0:
                fp_mask = (torch.rand_like(hint) < self.posterior_hint_fp_rate) & (target_mask <= 0.5)
                fp_vals = torch.empty_like(hint).uniform_(self.posterior_hint_fp_low, self.posterior_hint_fp_high)
                hint = torch.where(fp_mask, fp_vals, hint)

            if self.posterior_hint_dropout_prob > 0:
                keep = (torch.rand((hint.shape[0], 1), device=hint.device) >= self.posterior_hint_dropout_prob).float()
                hint = hint * keep

            hint = hint.clamp(0.0, 1.0)
        else:
            raise ValueError(f'Unknown posterior hint strategy: {self.posterior_hint_strategy}')
        return hint

    def _sample_target_masks(
        self,
        x_raw: torch.Tensor,
        batch_posterior: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_mask = (x_raw > 0).float()
        zero_mask = 1.0 - obs_mask

        if batch_posterior is None:
            cond_mask, target_mask = _random_cond_target_split(obs_mask, cond_prob=self.cond_prob)
            posterior_target = torch.zeros_like(target_mask)
            return cond_mask, target_mask, posterior_target

        post = torch.nan_to_num(batch_posterior.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if self.posterior_target_only_zeros:
            post = post * zero_mask

        if self.posterior_temperature != 1.0:
            post = torch.pow(post, self.posterior_temperature)
        if self.posterior_target_cap > 0:
            post = torch.clamp(post, max=self.posterior_target_cap)
        if self.posterior_min_prob > 0:
            post = torch.where(post >= self.posterior_min_prob, post, torch.zeros_like(post))

        posterior_target = (torch.rand_like(post) < post).float()
        posterior_target = posterior_target * (zero_mask if self.posterior_target_only_zeros else torch.ones_like(post))

        aux_cond_mask, aux_target_mask = _random_cond_target_split(obs_mask, cond_prob=self.aux_nonzero_cond_prob)
        aux_target_mask = aux_target_mask * obs_mask

        mode = self.target_sampling_mode
        if mode == 'posterior_only':
            target_mask = posterior_target
            cond_mask = 1.0 - target_mask
        elif mode in {'posterior_mixed', 'mixed', 'posterior_plus_nonzero'}:
            use_post = torch.rand((x_raw.shape[0], 1), device=x_raw.device) < self.posterior_target_weight
            target_mask = torch.where(use_post, posterior_target, aux_target_mask)
            target_mask = torch.clamp(target_mask, 0.0, 1.0)
            cond_mask = 1.0 - target_mask
        else:
            cond_mask, target_mask = _random_cond_target_split(obs_mask, cond_prob=self.cond_prob)

        empty_rows = target_mask.sum(dim=1) <= 0
        if empty_rows.any():
            fallback_cond, fallback_target = _random_cond_target_split(obs_mask[empty_rows], cond_prob=self.cond_prob)
            cond_mask[empty_rows] = fallback_cond
            target_mask[empty_rows] = fallback_target

        no_cond_rows = cond_mask.sum(dim=1) <= 0
        if no_cond_rows.any():
            rows = torch.nonzero(no_cond_rows, as_tuple=False).squeeze(1)
            for i in rows.tolist():
                idx = torch.nonzero(target_mask[i] > 0.5, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue
                j = idx[torch.randint(0, idx.numel(), (1,), device=x_raw.device)]
                target_mask[i, j] = 0.0
                cond_mask[i, j] = 1.0

        return cond_mask.float(), target_mask.float(), post

    def _sample_x0(self, target_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, G = target_mask.shape
        anchor = self.model.gene_prior_z[:G].to(self.device).view(1, G).expand(B, G)
        noise1 = self.init_noise_scale * torch.randn_like(anchor)
        noise2 = self.init_noise_scale * torch.randn_like(anchor)
        x0_1 = anchor + noise1 * target_mask
        x0_2 = anchor + noise2 * target_mask
        return x0_1, x0_2

    def _build_loss_weight(self, target_mask: torch.Tensor, batch_posterior: torch.Tensor | None) -> torch.Tensor:
        if (not self.loss_weighting_enabled) or batch_posterior is None:
            return target_mask.float()
        post = torch.nan_to_num(batch_posterior.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if self.loss_weight_posterior_power != 1.0:
            post = torch.pow(post, self.loss_weight_posterior_power)
        weight = target_mask.float() * (self.loss_weight_base + self.loss_weight_posterior_scale * post)
        return weight.clamp_min(0.0)

    def _reduce_weighted(self, tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.loss_weight_normalize:
            denom = weight.sum().clamp_min(1.0)
        else:
            denom = weight.numel()
        return (tensor * weight).sum() / denom

    def _forward_losses(self, batch: dict) -> Dict[str, torch.Tensor]:
        x_raw = batch['x'].to(self.device).float()
        x = self.model.normalizer.transform(x_raw)
        cell_type = batch.get('cell_type', None)
        if cell_type is not None:
            cell_type = cell_type.to(self.device).long()

        batch_posterior = batch.get('dropout_posterior', None)
        if batch_posterior is not None:
            batch_posterior = batch_posterior.to(self.device).float()
        cond_mask, target_mask, posterior_target = self._sample_target_masks(x_raw, batch_posterior)
        x_cond = x * cond_mask
        posterior_hint = self._build_posterior_hint(target_mask, posterior_target)

        B = x.shape[0]
        t = torch.rand(B, device=self.device) * 0.999 + 0.0005
        sigma = self.path_sigma
        x0_1, x0_2 = self._sample_x0(target_mask)

        eps1 = sigma * torch.randn_like(x)
        eps2 = sigma * torch.randn_like(x)


        x_t1 = (1.0 - t.unsqueeze(-1)) * x0_1 + t.unsqueeze(-1) * x + eps1 * target_mask + x * (1.0 - target_mask)
        x_t2 = (1.0 - t.unsqueeze(-1)) * x0_2 + t.unsqueeze(-1) * x + eps2 * target_mask + x * (1.0 - target_mask)

        # t_col = t.unsqueeze(-1)
        # x_t1_target = (1.0 - t_col) * x0_1 + t_col * x + eps1
        # x_t2_target = (1.0 - t_col) * x0_2 + t_col * x + eps2
        # x_t1 = x * (1.0 - target_mask) + x_t1_target * target_mask
        # x_t2 = x * (1.0 - target_mask) + x_t2_target * target_mask


        v1 = self.model(
            x_t=x_t1,
            t=t,
            x_obs=x_cond,
            mask=target_mask,
            cell_type=cell_type,
            posterior_hint=posterior_hint,
            cond_mask=cond_mask,
        )
        v2 = self.model(
            x_t=x_t2,
            t=t,
            x_obs=x_cond,
            mask=target_mask,
            cell_type=cell_type,
            posterior_hint=posterior_hint,
            cond_mask=cond_mask,
        )

        u1 = x - x0_1
        loss_weight = self._build_loss_weight(target_mask, batch_posterior)
        loss_cfm = self._reduce_weighted((v1 - u1) ** 2, loss_weight)

        x1_hat1 = x_t1 + (1.0 - t.unsqueeze(-1)) * v1
        x1_hat2 = x_t2 + (1.0 - t.unsqueeze(-1)) * v2
        loss_cons = self._reduce_weighted((x1_hat1 - x1_hat2) ** 2, loss_weight)
        loss_recon = self._reduce_weighted((x1_hat1 - x) ** 2, loss_weight)
        loss = loss_cfm + self.lambda_cons * loss_cons + self.lambda_recon * loss_recon
        return {
            'loss': loss,
            'loss_cfm': loss_cfm.detach(),
            'loss_cons': loss_cons.detach(),
            'loss_recon': loss_recon.detach(),
            'target_frac': target_mask.mean().detach(),
            'hint_mean': posterior_hint.mean().detach(),
            'loss_weight_mean': loss_weight.mean().detach(),
            'loss_weight_on_target': (loss_weight.sum() / target_mask.sum().clamp_min(1.0)).detach(),
        }

    def _run_loader(self, loader: DataLoader, epoch: int, train: bool) -> Dict[str, float]:
        if train:
            self.model.train()
        else:
            self.model.eval()
        sums = {'loss': 0.0, 'loss_cfm': 0.0, 'loss_cons': 0.0, 'loss_recon': 0.0, 'target_frac': 0.0, 'hint_mean': 0.0, 'loss_weight_mean': 0.0, 'loss_weight_on_target': 0.0}
        nbatches = 0

        for batch in loader:
            with torch.set_grad_enabled(train):
                out = self._forward_losses(batch)
                loss = out['loss']
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                    self.global_step += 1
                    if self.logger and self.global_step % self.log_interval == 0:
                        self.logger.info(
                            f"[Stage2][epoch {epoch} step {self.global_step:07d}] "
                            f"loss={float(loss.item()):.4f} cfm={float(out['loss_cfm'].item()):.4f} "
                            f"cons={float(out['loss_cons'].item()):.4f} recon={float(out['loss_recon'].item()):.4f} "
                            f"target_frac={float(out['target_frac'].item()):.4f} hint_mean={float(out['hint_mean'].item()):.4f} "
                            f"w_mean={float(out['loss_weight_mean'].item()):.4f} w_tgt={float(out['loss_weight_on_target'].item()):.4f}"
                        )

            nbatches += 1
            for k in sums:
                val = loss if k == 'loss' else out[k]
                sums[k] += float(val.item())

        nbatches = max(nbatches, 1)
        return {k: v / nbatches for k, v in sums.items()}

    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        return self._run_loader(loader=loader, epoch=epoch, train=True)

    @torch.no_grad()
    def validate_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        return self._run_loader(loader=loader, epoch=epoch, train=False)


def _build_loader(dataset: Dataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def train_stage2(cfg_stage2: dict, dataset, logger=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_cfg = copy.deepcopy(cfg_stage2)
    train_cfg.update(copy.deepcopy(cfg_stage2.get('train', {})))
    model_cfg = copy.deepcopy(cfg_stage2)
    model_cfg.update(copy.deepcopy(cfg_stage2.get('model', {})))
    target_sum = float(cfg_stage2.get('target_sum', 1e4))

    n_cell_types = getattr(dataset, 'n_cell_types', 0) or 0
    if n_cell_types <= 0:
        n_cell_types = None

    model = Stage2CFM(
        n_genes=dataset.n_genes,
        hidden_dim=int(model_cfg.get('hidden_dim', 192)),
        n_layers=int(model_cfg.get('n_layers', 4)),
        time_dim=int(model_cfg.get('time_dim', 64)),
        cell_type_dim=int(model_cfg.get('cell_type_dim', 32)),
        gene_emb_dim=int(model_cfg.get('gene_emb_dim', 32)),
        n_cell_types=n_cell_types,
        n_heads=int(model_cfg.get('n_heads', 4)),
        dropout=float(model_cfg.get('dropout', 0.1)),
        use_attention=bool(model_cfg.get('use_attention', True)),
        num_latents=int(model_cfg.get('num_latents', 64)),
        latent_self_attn=bool(model_cfg.get('latent_self_attn', True)),
        use_decoder_cross_attn=bool(model_cfg.get('use_decoder_cross_attn', True)),
        ffn_mult=float(model_cfg.get('ffn_mult', 4.0)),
        layer_scale_init=float(model_cfg.get('layer_scale_init', 1e-4)),
        stochastic_depth=float(model_cfg.get('stochastic_depth', 0.05)),
        control_residual_scale=float(model_cfg.get('control_residual_scale', 0.5)),
    ).to(device)
    normalizer = _build_normalizer_from_dataset(dataset, target_sum=target_sum)
    model.set_normalizer(normalizer)

    prior_mode = str(cfg_stage2.get('gene_prior_mode', 'gene_median'))
    gene_prior = _build_gene_prior_from_dataset(dataset, mode=prior_mode, target_sum=target_sum)
    model.set_gene_prior(torch.as_tensor(gene_prior, dtype=torch.float32, device=device))

    batch_size = int(train_cfg.get('batch_size', 64))
    num_workers = int(train_cfg.get('num_workers', 0))
    val_frac = float(train_cfg.get('val_frac', 0.1))
    val_seed = int(train_cfg.get('val_seed', 0))
    patience = int(train_cfg.get('early_stopping_patience', 10))
    min_delta = float(train_cfg.get('early_stopping_min_delta', 1e-4))
    min_epochs = int(train_cfg.get('early_stopping_min_epochs', 0))

    train_idx, val_idx = _split_dataset_indices(len(dataset), val_frac=val_frac, seed=val_seed)
    train_ds = Subset(dataset, train_idx.tolist())
    val_ds = Subset(dataset, val_idx.tolist()) if len(val_idx) > 0 else None

    train_loader = _build_loader(train_ds, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    val_loader = _build_loader(val_ds, batch_size=batch_size, num_workers=num_workers, shuffle=False) if val_ds is not None else None

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get('lr', 5e-4)),
        weight_decay=float(train_cfg.get('weight_decay', 1e-4)),
    )
    trainer = Stage2Trainer(model=model, optimizer=optimizer, device=device, cfg_stage2=cfg_stage2, logger=logger)

    out_dir = cfg_stage2.get('output_dir', 'results/runs/latest/artifacts/stage2')
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_path = os.path.join(out_dir, 'stage2_cfm_best.pt')
    last_ckpt_path = os.path.join(out_dir, 'stage2_cfm_last.pt')

    best_metric = float('inf')
    best_epoch = 0
    bad_epochs = 0
    best_state = None
    history = []

    num_epochs = int(train_cfg.get('num_epochs', 80))
    for epoch in range(1, num_epochs + 1):
        train_metrics = trainer.train_one_epoch(train_loader, epoch)
        val_metrics = trainer.validate_one_epoch(val_loader, epoch) if val_loader is not None else train_metrics.copy()
        monitor = float(val_metrics['loss'])
        improved = monitor < (best_metric - min_delta)

        epoch_record = {
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'monitor': monitor,
            'improved': bool(improved),
        }
        history.append(epoch_record)

        if logger:
            logger.info(
                f"[Stage2][epoch {epoch}] train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} best_val={best_metric if np.isfinite(best_metric) else float('nan'):.4f} "
                f"patience={bad_epochs}/{patience} min_epochs={min_epochs}"
            )

        if improved:
            best_metric = monitor
            best_epoch = epoch
            bad_epochs = 0
            best_state = {
                'model_state_dict': copy.deepcopy(model.state_dict()),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_epoch': best_epoch,
                'best_val_loss': best_metric,
                'history': history,
            }
            torch.save(best_state, best_ckpt_path)
        else:
            bad_epochs += 1

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'last_epoch': epoch,
            'history': history,
        }, last_ckpt_path)

        early_stop_ready = (epoch >= min_epochs)
        if val_loader is not None and patience > 0 and early_stop_ready and bad_epochs >= patience:
            if logger:
                logger.info(
                    f'[Stage2] early stopping triggered at epoch={epoch} '
                    f'(best_epoch={best_epoch}, best_val={best_metric:.6f}, min_epochs={min_epochs})'
                )
            break

    if best_state is not None:
        model.load_state_dict(best_state['model_state_dict'])
    elif logger:
        logger.warning('[Stage2] no best checkpoint captured; keeping final weights.')

    if logger:
        logger.info(f'[Stage2] saved best checkpoint: {best_ckpt_path}')
        logger.info(f'[Stage2] saved last checkpoint: {last_ckpt_path}')
        logger.info(f'[Stage2] train_size={len(train_idx)} val_size={len(val_idx)} best_epoch={best_epoch} best_val={best_metric:.6f}')

    return model