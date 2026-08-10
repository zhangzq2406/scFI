from __future__ import annotations

import torch
from torch.nn.utils import clip_grad_norm_


class Trainer:
    def __init__(self, model, optimizer, device, cfg, logger=None):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg
        self.logger = logger

        reg = cfg.get("reg", {})
        self.lambda_l = float(reg.get("lambda_l", 0.0))
        self.lambda_u = float(reg.get("lambda_u", 0.0))
        self.lambda_b = float(reg.get("lambda_b", 0.0))
        self.mu_l = float(reg.get("mu_l", 0.0))
        self.lambda_pi = float(reg.get("lambda_pi", 0.0))
        self.pi_target = float(reg.get("pi_target", 0.3))
        self.pi_prior_on = str(reg.get("pi_prior_on", "zeros")).lower()

        train = cfg.get("train", {})
        self.grad_clip = float(train.get("grad_clip", 0.0))

    def reg_loss(self, out: dict, x: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.device)

        if self.lambda_l > 0:
            loss = loss + self.lambda_l * torch.mean((out["log_l"] - self.mu_l) ** 2)
        if self.lambda_u > 0:
            loss = loss + self.lambda_u * torch.mean(torch.sum(out["u"] ** 2, dim=1))
        if self.lambda_b > 0:
            loss = loss + self.lambda_b * torch.mean(out["b"] ** 2)

        if self.lambda_pi > 0 and self.pi_prior_on != 'none':
            pi = out["pi"].clamp(1e-6, 1 - 1e-6)
            if self.pi_prior_on == 'all':
                pi_sel = pi.reshape(-1)
            else:
                is_zero = (x == 0)
                pi_sel = pi[is_zero] if is_zero.any() else pi.new_zeros((0,))
            if pi_sel.numel() > 0:
                p0 = self.pi_target
                prior = -(p0 * torch.log(pi_sel) + (1 - p0) * torch.log1p(-pi_sel)).mean()
                loss = loss + self.lambda_pi * prior

        return torch.nan_to_num(loss, nan=0.0, posinf=1e4, neginf=1e4)

    def _check_tensor_dict(self, out: dict, where: str):
        for key, value in out.items():
            if torch.is_tensor(value):
                if torch.isnan(value).any() or torch.isinf(value).any():
                    raise RuntimeError(f"[Stage1 train] invalid tensor in {where}: {key}")

    def _check_grads(self):
        for name, p in self.model.named_parameters():
            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                raise RuntimeError(f"[Stage1 train] invalid gradient in {name}")

    def _check_params(self):
        for name, p in self.model.named_parameters():
            if torch.isnan(p).any() or torch.isinf(p).any():
                raise RuntimeError(f"[Stage1 train] invalid parameter after step: {name}")

    def train_one_epoch(self, loader, epoch: int):
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        last_out = None
        last_x = None

        for step, batch in enumerate(loader, start=1):
            cell_idx = batch["cell_idx"].to(self.device)
            x = batch["x"].to(self.device)
            if x.dim() == 1:
                x = x.unsqueeze(0)

            out = self.model(cell_idx, x)
            self._check_tensor_dict(out, where=f"forward epoch={epoch} step={step}")

            data_loss = -out["loglik"].mean()
            reg = self.reg_loss(out, x=x)
            loss = data_loss + reg
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"[Stage1 train] invalid loss at epoch={epoch} step={step}")

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self._check_grads()

            if self.grad_clip and self.grad_clip > 0:
                clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self._check_params()

            total_loss += float(loss.detach().cpu())
            n_batches += 1
            last_out = out
            last_x = x

        avg_loss = total_loss / max(1, n_batches)
        if self.logger:
            self.logger.info(f"[Stage1][epoch {epoch}] loss={avg_loss:.6f}")
            if last_out is not None and "pi" in last_out:
                with torch.no_grad():
                    is_zero = (last_x == 0)
                    if is_zero.any():
                        pi_z = last_out["pi"][is_zero]
                        self.logger.info(
                            f"[Stage1][epoch {epoch}] pi_zero_mean={float(pi_z.mean().cpu()):.4f} "
                            f"pi_zero_p95={float(torch.quantile(pi_z, 0.95).cpu()):.4f} "
                            f"(pi_target={self.pi_target}, lambda_pi={self.lambda_pi})"
                        )
            if last_out is not None and "c" in last_out:
                self.logger.info(f"[Stage1][epoch {epoch}] c={float(last_out['c'].cpu()):.4f}")

        return {"loss": avg_loss}
