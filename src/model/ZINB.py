from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def nb_log_prob(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    x = x.to(mu.dtype)
    theta = theta.to(mu.dtype)
    mu = torch.nan_to_num(mu, nan=eps, posinf=1e6, neginf=eps).clamp_min(eps)
    theta = torch.nan_to_num(theta, nan=1.0, posinf=1e4, neginf=eps).clamp_min(eps)

    t1 = torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0)
    log_theta = torch.log(theta)
    log_theta_mu = torch.log(theta + mu)
    t2 = theta * (log_theta - log_theta_mu)
    t3 = x * (torch.log(mu) - log_theta_mu)
    out = t1 + t2 + t3
    return torch.nan_to_num(out, nan=-1e4, posinf=1e4, neginf=-1e4)


def nb_log_prob_zero(
    mu: torch.Tensor,
    theta: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    mu = torch.nan_to_num(mu, nan=eps, posinf=1e6, neginf=eps).clamp_min(eps)
    theta = torch.nan_to_num(theta, nan=1.0, posinf=1e4, neginf=eps).clamp_min(eps)
    out = theta * (torch.log(theta) - torch.log(theta + mu))
    return torch.nan_to_num(out, nan=-50.0, posinf=50.0, neginf=-50.0)


def _safe_logit(p: float, eps: float = 1e-6) -> float:
    p = float(max(eps, min(1.0 - eps, p)))
    return float(math.log(p) - math.log(1.0 - p))


class _MechanisticBase(nn.Module):
    def __init__(self, n_genes: int, eps: float = 1e-8, distribution: str = 'zinb'):
        super().__init__()
        self.n_genes = int(n_genes)
        self.eps = float(eps)
        dist = str(distribution).lower()
        if dist not in {'zinb', 'nb'}:
            raise ValueError(f"distribution must be 'zinb' or 'nb', got {distribution}")
        self.distribution = dist

    def theta(self) -> torch.Tensor:
        raise NotImplementedError

    def c(self) -> torch.Tensor:
        raise NotImplementedError

    def _compute_shared(self, u: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = x.to(torch.long)
        lib = x.sum(dim=1).to(torch.float32)
        l = lib.clamp_min(1.0)
        log_l = torch.log(l)

        u = torch.nan_to_num(u, nan=0.0, posinf=10.0, neginf=-10.0)
        b = torch.nan_to_num(b, nan=0.0, posinf=10.0, neginf=-10.0)

        eta = u @ self.W.t() + self.beta.unsqueeze(0)
        eta = torch.nan_to_num(eta, nan=0.0, posinf=30.0, neginf=-30.0)
        eta = torch.clamp(eta, min=-30.0, max=30.0)

        rho = F.softmax(eta, dim=1)
        rho = torch.nan_to_num(rho, nan=1.0 / float(self.n_genes), posinf=1.0, neginf=0.0)
        rho = rho / rho.sum(dim=1, keepdim=True).clamp_min(self.eps)

        mu = l.unsqueeze(1) * rho
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=0.0)
        mu = torch.clamp(mu, min=0.0, max=1e6)

        eta_centered = eta - eta.mean(dim=1, keepdim=True)
        eta_centered = torch.nan_to_num(eta_centered, nan=0.0, posinf=30.0, neginf=-30.0)
        eta_centered = torch.clamp(eta_centered, min=-30.0, max=30.0)

        if self.distribution == 'zinb':
            pi_logits = self.a.unsqueeze(0) + b.unsqueeze(1) + self.c() * eta_centered
            pi_logits = torch.nan_to_num(pi_logits, nan=0.0, posinf=20.0, neginf=-20.0)
            pi_logits = torch.clamp(pi_logits, min=-20.0, max=20.0)
            pi = torch.sigmoid(pi_logits)
            pi = torch.nan_to_num(pi, nan=0.5, posinf=1.0, neginf=0.0)
            pi = pi.clamp(1e-6, 1.0 - 1e-6)
        else:
            pi_logits = torch.full_like(mu, -20.0)
            pi = torch.zeros_like(mu)

        theta = self.theta().unsqueeze(0)
        x_float = x.to(mu.dtype)

        nb_lp = nb_log_prob(x_float, mu, theta, eps=self.eps)
        nb_lp0 = nb_log_prob_zero(mu, theta, eps=self.eps)

        if self.distribution == 'zinb':
            log1m_pi = torch.log1p(-pi.clamp(max=1.0 - self.eps))
            log_pi = torch.log(pi.clamp_min(self.eps))
            is_zero = (x == 0)
            ll_pos = log1m_pi + nb_lp
            ll_zero = torch.logaddexp(log_pi, log1m_pi + nb_lp0)
            loglik = torch.where(is_zero, ll_zero, ll_pos)
        else:
            loglik = nb_lp

        loglik = torch.nan_to_num(loglik, nan=-1e4, posinf=1e4, neginf=-1e4)
        return {
            'loglik': loglik,
            'mu': mu,
            'rho': rho,
            'eta': eta,
            'eta_centered': eta_centered,
            'pi': pi,
            'pi_logits': pi_logits,
            'theta': theta.squeeze(0),
            'l': l,
            'log_l': log_l,
            'u': u,
            'b': b,
            'c': self.c().detach() if self.distribution == 'zinb' else torch.tensor(0.0, device=mu.device),
            'distribution': self.distribution,
        }

    def nb_zero_prob(self, mu: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)
        log_nb0 = nb_log_prob_zero(mu, theta, eps=self.eps)
        log_nb0 = torch.clamp(log_nb0, min=-50.0, max=0.0)
        return torch.exp(log_nb0).clamp(min=self.eps, max=1.0)

    @torch.no_grad()
    def dropout_posterior_for_zeros(
        self,
        mu: torch.Tensor,
        pi: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)

        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=0.0).clamp(min=0.0, max=1e6)
        theta = torch.nan_to_num(theta, nan=1.0, posinf=1e4, neginf=1e-4).clamp(min=1e-4, max=1e4)

        if self.distribution == 'nb':
            nb0 = self.nb_zero_prob(mu, theta)
            score = 1.0 - nb0
            score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0)
            return score.clamp(0.0, 1.0)

        pi = torch.nan_to_num(pi, nan=0.5, posinf=1.0, neginf=0.0).clamp(1e-6, 1 - 1e-6)
        log_nb0 = nb_log_prob_zero(mu, theta, eps=self.eps)
        log_nb0 = torch.clamp(log_nb0, min=-50.0, max=0.0)
        nb0 = torch.exp(log_nb0).clamp_min(self.eps)

        denom = pi + (1.0 - pi) * nb0
        post = pi / denom.clamp_min(self.eps)
        post = torch.nan_to_num(post, nan=0.0, posinf=1.0, neginf=0.0)
        return post.clamp(0.0, 1.0)


class LowRankMechanisticZINB(_MechanisticBase):
    def __init__(
        self,
        n_cells: int,
        n_genes: int,
        latent_dim: int = 32,
        init_theta: float = 10.0,
        init_scale_u: float = 0.01,
        init_c_raw: float = 0.0,
        init_pi0: float = 0.25,
        eps: float = 1e-8,
        device: torch.device | None = None,
        distribution: str = 'zinb',
    ):
        super().__init__(n_genes=n_genes, eps=eps, distribution=distribution)
        self.n_cells = int(n_cells)
        self.latent_dim = int(latent_dim)

        self.emb_log_l = nn.Embedding(self.n_cells, 1)
        self.emb_u = nn.Embedding(self.n_cells, self.latent_dim)
        self.emb_b = nn.Embedding(self.n_cells, 1)

        self.beta = nn.Parameter(torch.zeros(self.n_genes))
        init_a = _safe_logit(init_pi0) if self.distribution == 'zinb' else -20.0
        self.a = nn.Parameter(torch.full((self.n_genes,), float(init_a)))
        self.W = nn.Parameter(torch.zeros(self.n_genes, self.latent_dim))
        self.theta_unconstrained = nn.Parameter(
            torch.full((self.n_genes,), float(math.log(math.expm1(init_theta))))
        )
        self.c_raw = nn.Parameter(torch.tensor(float(init_c_raw)))

        nn.init.zeros_(self.emb_log_l.weight)
        nn.init.normal_(self.emb_u.weight, mean=0.0, std=float(init_scale_u))
        nn.init.zeros_(self.emb_b.weight)
        nn.init.normal_(self.W, mean=0.0, std=float(init_scale_u))

        if device is not None:
            self.to(device)

    def theta(self) -> torch.Tensor:
        th = F.softplus(self.theta_unconstrained) + self.eps
        th = torch.nan_to_num(th, nan=1.0, posinf=1e4, neginf=1e-4)
        return torch.clamp(th, min=1e-4, max=1e4)

    def c(self) -> torch.Tensor:
        c = -F.softplus(self.c_raw)
        c = torch.nan_to_num(c, nan=-1.0, posinf=-1e-3, neginf=-20.0)
        return torch.clamp(c, min=-20.0, max=-1e-3)

    def forward(self, cell_idx: torch.Tensor, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        u = self.emb_u(cell_idx)
        b = self.emb_b(cell_idx).squeeze(-1)
        return self._compute_shared(u=u, b=b, x=x)


class AmortizedMechanisticZINB(_MechanisticBase):
    def __init__(
        self,
        n_genes: int,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        n_hidden_layers: int = 2,
        dropout: float = 0.1,
        init_theta: float = 10.0,
        init_scale_u: float = 0.01,
        init_c_raw: float = 0.0,
        init_pi0: float = 0.25,
        eps: float = 1e-8,
        device: torch.device | None = None,
        distribution: str = 'zinb',
    ):
        super().__init__(n_genes=n_genes, eps=eps, distribution=distribution)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_hidden_layers = int(n_hidden_layers)
        self.dropout = float(dropout)

        layers = []
        in_dim = self.n_genes
        for _ in range(max(self.n_hidden_layers, 1)):
            layers.append(nn.Linear(in_dim, self.hidden_dim))
            layers.append(nn.LayerNorm(self.hidden_dim))
            layers.append(nn.GELU())
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = self.hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.u_head = nn.Linear(self.hidden_dim, self.latent_dim)
        self.b_head = nn.Linear(self.hidden_dim, 1)

        self.beta = nn.Parameter(torch.zeros(self.n_genes))
        init_a = _safe_logit(init_pi0) if self.distribution == 'zinb' else -20.0
        self.a = nn.Parameter(torch.full((self.n_genes,), float(init_a)))
        self.W = nn.Parameter(torch.zeros(self.n_genes, self.latent_dim))
        self.theta_unconstrained = nn.Parameter(
            torch.full((self.n_genes,), float(math.log(math.expm1(init_theta))))
        )
        self.c_raw = nn.Parameter(torch.tensor(float(init_c_raw)))

        nn.init.normal_(self.W, mean=0.0, std=float(init_scale_u))
        nn.init.normal_(self.u_head.weight, mean=0.0, std=float(init_scale_u))
        nn.init.zeros_(self.u_head.bias)
        nn.init.zeros_(self.b_head.weight)
        nn.init.zeros_(self.b_head.bias)

        if device is not None:
            self.to(device)

    def theta(self) -> torch.Tensor:
        th = F.softplus(self.theta_unconstrained) + self.eps
        th = torch.nan_to_num(th, nan=1.0, posinf=1e4, neginf=1e-4)
        return torch.clamp(th, min=1e-4, max=1e4)

    def c(self) -> torch.Tensor:
        c = -F.softplus(self.c_raw)
        c = torch.nan_to_num(c, nan=-1.0, posinf=-1e-3, neginf=-20.0)
        return torch.clamp(c, min=-20.0, max=-1e-3)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.to(torch.float32)
        lib = x.sum(dim=1, keepdim=True).clamp_min(1.0)
        x_norm = x / lib * 1e4
        x_feat = torch.log1p(x_norm)
        h = self.encoder(x_feat)
        u = self.u_head(h)
        b = self.b_head(h).squeeze(-1)
        return u, b

    def forward(self, cell_idx: torch.Tensor, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        del cell_idx
        u, b = self._encode(x)
        return self._compute_shared(u=u, b=b, x=x)
