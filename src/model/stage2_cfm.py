from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t[None]
        t = t.float()
        half = self.dim // 2
        device = t.device
        if half == 0:
            return t.unsqueeze(-1)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor / keep_prob


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-4):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_value)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class GEGLUFeedForward(nn.Module):
    def __init__(self, dim: int, mult: float = 4.0, dropout: float = 0.0):
        super().__init__()
        inner = max(int(dim * mult), dim)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner * 2),
            nn.GELU(),
        )
        self.proj = nn.Linear(inner, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net[0](x)
        h = self.net[1](h)
        v, gate = h.chunk(2, dim=-1)
        h = v * F.gelu(gate)
        h = self.dropout(h)
        return self.proj(h)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads}')
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        x = x.view(b, n, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(self, q: torch.Tensor, kv: torch.Tensor | None = None) -> torch.Tensor:
        if kv is None:
            kv = q
        qh = self._reshape(self.q_proj(q))
        kh = self._reshape(self.k_proj(kv))
        vh = self._reshape(self.v_proj(kv))
        attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh)
        out = out.permute(0, 2, 1, 3).contiguous().view(q.shape[0], q.shape[1], self.dim)
        out = self.out_proj(out)
        return self.proj_drop(out)


class ResidualSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float, ffn_mult: float, layer_scale_init: float, drop_path: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        self.ls1 = LayerScale(dim, init_value=layer_scale_init)
        self.dp1 = DropPath(drop_path)

        self.ffn = GEGLUFeedForward(dim=dim, mult=ffn_mult, dropout=dropout)
        self.ls2 = LayerScale(dim, init_value=layer_scale_init)
        self.dp2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dp1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.dp2(self.ls2(self.ffn(x)))
        return x


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float, ffn_mult: float, layer_scale_init: float, drop_path: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        self.ls1 = LayerScale(dim, init_value=layer_scale_init)
        self.dp1 = DropPath(drop_path)

        self.ffn = GEGLUFeedForward(dim=dim, mult=ffn_mult, dropout=dropout)
        self.ls2 = LayerScale(dim, init_value=layer_scale_init)
        self.dp2 = DropPath(drop_path)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q + self.dp1(self.ls1(self.attn(self.norm_q(q), self.norm_kv(kv))))
        q = q + self.dp2(self.ls2(self.ffn(q)))
        return q


@dataclass
class Stage2Normalizer:
    mean: float
    std: float
    max_log: float
    target_sum: float = 1e4

    def _normalize_total(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x.float(), min=0.0)
        lib = x.sum(dim=1, keepdim=True).clamp_min(1.0)
        return x / lib * float(self.target_sum)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self._normalize_total(x)
        x_log = torch.log1p(x_norm)
        return (x_log - self.mean) / self.std

    def transform_norm_value(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Transform already-normalized expression values into Stage-2 standardized space.

        Use this for gene-level anchors that are already on the normalized
        expression scale. Unlike transform(), this function does NOT apply
        library-size normalization again.
        """
        x_norm = torch.clamp(x_norm.float(), min=0.0)
        x_log = torch.log1p(x_norm)
        return (x_log - self.mean) / self.std

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        x_log = z * self.std + self.mean
        x_log = torch.clamp(x_log, min=0.0, max=self.max_log)
        x_norm = torch.expm1(x_log)
        return torch.clamp(x_norm, min=0.0)

    def to_count_scale(self, x_norm: torch.Tensor, libsize: torch.Tensor) -> torch.Tensor:
        libsize = libsize.float().view(-1, 1).clamp_min(1.0)
        x_count = x_norm / float(self.target_sum) * libsize
        return torch.clamp(x_count, min=0.0)

    def state_dict(self) -> dict:
        return {
            'mean': float(self.mean),
            'std': float(self.std),
            'max_log': float(self.max_log),
            'target_sum': float(self.target_sum),
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> 'Stage2Normalizer':
        return cls(
            mean=float(d['mean']),
            std=float(d['std']),
            max_log=float(d['max_log']),
            target_sum=float(d.get('target_sum', 1e4)),
        )


class Stage2CFM(nn.Module):
    def __init__(
        self,
        n_genes: int,
        hidden_dim: int = 128,
        n_layers: int = 4,
        time_dim: int = 64,
        cell_type_dim: int = 32,
        gene_emb_dim: int = 32,
        n_cell_types: int | None = None,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_attention: bool = True,
        num_latents: int = 64,
        latent_self_attn: bool = True,
        use_decoder_cross_attn: bool = True,
        ffn_mult: float = 4.0,
        layer_scale_init: float = 1e-4,
        stochastic_depth: float = 0.0,
        control_residual_scale: float = 0.5,
    ):
        super().__init__()
        self.n_genes = int(n_genes)
        self.hidden_dim = int(hidden_dim)
        self.use_cell_type = n_cell_types is not None and int(n_cell_types) > 0
        self.cell_type_dim = int(cell_type_dim) if self.use_cell_type else 0
        self.use_attention = bool(use_attention)
        self.num_latents = max(int(num_latents), 1)
        self.latent_self_attn = bool(latent_self_attn)
        self.use_decoder_cross_attn = bool(use_decoder_cross_attn)
        self.control_residual_scale = float(control_residual_scale)

        self.time_emb = SinusoidalTimeEmbedding(int(time_dim))
        self.time_proj = nn.Sequential(
            nn.Linear(int(time_dim), self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        if self.use_cell_type:
            self.cell_emb = nn.Embedding(int(n_cell_types) + 1, self.cell_type_dim)
            self.cell_proj = nn.Sequential(
                nn.Linear(self.cell_type_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
        else:
            self.cell_emb = None
            self.cell_proj = None

        self.gene_emb = nn.Embedding(self.n_genes, int(gene_emb_dim))
        self.token_proj = nn.Sequential(
            nn.Linear(6 + int(gene_emb_dim), self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.control_proj = nn.Sequential(
            nn.Linear(3 + int(gene_emb_dim), self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        self.latents = nn.Parameter(torch.randn(self.num_latents, self.hidden_dim) * 0.02)
        dpr = torch.linspace(0.0, float(stochastic_depth), int(n_layers)).tolist() if int(n_layers) > 0 else []
        self.encoder_blocks = nn.ModuleList([
            ResidualCrossAttentionBlock(
                dim=self.hidden_dim,
                num_heads=int(n_heads),
                dropout=float(dropout),
                ffn_mult=float(ffn_mult),
                layer_scale_init=float(layer_scale_init),
                drop_path=float(dpr[i]),
            )
            for i in range(int(n_layers))
        ])
        self.latent_blocks = nn.ModuleList([
            ResidualSelfAttentionBlock(
                dim=self.hidden_dim,
                num_heads=int(n_heads),
                dropout=float(dropout),
                ffn_mult=float(ffn_mult),
                layer_scale_init=float(layer_scale_init),
                drop_path=float(dpr[i]),
            )
            for i in range(int(n_layers))
        ])
        self.decoder_blocks = nn.ModuleList([
            ResidualCrossAttentionBlock(
                dim=self.hidden_dim,
                num_heads=int(n_heads),
                dropout=float(dropout),
                ffn_mult=float(ffn_mult),
                layer_scale_init=float(layer_scale_init),
                drop_path=float(dpr[i]),
            )
            for i in range(int(n_layers))
        ])
        self.token_refine = nn.ModuleList([
            GEGLUFeedForward(dim=self.hidden_dim, mult=float(ffn_mult), dropout=float(dropout))
            for _ in range(int(max(n_layers - 1, 1)))
        ])
        self.token_refine_norm = nn.LayerNorm(self.hidden_dim)
        self.token_gate = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * 2),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, 1),
        )
        gene_idx = torch.arange(self.n_genes, dtype=torch.long)
        self.register_buffer('gene_index', gene_idx, persistent=False)
        self.normalizer: Stage2Normalizer | None = None
        self.register_buffer('gene_prior_z', torch.zeros(self.n_genes, dtype=torch.float32), persistent=False)

    def set_normalizer(self, normalizer: Stage2Normalizer):
        self.normalizer = normalizer

    def set_gene_prior(self, gene_prior_raw: torch.Tensor):
        if self.normalizer is None:
            raise RuntimeError('Call set_normalizer before set_gene_prior.')
        if gene_prior_raw.dim() != 1:
            raise ValueError(f'gene_prior_raw must be 1D, got {tuple(gene_prior_raw.shape)}')


        gp_z = self.normalizer.transform(gene_prior_raw.view(1, -1)).view(-1)

        # gp_z = self.normalizer.transform_norm_value(gene_prior_raw.view(1, -1)).view(-1)

        self.gene_prior_z = gp_z.detach()

    def _condition_bias(self, t: torch.Tensor, batch_size: int, device: torch.device, cell_type: torch.Tensor | None):
        bias = self.time_proj(self.time_emb(t)).unsqueeze(1)
        if self.use_cell_type:
            if cell_type is None:
                c = torch.zeros(batch_size, self.cell_type_dim, device=device, dtype=bias.dtype)
            else:
                c = self.cell_emb(cell_type.long())
            bias = bias + self.cell_proj(c).unsqueeze(1)
        return bias

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_obs: torch.Tensor,
        mask: torch.Tensor,
        cell_type: torch.Tensor | None = None,
        posterior_hint: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        anchor_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_t = x_t.float()
        x_obs = x_obs.float()
        mask = mask.float()
        if cond_mask is None:
            cond_mask = 1.0 - mask
        else:
            cond_mask = cond_mask.float()
        x_cond = x_obs * cond_mask
        x_input = x_cond + x_t * mask

        bsz, gdim = x_input.shape
        if posterior_hint is None:
            posterior_hint = torch.zeros_like(mask)
        else:
            posterior_hint = posterior_hint.float()
        if anchor_z is None:
            anchor_z = self.gene_prior_z[:gdim].to(x_input.device).view(1, gdim).expand(bsz, gdim)
        else:
            anchor_z = anchor_z.float()

        gene_idx = self.gene_index[:gdim].to(x_input.device)
        g_emb = self.gene_emb(gene_idx).unsqueeze(0).expand(bsz, gdim, -1)
        cond_bias = self._condition_bias(t=t, batch_size=bsz, device=x_input.device, cell_type=cell_type)

        token_feats = torch.stack([x_input, x_obs, mask, cond_mask, posterior_hint, anchor_z], dim=-1)
        token_h = self.token_proj(torch.cat([token_feats, g_emb], dim=-1))
        token_h = token_h + cond_bias

        control_feats = torch.stack([x_obs, cond_mask, anchor_z], dim=-1)
        control_h = self.control_proj(torch.cat([control_feats, g_emb], dim=-1))
        control_h = control_h + cond_bias

        if not self.use_attention:
            h = token_h + self.control_residual_scale * control_h
            for ff in self.token_refine:
                h = h + ff(self.token_refine_norm(h))
            v = self.out_head(self.out_norm(h)).squeeze(-1)
            return v * mask

        latents = self.latents.unsqueeze(0).expand(bsz, -1, -1)
        latents = latents + cond_bias

        for i, enc in enumerate(self.encoder_blocks):
            latents = enc(latents, token_h)
            if self.latent_self_attn:
                latents = self.latent_blocks[i](latents)
            if self.use_decoder_cross_attn:
                token_h = self.decoder_blocks[i](token_h, latents)
            else:
                pooled = latents.mean(dim=1, keepdim=True)
                token_h = token_h + pooled
            if i < len(self.token_refine):
                token_h = token_h + self.token_refine[i](self.token_refine_norm(token_h))

        gate = self.token_gate(torch.cat([token_h, control_h], dim=-1))
        h = token_h + self.control_residual_scale * gate * control_h
        v = self.out_head(self.out_norm(h)).squeeze(-1)
        return v * mask
