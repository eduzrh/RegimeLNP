"""RegimeLNP: functional-unit set encoder + spherical mode codebook + context-gated residuals."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..units import TYPE_CHOL, TYPE_HEAD, TYPE_HL, TYPE_IL, TYPE_LINKER, TYPE_PEG, TYPE_TAIL


# ---------------------------------------------------------------------------
# Pairwise 4D physicochemical bias
# ---------------------------------------------------------------------------


def pair_bias_tensor(
    p: torch.Tensor,
    weights: torch.Tensor,
    pad_mask: torch.Tensor,
    bias_mu: torch.Tensor,
    bias_sd: torch.Tensor,
) -> torch.Tensor:
    """p: [B,N,12] standardized descriptors; weights: [B,N]; pad_mask True=pad."""
    logp = p[..., 0]
    q55 = p[..., 2]
    hbd = p[..., 4]
    hba = p[..., 5]
    w = weights.clamp(min=0.0)
    b = torch.stack(
        [
            -(logp[:, :, None] - logp[:, None, :]).abs(),
            -(q55[:, :, None] * q55[:, None, :]),
            hbd[:, :, None] * hba[:, None, :] + hba[:, :, None] * hbd[:, None, :],
            torch.sqrt((w[:, :, None] * w[:, None, :]).clamp(min=0.0)),
        ],
        dim=-1,
    )
    b = (b - bias_mu.view(1, 1, 1, -1)) / bias_sd.view(1, 1, 1, -1)
    # padded entries are masked in softmax; zero them for numerical hygiene
    valid = (~pad_mask).float()
    b = b * (valid[:, :, None, None] * valid[:, None, :, None])
    return b


# ---------------------------------------------------------------------------
# Set attention blocks
# ---------------------------------------------------------------------------


class BiasedSetAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)
        # one shared H x 4 map across all L layers (paper Eq. 5-6)
        self.W_b = nn.Parameter(torch.zeros(n_heads, 4))
        nn.init.normal_(self.W_b, mean=0.0, std=0.1)

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if bias is not None:
            scores = scores + torch.einsum("buvd,hd->bhuv", bias, self.W_b)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, self.d_model)
        x = x + self.dropout(self.out(out))
        x = x + self.ffn(self.norm2(x))
        return x


class PMA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x.shape[0]
        q = self.seed.expand(B, -1, -1)
        out, _ = self.attn(q, x, x, key_padding_mask=pad_mask, need_weights=False)
        return self.norm(out.squeeze(1))


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------


class FunctionalUnitEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        use_bias: bool = True,
        use_global: bool = True,
        use_input_norm: bool = True,
        pool_skip: bool = False,
        ctx_dim: int = 0,
        rich_global_dim: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_bias = use_bias
        self.use_global = use_global
        self.use_input_norm = use_input_norm
        self.pool_skip = pool_skip
        self.phi_phys = nn.Sequential(
            nn.Linear(12, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, d_model)
        )
        self.phi_ratio = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, d_model)
        )
        self.type_emb = nn.Embedding(7, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList(
            [BiasedSetAttention(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.pma = PMA(d_model, n_heads, dropout)
        self.phi_glob = nn.Sequential(
            nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, d_model)
        )
        self.rich_global_dim = int(rich_global_dim)
        if self.rich_global_dim > 0:
            self.phi_rich = nn.Sequential(
                nn.LayerNorm(self.rich_global_dim),
                nn.Linear(self.rich_global_dim, 256), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(256, d_model), nn.SiLU(),
            )
        else:
            self.phi_rich = None
        self.fuse = nn.LayerNorm(d_model)
        self.attn_gate = nn.Parameter(torch.tensor(-6.0))
        if pool_skip:
            self.pool_proj = nn.Sequential(
                nn.Linear(7 * 12 + 7 + 5, 128), nn.SiLU(), nn.Linear(128, d_model)
            )

    def forward(
        self,
        p: torch.Tensor,
        types: torch.Tensor,
        weights: torch.Tensor,
        pad_mask: torch.Tensor,
        global_vec: Optional[torch.Tensor],
        bias_mu: torch.Tensor,
        bias_sd: torch.Tensor,
        use_global: bool = True,
        use_bias: Optional[bool] = None,
        ctx: Optional[torch.Tensor] = None,
        rich_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_il = (
            (types != TYPE_HL) & (types != TYPE_CHOL) & (types != TYPE_PEG)
        ).to(p.dtype)
        w_il = (weights * is_il).sum(dim=-1, keepdim=True)
        ratio_in = torch.stack([weights, w_il * is_il], dim=-1)
        h = self.phi_phys(p) + self.phi_ratio(ratio_in) + self.type_emb(types)
        if self.use_input_norm:
            h = self.in_norm(h)
        bias = None
        if (self.use_bias if use_bias is None else use_bias):
            bias = pair_bias_tensor(p, weights, pad_mask, bias_mu, bias_sd)
        for layer in self.layers:
            h = layer(h, bias, pad_mask)
        z_unit = self.pma(h, pad_mask)
        skip = 0.0
        if self.pool_skip:
            # Start from the type-aware pooled chemistry branch and let the
            # attention branch enter through a learned gate.  This avoids a
            # random-attention bottleneck dominating early optimisation while
            # keeping the full permutation-equivariant set encoder in the path.
            z_unit = torch.sigmoid(self.attn_gate) * z_unit
            valid = (~pad_mask).to(p.dtype)
            ww = weights * valid
            parts, mass = [], []
            for ty in range(7):
                m = ((types == ty).to(p.dtype) * valid)
                den = (weights * m).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                mean = (p * m[:, :, None] * weights[:, :, None]).sum(dim=1) / den
                parts.append(mean)
                mass.append(m.sum(dim=-1, keepdim=True))
            gvec = global_vec if (self.use_global and use_global and global_vec is not None) else torch.zeros(
                (p.shape[0], 5), device=p.device, dtype=p.dtype
            )
            # Chemistry-only pooled residual: experimental context is injected
            # exclusively through phi_ctx / the context gate in the scorer.
            skip = self.pool_proj(torch.cat(parts + mass + [gvec], dim=-1))
        rich_term = 0.0
        if self.phi_rich is not None and rich_global is not None and self.use_global and use_global:
            rich_term = self.phi_rich(rich_global)
        if self.use_global and use_global and global_vec is not None:
            z = self.fuse(z_unit + self.phi_glob(global_vec) + rich_term + skip)
        else:
            z = self.fuse(z_unit + rich_term + skip)
        return z


class MorganEncoder(nn.Module):
    """Ablation encoder: intact-lipid Morgan FP + RDKit descriptors + global branch."""

    def __init__(self, fp_dim: int, desc_dim: int, d_model: int = 128, dropout: float = 0.1, use_global: bool = True):
        super().__init__()
        self.fp_proj = nn.Sequential(
            nn.Linear(fp_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout)
        )
        self.desc_proj = nn.Sequential(
            nn.Linear(desc_dim, 192), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(192, d_model), nn.SiLU(),
        )
        self.phi_glob = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, d_model))
        self.use_global = use_global
        self.fuse = nn.LayerNorm(d_model)

    def forward(self, fp, desc, global_vec, use_global=True):
        z = self.fp_proj(fp) + self.desc_proj(desc)
        if self.use_global and use_global and global_vec is not None:
            z = z + self.phi_glob(global_vec)
        return self.fuse(z)


# ---------------------------------------------------------------------------
# Main module
# ---------------------------------------------------------------------------


class RegimeLNPModule(nn.Module):
    def __init__(
        self,
        fp_dim: int,
        desc_dim: int,
        ctx_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        mode_dim: int = 64,
        n_modes: int = 8,
        tau: float = 0.2,
        alpha_init: float = 0.0,
        dropout: float = 0.1,
        encoder_type: str = "unit",
        use_bias: bool = True,
        use_global: bool = True,
        use_input_norm: bool = True,
        pool_skip: bool = False,
        include_il_whole: bool = False,
        p_head: float = 0.3,
        rho: float = 0.25,
        mask_mode: str = "structured",
        use_modes: bool = True,
        use_context_gate: bool = True,
        beta_mmr: float = 0.5,
        lam_bal: float = 0.05,
        lam_orth: float = 0.01,
        lambda_rank: float = 1.0,
        lambda_mode: float = 0.1,
        lambda_mmr: float = 0.2,
        lambda_phys: float = 0.1,
        rank_gamma: float = 2.0,
        rank_margin: float = 1e-4,
        leaky_global: bool = False,
        rich_global_dim: int = 0,
        use_rich_global_skip: bool = False,
        use_rich_context: bool = False,
        **kw,
    ):
        super().__init__()
        self.d_model = d_model
        self.encoder_type = encoder_type
        self.include_il_whole = include_il_whole
        self.use_global = use_global
        self.use_modes = use_modes
        self.use_context_gate = use_context_gate
        self.p_head, self.rho, self.mask_mode = p_head, rho, mask_mode
        self.leaky_global = leaky_global
        self.n_modes, self.mode_dim, self.tau = n_modes, mode_dim, tau
        self.beta_mmr = beta_mmr
        self.lam_bal, self.lam_orth = lam_bal, lam_orth
        self.lambda_rank = lambda_rank
        self.lambda_mode = lambda_mode
        self.lambda_mmr = lambda_mmr
        self.lambda_phys = lambda_phys
        self.rank_gamma = rank_gamma
        self.rank_margin = rank_margin
        self.encoder_type = encoder_type

        if encoder_type == "morgan":
            self.encoder = MorganEncoder(fp_dim, desc_dim, d_model, dropout, use_global=use_global)
        else:
            self.encoder = FunctionalUnitEncoder(
                d_model, n_heads, n_layers, dropout, use_bias=use_bias, use_global=use_global,
                use_input_norm=use_input_norm, pool_skip=pool_skip, ctx_dim=ctx_dim,
                rich_global_dim=rich_global_dim,
            )

        self.phi_ctx = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.mode_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, mode_dim)
        )
        self.prototypes = nn.Parameter(torch.randn(n_modes, mode_dim) * 0.5)
        self.base_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.res_head = nn.Sequential(
            nn.Linear(d_model + mode_dim, d_model), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.gate_w = nn.Parameter(torch.zeros(n_modes, d_model))
        self.gate_b = nn.Parameter(torch.zeros(n_modes))
        nn.init.normal_(self.gate_w, mean=0.0, std=0.05)
        self.alpha_tilde = nn.Parameter(torch.tensor(float(alpha_init)))
        self.phys_head = nn.Linear(d_model, 3)
        self.norm_base = nn.LayerNorm(d_model)
        self.use_rich_global_skip = bool(use_rich_global_skip)
        self.use_rich_context = bool(use_rich_context)
        if self.use_rich_global_skip:
            self.rich_skip = nn.Linear(int(rich_global_dim) + int(ctx_dim), 1)
            nn.init.zeros_(self.rich_skip.weight)
            nn.init.zeros_(self.rich_skip.bias)

    # ------------------------------------------------------------------
    def _encode_units(self, batch: Dict, use_global: bool, mask_override=None, weights_override=None, desc_override=None):
        p = batch["unit_p"] if desc_override is None else desc_override
        types = batch["unit_types"]
        weights = batch["unit_weights"] if weights_override is None else weights_override
        mask = batch["unit_mask"] if mask_override is None else mask_override
        if self.include_il_whole:
            il_p = batch["il_unit_p"].unsqueeze(1)
            il_t = torch.full((p.shape[0], 1), TYPE_IL, dtype=torch.long, device=p.device)
            il_w = batch["il_unit_w"].unsqueeze(1)
            il_m = torch.zeros((p.shape[0], 1), dtype=torch.bool, device=p.device)
            p = torch.cat([p, il_p], dim=1)
            types = torch.cat([types, il_t], dim=1)
            weights = torch.cat([weights, il_w], dim=1)
            mask = torch.cat([mask, il_m], dim=1)
        return self.encoder(
            p, types, weights, mask, batch.get("global"),
            batch["bias_mu"], batch["bias_sd"],
            use_global=(self.use_global and use_global),
            ctx=batch.get("ctx"),
            rich_global=batch.get("rich_global"),
        )

    def encode_full(self, batch: Dict) -> torch.Tensor:
        if self.encoder_type == "morgan":
            return self.encoder(batch["il_fp"], batch["il_desc"], batch.get("global"), use_global=self.use_global)
        return self._encode_units(batch, use_global=True)

    def _mode_assignment(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = F.normalize(self.mode_proj(z), dim=-1)
        m_hat = F.normalize(self.prototypes, dim=-1)
        logits = u @ m_hat.t() / self.tau
        pi = torch.softmax(logits, dim=-1)
        return pi, u

    def _score(self, z: torch.Tensor, pi: Optional[torch.Tensor], ctx: torch.Tensor,
               rich_global: Optional[torch.Tensor] = None):
        phi = self.phi_ctx(ctx)
        s_base = self.base_head(self.norm_base(z + phi)).squeeze(-1)
        if self.use_rich_global_skip and rich_global is not None:
            s_base = s_base + self.rich_skip(torch.cat([rich_global, ctx], dim=-1)).squeeze(-1)
        if not self.use_modes:
            return s_base, s_base, None, None, phi
        m_hat = F.normalize(self.prototypes, dim=-1)
        B, K = pi.shape
        z_exp = z.unsqueeze(1).expand(B, K, -1)
        m_exp = m_hat.unsqueeze(0).expand(B, K, -1)
        delta = self.res_head(torch.cat([z_exp, m_exp], dim=-1)).squeeze(-1)
        if self.use_context_gate:
            omega = torch.tanh(phi @ self.gate_w.t() + self.gate_b)
        else:
            omega = torch.ones_like(delta)
        mixed = (pi * omega * delta).sum(dim=-1)
        alpha = torch.sigmoid(self.alpha_tilde)
        y = s_base + alpha * mixed
        return y, s_base, delta, omega, phi

    # ------------------------------------------------------------------
    def _masked_view(self, batch: Dict) -> Dict:
        B = batch["unit_p"].shape[0]
        if self.encoder_type == "morgan":
            rho = self.rho
            drop = torch.rand_like(batch["il_fp"]) < rho
            fp_mask = batch["il_fp"] * (~drop).to(batch["il_fp"].dtype)
            z = self.encoder(
                fp_mask, batch["il_desc"], batch.get("global"),
                use_global=(self.leaky_global and self.use_global),
            )
            return {"z_mask": z}

        types, orig_mask = batch["unit_types"], batch["unit_mask"]
        valid = ~orig_mask
        new_mask = orig_mask.clone()
        if self.mask_mode == "uniform":
            rnd = torch.rand_like(types, dtype=torch.float32) < self.rho
            new_mask = new_mask | (rnd & valid)
        else:
            head_like = (types == TYPE_HEAD) | (types == TYPE_IL)
            head_drop = (torch.rand(B, 1, device=types.device) < self.p_head) & head_like
            tail_helper = (
                (types == TYPE_TAIL) | (types == TYPE_HL)
                | (types == TYPE_CHOL) | (types == TYPE_PEG)
            )
            rnd = torch.rand_like(types, dtype=torch.float32) < self.rho
            new_mask = new_mask | head_drop | (rnd & tail_helper & valid)
        # keep at least one valid unit per sample
        all_masked = new_mask.all(dim=1)
        if bool(all_masked.any()):
            first_valid = valid.float().argmax(dim=1)
            rows = torch.where(all_masked)[0]
            new_mask[rows, first_valid[rows]] = False
        weights = batch["unit_weights"] * (~new_mask).to(batch["unit_weights"].dtype)
        z = self._encode_units(
            batch, use_global=(self.leaky_global and self.use_global),
            mask_override=new_mask, weights_override=weights,
        )
        return {"z_mask": z, "mask": new_mask}

    def forward(self, batch: Dict, training: bool = False) -> Dict:
        z = self.encode_full(batch)
        pi, u = self._mode_assignment(z)
        y_hat, s_base, delta, omega, phi = self._score(
            z, pi if self.use_modes else None, batch["ctx"], batch.get("rich_global"))
        out: Dict[str, torch.Tensor] = {
            "y_hat": y_hat, "s_base": s_base, "z": z, "pi": pi, "u": u,
            "delta": delta, "omega": omega,
        }
        if training and (self.lambda_mmr > 0 or self.lambda_phys > 0):
            mv = self._masked_view(batch)
            zm = mv["z_mask"]
            pi_m, u_m = self._mode_assignment(zm)
            out.update({
                "z_mask": zm,
                "pi_mask": pi_m,
                "u_mask": u_m,
                "pi_full_sg": pi.detach(),
                "u_full_sg": u.detach(),
            })
        return out

    # ------------------------------------------------------------------
    def _rank_loss(self, y_hat: torch.Tensor, batch: Dict) -> torch.Tensor:
        g = batch["group_id"]
        y = batch["y"]
        same = g[:, None] == g[None, :]
        diff = y[:, None] - y[None, :]
        eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
        valid = same & (diff > self.rank_margin) & (~eye)
        if not bool(valid.any()):
            return torch.zeros((), device=y_hat.device)
        pred_diff = y_hat[:, None] - y_hat[None, :]
        return F.softplus(-self.rank_gamma * pred_diff[valid]).mean()

    def compute_loss(self, batch: Dict, out: Dict, epoch: int = 0, n_epochs: int = 1):
        reg = F.smooth_l1_loss(out["y_hat"], batch["y"])
        rank = self._rank_loss(out["y_hat"], batch)
        logs = {"reg": float(reg.detach()), "rank": float(rank.detach())}
        total = reg + self.lambda_rank * rank

        mode_loss = torch.zeros((), device=out["z"].device)
        if self.use_modes:
            m_hat = F.normalize(self.prototypes, dim=-1)
            cos = (out["u"].unsqueeze(1) * m_hat.unsqueeze(0)).sum(-1)
            align = (out["pi"] * (1.0 - cos)).sum(-1).mean()
            pbar = out["pi"].mean(0)
            bal = (pbar * torch.log(pbar * self.n_modes + 1e-9)).sum()
            gram = m_hat @ m_hat.t()
            orth = ((gram - torch.eye(self.n_modes, device=gram.device)) ** 2).sum()
            mode_loss = align + self.lam_bal * bal + self.lam_orth * orth
            logs.update({
                "mode_align": float(align.detach()), "mode_bal": float(bal.detach()),
                "mode_orth": float(orth.detach()),
            })
            total = total + self.lambda_mode * mode_loss

        mmr = torch.zeros((), device=out["z"].device)
        phys = torch.zeros((), device=out["z"].device)
        if "z_mask" in out:
            if self.lambda_mmr > 0:
                dir_loss = 1.0 - (out["u_mask"] * out["u_full_sg"]).sum(-1).mean()
                if self.use_modes:
                    ce = -(out["pi_full_sg"] * torch.log(out["pi_mask"].clamp_min(1e-9))).sum(-1).mean()
                else:
                    ce = torch.zeros((), device=dir_loss.device)
                mmr = ce + self.beta_mmr * dir_loss
                logs.update({"mmr_ce": float(ce.detach()) if torch.is_tensor(ce) else 0.0,
                             "mmr_dir": float(dir_loss.detach())})
                total = total + self.lambda_mmr * mmr
            if self.lambda_phys > 0:
                phys = F.smooth_l1_loss(self.phys_head(out["z_mask"]), batch["phys"])
                logs["phys"] = float(phys.detach())
                total = total + self.lambda_phys * phys
        logs.update({
            "total": float(total.detach()), "mode": float(torch.as_tensor(mode_loss).detach()),
            "mmr": float(torch.as_tensor(mmr).detach()), "phys_loss": float(torch.as_tensor(phys).detach()),
        })
        return total, logs
