from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from typing import Optional, Dict, Any, Tuple

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn import MultiheadAttention


# =========================
# Utils
# =========================

def prob(x: torch.Tensor, vocab_embedding: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    """
    Cosine-similarity logits with temperature.
    x: (B,T,D)
    vocab_embedding: (N,D)
    temp: scalar tensor
    returns: (B,T,N)
    """
    x = F.normalize(x, dim=-1)
    v = F.normalize(vocab_embedding, dim=-1)
    return (x @ v.T) / temp


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    d = x.size(0)
    return x.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()


def embedding_reg_var_cov(
    z: torch.Tensor,
    target_std: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    In-batch regularizers to mitigate embedding collapse.
    z: (N, D)
    returns: (var_loss, cov_loss)
    """
    if z is None or z.numel() == 0:
        device = z.device if z is not None else "cpu"
        t = torch.tensor(0.0, device=device)
        return t, t

    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + eps)
    var_loss = torch.mean(F.relu(target_std - std))

    n = zc.size(0)
    if n <= 1:
        cov_loss = z.new_tensor(0.0)
    else:
        cov = (zc.T @ zc) / (n - 1)
        cov_loss = (_off_diagonal(cov) ** 2).mean()

    return var_loss, cov_loss


def _subsample_rows(x: torch.Tensor, max_rows: int) -> torch.Tensor:
    if x.size(0) <= max_rows:
        return x
    idx = torch.randperm(x.size(0), device=x.device)[:max_rows]
    return x[idx]


# =========================
# Conditional LayerNorm (STRICT bounded FiLM)
# =========================

class ConditionalLayerNorm(nn.Module):
    """
    Bounded FiLM-style conditional LayerNorm:

        y = (1 + eps * tanh(gamma)) * LN(x) + eps * tanh(beta)

    - LN uses elementwise_affine=False, so all affine effect comes from FiLM.
    - Last linear layer is zero-initialized => starts as identity (gamma=0, beta=0).
    - eps controls MAX influence of city (strict limit).
    """
    def __init__(
        self,
        n_embd: int,
        cond_dim: int,
        hidden_mult: int = 2,
        film_eps: float = 0.1,
        ln_eps: float = 1e-5,
    ):
        super().__init__()
        self.n_embd = int(n_embd)
        self.cond_dim = int(cond_dim)
        self.film_eps = float(film_eps)

        self.ln = nn.LayerNorm(self.n_embd, elementwise_affine=False, eps=ln_eps)

        hidden = max(4, hidden_mult * self.cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * self.n_embd),
        )

        # zero-init last layer => start close to identity
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x:   (B,T,D) or (B,D)
        cond:(B,Dc) or (B,1,Dc)
        """
        if cond is None:
            return self.ln(x)

        if cond.dim() == 3:
            cond = cond[:, 0, :]  # (B,Dc)

        gb = self.mlp(cond)                 # (B,2D)
        gamma, beta = gb.chunk(2, dim=-1)   # (B,D), (B,D)

        # strict bounding
        gamma = self.film_eps * torch.tanh(gamma)
        beta  = self.film_eps * torch.tanh(beta)

        y = self.ln(x)

        if x.dim() == 3:
            gamma = gamma[:, None, :]
            beta  = beta[:, None, :]

        return (1.0 + gamma) * y + beta


# =========================
# Core modules
# =========================

class Expert(nn.Module):
    """Standard FFN expert."""
    def __init__(self, config: "Traj_Config"):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class SmallExpert(nn.Module):
    """Smaller residual expert for modality side streams."""
    def __init__(self, config: "Traj_Config", mult: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, mult * config.n_embd)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(mult * config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MoEFFN(nn.Module):
    """
    MoE FFN with:
      - sparse experts + shared expert
      - top-k routing
      - padding mask support (token_mask)
      - auxiliary losses (load balance + z-loss)
    NOTE: NO city conditioning here (token-only routing).
    """
    def __init__(
        self,
        config: "Traj_Config",
        n_sparse_experts: int = 8,
        top_k: int = 2,
        tau: float = 1.0,
        lb_coef: float = 0.01,
        z_coef: float = 1e-3,
        shared_scale_init: float = 0.5,
        use_shared_gate: bool = True,
        router_noise: float = 1e-2,
        capacity_factor: float = 1.25,
    ):
        super().__init__()
        self.n_sparse_experts = int(n_sparse_experts)
        self.top_k = int(top_k)
        self.tau = float(tau)
        self.lb_coef = float(lb_coef)
        self.z_coef = float(z_coef)
        self.use_shared_gate = bool(use_shared_gate)
        self.router_noise = float(router_noise)
        self.capacity_factor = float(capacity_factor)

        self.experts = nn.ModuleList([Expert(config) for _ in range(self.n_sparse_experts)])
        self.shared = Expert(config)
        self.shared_scale = nn.Parameter(torch.tensor(float(shared_scale_init)))

        if self.use_shared_gate:
            self.shared_gate = nn.Linear(config.n_embd, 1)

        self.router_ln = nn.LayerNorm(config.n_embd)
        self.router = nn.Linear(config.n_embd, self.n_sparse_experts)

    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B,T,D)
        token_mask: (B,T) bool, True for active (non-padding) tokens
        returns: (y, aux_loss)
        """
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        N = xf.size(0)

        if token_mask is None:
            active = torch.ones(N, device=xf.device, dtype=torch.bool)
        else:
            active = token_mask.reshape(-1).to(torch.bool)

        active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            y_shared = self.shared(xf) * self.shared_scale
            return y_shared.reshape(B, T, D), xf.new_tensor(0.0)

        xa = xf[active_idx]  # (Na, D)

        r = self.router(self.router_ln(xa))  # (Na,E)
        if self.training and (self.router_noise > 0):
            r = r + self.router_noise * torch.randn_like(r)

        probs = F.softmax(r / self.tau, dim=-1)  # (Na, E)

        topk_p, topk_i = torch.topk(probs, k=self.top_k, dim=-1)  # (Na,k)
        topk_p = topk_p / (topk_p.sum(dim=-1, keepdim=True) + 1e-9)

        Na = xa.size(0)
        capacity = max(1, int(self.capacity_factor * Na / self.n_sparse_experts))

        y_a = torch.zeros_like(xa)
        for e in range(self.n_sparse_experts):
            mask_e = (topk_i == e)
            idx_e = torch.nonzero(mask_e.any(dim=-1), as_tuple=False).squeeze(-1)
            if idx_e.numel() == 0:
                continue
            if idx_e.numel() > capacity:
                idx_e = idx_e[:capacity]

            out_e = self.experts[e](xa[idx_e])
            w = torch.zeros((idx_e.numel(),), device=xa.device)
            for k in range(self.top_k):
                w = w + topk_p[idx_e, k] * (topk_i[idx_e, k] == e).float()
            y_a[idx_e] = y_a[idx_e] + out_e * w[:, None]

        y_shared = self.shared(xa) * self.shared_scale
        if self.use_shared_gate:
            gate = torch.sigmoid(self.shared_gate(xa))
            y_shared = y_shared * gate
        y_a = y_a + y_shared

        y = torch.zeros_like(xf)
        y[active_idx] = y_a
        y = y.reshape(B, T, D)

        # aux loss
        importance = probs.mean(dim=0)
        top1 = topk_i[:, 0]
        load_ratio = torch.bincount(top1, minlength=self.n_sparse_experts).float()
        load_ratio = load_ratio / (load_ratio.sum() + 1e-9)

        lb_loss = (importance * load_ratio).sum() * (self.n_sparse_experts ** 2)
        z_loss = (torch.logsumexp(r, dim=-1) ** 2).mean()
        aux = self.lb_coef * lb_loss + self.z_coef * z_loss
        return y, aux


class Block(nn.Module):
    """
    - Self-attention on fused stream h
    - MoE FFN on fused stream
    - Modality residual experts on modality tokens h_poi/h_geo/h_rank
    - ONLY city usage: ConditionalLayerNorm on ln_1/ln_2 (strictly bounded)
    """
    def __init__(self, config: "Traj_Config"):
        super().__init__()

        self.use_city_film_ln = bool(getattr(config, "use_city_film_ln", True))
        film_eps = float(getattr(config, "city_film_eps", 0.1))
        hm = int(getattr(config, "city_film_hidden_mult", 2))

        if self.use_city_film_ln:
            self.ln_1 = ConditionalLayerNorm(config.n_embd, cond_dim=config.n_embd, hidden_mult=hm, film_eps=film_eps)
            self.ln_2 = ConditionalLayerNorm(config.n_embd, cond_dim=config.n_embd, hidden_mult=hm, film_eps=film_eps)
        else:
            self.ln_1 = nn.LayerNorm(config.n_embd)
            self.ln_2 = nn.LayerNorm(config.n_embd)

        self.attn = MultiheadAttention(
            num_heads=config.n_head,
            embed_dim=config.n_embd,
            dropout=getattr(config, "attn_dropout", getattr(config, "dropout", 0.0)),
            batch_first=True,
        )

        self.moe_ffn = MoEFFN(
            config,
            n_sparse_experts=getattr(config, "n_sparse_experts", 8),
            top_k=getattr(config, "top_k", 2),
            tau=getattr(config, "moe_tau", 1.0),
            lb_coef=getattr(config, "lb_coef", 0.01),
            z_coef=getattr(config, "z_coef", 1e-3),
            shared_scale_init=getattr(config, "shared_scale_init", 0.5),
            use_shared_gate=getattr(config, "use_shared_gate", True),
            router_noise=getattr(config, "router_noise", 1e-2),
            capacity_factor=getattr(config, "capacity_factor", 1.25),
        )

        self.poi_res = SmallExpert(config, mult=getattr(config, "mod_expert_mult", 2))
        self.geo_res = SmallExpert(config, mult=getattr(config, "mod_expert_mult", 2))
        self.rank_res = SmallExpert(config, mult=getattr(config, "mod_expert_mult", 2))

        self.alpha = nn.Linear(config.n_embd * 2, 3)
        nn.init.constant_(self.alpha.bias, -3.0)

        self.resid_drop = nn.Dropout(getattr(config, "dropout", 0.0))

    def forward(
        self,
        h: torch.Tensor,
        time_emb: torch.Tensor,
        h_poi: torch.Tensor,
        h_geo: torch.Tensor,
        h_rank: torch.Tensor,
        attn_mask: torch.Tensor,
        pad_mask: torch.Tensor,
        city_tok: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        # Self-attn
        if self.use_city_film_ln and (city_tok is not None):
            y = self.ln_1(h, city_tok)
        else:
            y = self.ln_1(h)

        attn_out, _ = self.attn(
            y, y, y,
            key_padding_mask=pad_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        h = h + self.resid_drop(attn_out)

        # MoE FFN
        if self.use_city_film_ln and (city_tok is not None):
            h_ln2 = self.ln_2(h, city_tok)
        else:
            h_ln2 = self.ln_2(h)

        moe_out, aux = self.moe_ffn(h_ln2, token_mask=(~pad_mask))

        # modality residuals (no city)
        r_poi = self.resid_drop(self.poi_res(h_poi))
        r_geo = self.resid_drop(self.geo_res(h_geo))
        r_rank = self.resid_drop(self.rank_res(h_rank))

        # alpha gating uses ONLY (h, time_emb) without city injection
        a = torch.sigmoid(self.alpha(torch.cat([h, time_emb], dim=-1)))

        h = h + self.resid_drop(moe_out) \
            + a[..., 0:1] * r_poi + a[..., 1:2] * r_geo + a[..., 2:3] * r_rank

        return h, aux


# =========================
# Config
# =========================

@dataclass
class Traj_Config:
    # sequence length
    block_size: int = 48 * 3

    # transformer
    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 384

    # dropouts
    dropout: float = 0.2
    attn_dropout: float = 0.15

    # TRUE city dropout (sample-wise)
    use_city_meta: bool = True
    city_meta_dim: int = 47
    city_dropout: float = 0.3          # recommended 0.3~0.6 to prevent shortcut
    use_city_film_ln: bool = True
    city_film_hidden_mult: int = 2
    city_film_eps: float = 0.1         # strict bound for LN conditioning

    # MoE
    n_sparse_experts: int = 4
    top_k: int = 2
    moe_tau: float = 1.0
    lb_coef: float = 0.01
    z_coef: float = 1e-3
    shared_scale_init: float = 0.5
    use_shared_gate: bool = True
    router_noise: float = 1e-2
    capacity_factor: float = 1.25
    mod_expert_mult: int = 2

    # encoder cross layers
    encoder_cross_layers: int = 2
    encoder_use_cross: bool = True
    encoder_dcn_low_rank: int = 64
    encoder_cross_resid_init: float = -3.0  # sigmoid(init) ~ 0.05

    # embedding reg knobs (optional)
    emb_var_coef: float = 0.0
    emb_cov_coef: float = 0.0
    emb_reg_weight: float = 0.0
    emb_reg_max_samples: int = 4096
    emb_reg_target_std: float = 1.0

    # aux loss toggle
    add_aux_loss: bool = False
    aux_loss_weight: float = 1.0


# =========================
# Shared location feature encoder (NO city)
# =========================

class DCNv2Cross(nn.Module):
    """Low-rank Cross Network (DCNv2-style) returning delta (x_L - x0)."""
    def __init__(self, dim: int, num_layers: int, low_rank: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.num_layers = int(num_layers)
        self.low_rank = int(low_rank)

        self.U = nn.ParameterList([nn.Parameter(torch.empty(self.dim, self.low_rank)) for _ in range(self.num_layers)])
        self.V = nn.ParameterList([nn.Parameter(torch.empty(self.dim, self.low_rank)) for _ in range(self.num_layers)])
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(self.dim)) for _ in range(self.num_layers)])

        for u, v in zip(self.U, self.V):
            nn.init.normal_(u, mean=0.0, std=0.02)
            nn.init.normal_(v, mean=0.0, std=0.02)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for u, v, b in zip(self.U, self.V, self.bias):
            xv = x @ v
            xuv = xv @ u.T
            x = x + x0 * xuv + b
        return x - x0


class DCN(nn.Module):
    """DCNv2-style interaction block producing a delta (same dim as input)."""
    def __init__(self, dim: int, num_cross_layers: int, low_rank: int = 64):
        super().__init__()
        self.cross = DCNv2Cross(dim, num_layers=num_cross_layers, low_rank=low_rank)
        self.deep = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        self.fuse = nn.Linear(2 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dc = self.cross(x)
        dd = self.deep(x)
        return self.fuse(torch.cat([dc, dd], dim=-1))


class Vocab_emb(nn.Module):
    """
    Shared encoder for token-side and vocab-side location representations.
    NO city logic.
    Returns:
      encode_fields(poi, lonlat, rank) -> (e_base, e_poi, e_geo, e_rank)
    """
    def __init__(self, config: Traj_Config):
        super().__init__()
        D = config.n_embd

        self.poi_enc = nn.Sequential(
            nn.Linear(34, D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
        )
        self.geo_enc = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
        )
        self.rank_emb = nn.Embedding(9, D)
        self.rank_enc = nn.Sequential(
            nn.Linear(D, D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
        )

        # gate to fuse branches
        self.gate = nn.Linear(3 * D, 3)

        self.use_cross = bool(getattr(config, "encoder_use_cross", True))
        if self.use_cross:
            self.dcn = DCN(
                D,
                num_cross_layers=int(getattr(config, "encoder_cross_layers", 2)),
                low_rank=int(getattr(config, "encoder_dcn_low_rank", 64)),
            )
            self.cross_resid_logit = nn.Parameter(torch.tensor(float(getattr(config, "encoder_cross_resid_init", -3.0))))
        self.out_ln = nn.LayerNorm(D)

    def encode_fields(
        self,
        poi_feature: torch.Tensor,
        lon_lat: torch.Tensor,
        rank: torch.Tensor,
        city_meta: Optional[torch.Tensor] = None,  # kept for interface compatibility; ignored
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = poi_feature.shape[:-1]

        poi2 = poi_feature.reshape(-1, 34)
        geo2 = lon_lat.reshape(-1, 2)
        rk2 = rank.reshape(-1)
        if rk2.dtype.is_floating_point:
            rk2 = rk2.round()
        rk2 = rk2.clamp(0, 8).to(torch.long)

        e_poi = self.poi_enc(poi2)
        e_geo = self.geo_enc(geo2)
        e_rank = self.rank_enc(self.rank_emb(rk2))

        g_in = torch.cat([e_poi, e_geo, e_rank], dim=-1)
        w = F.softmax(self.gate(g_in), dim=-1)

        e_base = w[:, 0:1] * e_poi + w[:, 1:2] * e_geo + w[:, 2:3] * e_rank

        if self.use_cross:
            scale = torch.sigmoid(self.cross_resid_logit)
            e_base = e_base + scale * self.dcn(e_base)

        e_base = self.out_ln(e_base)

        e_base = e_base.reshape(*orig_shape, -1)
        e_poi = e_poi.reshape(*orig_shape, -1)
        e_geo = e_geo.reshape(*orig_shape, -1)
        e_rank = e_rank.reshape(*orig_shape, -1)
        return e_base, e_poi, e_geo, e_rank

    def forward_from_fields(
        self,
        poi_feature: torch.Tensor,
        lon_lat: torch.Tensor,
        rank: torch.Tensor,
        city_meta: Optional[torch.Tensor] = None,  # ignored
    ) -> torch.Tensor:
        e_base, _, _, _ = self.encode_fields(poi_feature, lon_lat, rank, city_meta=None)
        return e_base

    def forward(self, vocab: torch.Tensor, city_meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        vocab_poi = vocab[:, :34]
        vocab_lon_lat = vocab[:, 68:70]
        vocab_rank = vocab[:, -1]
        return self.forward_from_fields(vocab_poi, vocab_lon_lat, vocab_rank, city_meta=None)


# =========================
# MoveGPT
# =========================

class MoveGPT(nn.Module):
    """
    MoveGPT with STRICT city usage:
      - city_meta -> city_tok (B,1,D) with sample-wise dropout to UNK
      - city_tok only used in ConditionalLayerNorm in each Block
      - encoder ignores city_meta
      - MoE ignores city_tok
    """
    def __init__(self, config: Traj_Config, temp: float = 0.07):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            time_embedding=nn.Embedding(48, config.n_embd),
            dow_embedding=nn.Embedding(8, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_fuse=nn.LayerNorm(config.n_embd),
            ln_out=nn.LayerNorm(config.n_embd),
        ))

        # city meta -> token (bounded effect only through LN)
        self.city_meta_dim = int(getattr(config, "city_meta_dim", 47))
        self.city_dropout_prob = float(getattr(config, "city_dropout", 0.3))
        self.city_meta_proj = nn.Sequential(
            nn.LayerNorm(self.city_meta_dim),
            nn.Linear(self.city_meta_dim, config.n_embd),
        )
        self.unk_city = nn.Parameter(torch.zeros(1, 1, config.n_embd))

        # shared encoder
        self.vocab_base = Vocab_emb(config)

        # projections for token/vocab embeddings
        self.P_tok = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.P_voc = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.LN_tok = nn.LayerNorm(config.n_embd)
        self.LN_voc = nn.LayerNorm(config.n_embd)

        # modality LNs
        self.LN_mod_poi = nn.LayerNorm(config.n_embd)
        self.LN_mod_geo = nn.LayerNorm(config.n_embd)
        self.LN_mod_rank = nn.LayerNorm(config.n_embd)

        # heads
        self.lm_head = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.ts_head = nn.Linear(config.n_embd, 48, bias=None)

        self.pos_scale = nn.Parameter(torch.tensor(0.1))
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp), dtype=torch.float32))

        self.emb_drop = nn.Dropout(p=getattr(config, "dropout", 0.0))

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _build_city_tok(self, city_meta: Optional[torch.Tensor], B: int, device: torch.device) -> torch.Tensor:
        """
        Build (B,1,D) city token with TRUE sample-wise dropout to UNK.
        """
        if not bool(getattr(self.config, "use_city_meta", True)):
            return torch.zeros((B, 1, self.config.n_embd), device=device, dtype=torch.float32)

        if city_meta is None:
            cm = torch.zeros((B, self.city_meta_dim), device=device, dtype=torch.float32)
        else:
            cm = city_meta.to(device=device, dtype=torch.float32, non_blocking=True)
            if cm.dim() != 2 or cm.size(0) != B or cm.size(1) != self.city_meta_dim:
                raise ValueError(f"city_meta shape expected (B,{self.city_meta_dim}) got {tuple(cm.shape)}")

        city_tok = self.city_meta_proj(cm)      # (B,D)
        city_tok = city_tok[:, None, :]         # (B,1,D)

        if self.training and (self.city_dropout_prob > 0):
            keep = (torch.rand((B, 1, 1), device=device) > self.city_dropout_prob).to(city_tok.dtype)
            city_tok = keep * city_tok + (1.0 - keep) * self.unk_city.to(device=device, dtype=city_tok.dtype)

        return city_tok

    def forward(
        self,
        his: torch.Tensor,
        poi: torch.Tensor,
        ts: torch.Tensor,
        dow: torch.Tensor,
        vocab: torch.Tensor,
        device: torch.device,
        targets: Optional[torch.Tensor] = None,
        target_time: Optional[torch.Tensor] = None,
        city_meta: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:

        his = his.to(device, non_blocking=True)
        poi = poi.to(device, non_blocking=True)
        ts = ts.to(device, non_blocking=True).long()
        dow = dow.to(device, non_blocking=True).long()
        vocab = vocab.to(device, non_blocking=True)

        if targets is not None:
            targets = targets.to(device, non_blocking=True).long()
        if target_time is not None:
            target_time = target_time.to(device, non_blocking=True).long()

        B, T = his.size()
        if T > self.config.block_size:
            raise ValueError(f"seq len {T} > block_size {self.config.block_size}")

        pad_mask = (his == 0)

        # city token (only for LN)
        city_tok = self._build_city_tok(city_meta, B=B, device=device)  # (B,1,D)

        # ===== feature slicing =====
        poi_feature = poi[:, :, :34]
        lon_lat = poi[:, :, 68:70]
        rank = poi[:, :, -1].round().clamp(0, 8).to(torch.long)

        # ===== time/pos embeddings (NO city) =====
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        pos_emb = self.transformer.wpe(pos)[None, :, :]

        ts_emb = self.transformer.time_embedding(ts)
        dow_emb = self.transformer.dow_embedding(dow)

        time_emb = ts_emb + self.pos_scale * pos_emb + dow_emb
        time_emb = self.emb_drop(time_emb)

        # ===== shared encoder (NO city) =====
        e_base_tok, e_poi, e_geo, e_rank = self.vocab_base.encode_fields(
            poi_feature, lon_lat, rank, city_meta=None
        )

        e_tok = self.LN_tok(self.P_tok(e_base_tok))
        e_tok = self.emb_drop(e_tok)

        # fused stream
        h = self.transformer.ln_fuse(e_tok + time_emb)

        # modality streams (NO city)
        h_poi  = self.LN_mod_poi(e_poi + time_emb)
        h_geo  = self.LN_mod_geo(e_geo + time_emb)
        h_rank = self.LN_mod_rank(e_rank + time_emb)

        # causal mask
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(T, device=device)

        aux_total = h.new_tensor(0.0)
        for block in self.transformer.h:
            h, aux = block(h, time_emb, h_poi, h_geo, h_rank, attn_mask, pad_mask, city_tok=city_tok)
            aux_total = aux_total + aux

        h = self.transformer.ln_out(h)
        h_lm = self.lm_head(h)

        # ===== vocab-side embeddings (NO city) =====
        e_base_voc = self.vocab_base(vocab, city_meta=None)     # (N,D)
        e_voc = self.LN_voc(self.P_voc(e_base_voc))             # (N,D)

        temp = self.log_temp.exp().clamp(0.01, 1.0)
        logits = prob(h_lm, e_voc, temp=temp)
        next_time = self.ts_head(h)

        # ===== embedding regularizers (optional) =====
        var_coef = float(getattr(self.config, "emb_var_coef", 0.0))
        cov_coef = float(getattr(self.config, "emb_cov_coef", 0.0))
        reg_weight = float(getattr(self.config, "emb_reg_weight", 0.0))
        max_reg_samples = int(getattr(self.config, "emb_reg_max_samples", 4096))
        target_std = float(getattr(self.config, "emb_reg_target_std", 1.0))

        emb_reg_loss = h.new_tensor(0.0)
        if reg_weight > 0 and ((var_coef > 0) or (cov_coef > 0)):
            z_tok = e_tok.reshape(-1, e_tok.size(-1))
            valid = (~pad_mask).reshape(-1)
            z_tok = z_tok[valid]
            z_tok = _subsample_rows(z_tok, max_reg_samples)
            var_loss, cov_loss = embedding_reg_var_cov(z_tok, target_std=target_std)
            emb_reg_loss = reg_weight * (var_coef * var_loss + cov_coef * cov_loss)

        # ===== supervised loss =====
        loss_loc = None
        loss_time = None
        loss = None

        if targets is not None:
            loss_loc = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=0
            )
        if target_time is not None:
            loss_time = F.cross_entropy(
                next_time.view(-1, next_time.size(-1)),
                target_time.view(-1),
                ignore_index=-100
            )

        if (loss_loc is not None) and (loss_time is not None):
            loss = loss_loc + loss_time + emb_reg_loss
        elif loss_loc is not None:
            loss = loss_loc + emb_reg_loss
        elif loss_time is not None:
            loss = loss_time + emb_reg_loss
        else:
            loss = emb_reg_loss

        if bool(getattr(self.config, "add_aux_loss", False)):
            aux_w = float(getattr(self.config, "aux_loss_weight", 1.0))
            loss = loss + aux_w * aux_total

        out = OrderedDict()
        out["logits"] = logits
        out["stay_time"] = next_time
        out["loss"] = loss
        out["loss_loc"] = loss_loc
        out["loss_time"] = loss_time
        out["aux_loss"] = aux_total
        out["emb_reg_loss"] = emb_reg_loss
        return out

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas=(0.9, 0.98),
        eps: float = 1e-8,
    ):
        decay = set()
        no_decay = set()

        whitelist_weight_modules = (nn.Linear,)
        blacklist_weight_modules = (nn.LayerNorm, nn.Embedding)

        for mn, m in self.named_modules():
            for pn, p in m.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue
                fpn = f"{mn}.{pn}" if mn else pn

                if pn.endswith("bias"):
                    no_decay.add(fpn)
                    continue
                if isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
                    continue
                if isinstance(m, whitelist_weight_modules) and pn.endswith("weight"):
                    decay.add(fpn)
                    continue
                if p.dim() < 2:
                    no_decay.add(fpn)
                else:
                    decay.add(fpn)

        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        inter = decay & no_decay
        union = decay | no_decay
        if len(inter) != 0:
            raise RuntimeError(f"parameters {list(inter)[:10]} made it into both decay/no_decay sets!")
        if len(param_dict.keys() - union) != 0:
            missing = list(param_dict.keys() - union)
            raise RuntimeError(f"parameters {missing[:10]} were not separated into decay/no_decay sets!")

        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, eps=eps)
        return optimizer
