"""Self-contained HF-compatible Frontier Minigolfo/Golfo architecture (GolfoFrontierLM).

Extends PR #48 Cauce Lexico with modular, toggleable, strictly causal 2025-2026 frontier blocks:
- GQA-4/5, intra-document <eos> SDPA mask, Value Residual (ResFormer)
- Canon causal depthwise 1D short-conv (k=4, identity-init, <eos>-reset) before QKV & FFN
- 2-token lag smear (lag + optional lag2, <eos>-reset)
- mHC (Manifold-Constrained Hyper-Connections, S=2/4 streams with Sinkhorn doubly-stochastic mixing)
- Activations: relu2 | swiglu | xielu (trainable piecewise quadratic/exp)
- Multi-order lexical Engram: bigram + trigram + optional 4-gram hash tables (zero matmul FLOPs)
- Copy pointer with optional null-key abstention & suffix agreement features
- Fine-grained Sparse MoE (top-k/E + shared, aux-loss-free bias balancing, BF16 grouped_mm)
- Optional Hybrid Gated Linear Attention (GLA) on designated layers
- Z-loss & post-head affine logit calibration
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class GolfoFrontierConfig(PretrainedConfig):
    model_type = "golfo_frontier"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        intermediate_size: int = 2688,
        head_dim: int = 64,
        num_kv_heads: int = 4,
        pointer: int = 64,
        pointer_heads: int = 1,
        pointer_scale: float = 1.65,
        pointer_null_key: bool = False,
        pointer_suffix_feats: bool = False,
        suffix_branch: bool = False,
        suffix_v3: bool = False,
        ptr_v3: bool = False,
        rosa_layer0: bool = False,
        adaptive_output_v4: bool = False,
        pointer_dist_buckets: int = 32,
        unet_skips: bool = False,
        unet_per_channel: bool = False,
        xsa: bool = True,
        gated: bool = True,
        pairs: int = 65536,
        pair_dim: int = 64,
        dual_bigrams: bool = False,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        lex_v3_tables: int = 0,
        lex_v3_buckets: int = 131072,
        lex_v3_dim: int = 96,
        lex_v3_canon: bool = False,
        trigrams: int = 0,
        trigram_dim: int = 64,
        fourgrams: int = 0,
        fourgram_dim: int = 64,
        lag2: bool = False,
        canon_conv: bool = False,
        canon_kernel: int = 4,
        ffn_act: str = "relu2",  # "relu2", "swiglu", "xielu"
        mhc_streams: int = 1,    # 1 = standard residual, 2 or 4 = Sinkhorn doubly-stochastic mHC
        gla_layers: tuple[int, ...] = (),
        intra_doc_mask: bool = True,
        value_residual: bool = True,
        moe_layers: tuple[int, ...] = (),
        moe_experts: int = 8,
        moe_topk: int = 2,
        moe_shared: bool = True,
        moe_aux_weight: float = 0.001,
        moe_bias_balance: bool = True,
        z_loss_weight: float = 0.0,
        logit_calib: bool = False,
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kw,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kw,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.head_dim = head_dim
        self.num_attention_heads = hidden_size // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.pointer = pointer
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_null_key = pointer_null_key
        self.pointer_suffix_feats = pointer_suffix_feats
        self.suffix_branch = suffix_branch
        self.suffix_v3 = suffix_v3
        self.ptr_v3 = ptr_v3
        self.rosa_layer0 = rosa_layer0
        self.adaptive_output_v4 = adaptive_output_v4
        self.pointer_dist_buckets = pointer_dist_buckets
        self.unet_skips = unet_skips
        self.unet_per_channel = unet_per_channel
        self.xsa = xsa
        self.gated = gated
        self.pairs = pairs
        self.pair_dim = pair_dim
        self.dual_bigrams = dual_bigrams
        self.dual_pair_p1 = dual_pair_p1
        self.dual_pair_p2 = dual_pair_p2
        self.lex_v3_tables = lex_v3_tables
        self.lex_v3_buckets = lex_v3_buckets
        self.lex_v3_dim = lex_v3_dim
        self.lex_v3_canon = lex_v3_canon
        self.trigrams = trigrams
        self.trigram_dim = trigram_dim
        self.fourgrams = fourgrams
        self.fourgram_dim = fourgram_dim
        self.lag2 = lag2
        self.canon_conv = canon_conv
        self.canon_kernel = canon_kernel
        self.ffn_act = ffn_act
        self.mhc_streams = mhc_streams
        self.gla_layers = tuple(gla_layers)
        self.intra_doc_mask = intra_doc_mask
        self.value_residual = value_residual
        self.moe_layers = tuple(moe_layers)
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_shared = moe_shared
        self.moe_aux_weight = moe_aux_weight
        self.moe_bias_balance = moe_bias_balance
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """Project SxS matrix onto the Birkhoff polytope (doubly stochastic, spectral norm <= 1)."""
    m = torch.exp(logits.float() - logits.float().amax(dim=-1, keepdim=True))
    for _ in range(iters):
        m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-6)
    return m


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=4, identity-init) with strict <eos> document boundary reset."""
    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0  # offset 0 = current token (starts as exact identity)
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], doc_id: [B, T]
        b, t, d = x.shape
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = (doc_id[:, off:] == doc_id[:, :-off])
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class XIELU(nn.Module):
    """Expanded Integral of ELU (SwissAI/Apertus 2025): trainable smooth quadratic/exp activation."""
    def __init__(self, alpha_p_init: float = 0.8, alpha_n_init: float = 0.8, beta: float = 0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p_init))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n_init))))
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.alpha_p).to(x.dtype)
        an = F.softplus(self.alpha_n).to(x.dtype)
        pos = ap * x * x + self.beta * x
        neg = an * torch.expm1(x.clamp(min=-10.0, max=0.0)) - an * x + self.beta * x
        return torch.where(x > 0, pos, neg)


class SplineKANAct(nn.Module):
    """Per-channel 7-knot C1 quadratic SplineKAN (9 FP32 coeffs/channel, ReLU^2-init, @EduardGilM PR #89)."""
    def __init__(self, h: int):
        super().__init__()
        init = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)[:, None].repeat(1, h)
        self.coeff = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c, d, e, f, g, h_, i = self.coeff.float().unbind(0)
        z = x.float()
        y = z * (a + b * z.relu() + c * (-z).relu())
        y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
        y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
        y = y + h_ * (z - 3.0).relu().square() + i * (-z - 3.0).relu().square()
        return y.to(x.dtype)


class DenseFFN(nn.Module):
    def __init__(self, d: int, h: int, act: str):
        super().__init__()
        self.act_name = act
        if act == "swiglu":
            # Match parameter & FLOP count of 2-matrix FFN: 3 * d * h_swi = 2 * d * h
            h_swi = max(64, ((2 * h) // 3 // 64) * 64)
            self.up = nn.Linear(d, 2 * h_swi, bias=False)
            self.down = nn.Linear(h_swi, d, bias=False)
            self.act = None
        else:
            self.up = nn.Linear(d, h, bias=False)
            self.down = nn.Linear(h, d, bias=False)
            if act == "xielu":
                self.act = XIELU()
            elif act == "splinekan":
                self.act = SplineKANAct(h)
            else:
                self.act = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.act_name == "swiglu":
            a, b = self.up(z).chunk(2, dim=-1)
            return self.down(F.silu(a) * b)
        h = self.up(z)
        h = self.act(h) if self.act is not None else F.relu(h).square()
        return self.down(h)


class GolfoFrontierBlock(nn.Module):
    def __init__(self, c: GolfoFrontierConfig, layer_idx: int):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.d = d
        self.head_dim = c.head_dim
        self.heads = d // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0
        self.xsa = c.xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.is_gla = layer_idx in set(c.gla_layers)
        self.mhc_s = c.mhc_streams

        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated else None
        self.qkv = nn.Linear(d, d + 2 * self.kv_dim, bias=False)
        if self.is_gla:
            # Per-head scalar log-decay gate for Gated Linear Attention (bounded in [-6, -0.05])
            self.gla_decay = nn.Linear(d, self.heads, bias=False)
        else:
            self.gla_decay = None
        self.proj = nn.Linear(d, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        self.canon_a = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None

        if self.mhc_s > 1:
            # Initialize near-identity doubly stochastic residual mixing + uniform read/write
            self.mhc_res_a = nn.Parameter(torch.eye(self.mhc_s) * 2.5)
            self.mhc_pre_a = nn.Parameter(torch.zeros(self.mhc_s))
            self.mhc_post_a = nn.Parameter(torch.zeros(self.mhc_s))
            self.mhc_res_f = nn.Parameter(torch.eye(self.mhc_s) * 2.5)
            self.mhc_pre_f = nn.Parameter(torch.zeros(self.mhc_s))
            self.mhc_post_f = nn.Parameter(torch.zeros(self.mhc_s))

        self.is_moe = layer_idx in set(c.moe_layers)
        self.moe_topk = c.moe_topk
        self.moe_experts = c.moe_experts
        self.moe_shared = c.moe_shared
        self.moe_bias_balance = c.moe_bias_balance
        if self.is_moe:
            live = c.moe_topk + (1 if c.moe_shared else 0)
            assert h % live == 0, f"intermediate_size {h} must be divisible by live={live}"
            sub_h = h // live
            self.router = nn.Linear(d, c.moe_experts, bias=False)
            if c.moe_bias_balance:
                self.register_buffer("router_bias", torch.zeros(c.moe_experts))
            self.expand = nn.ModuleList(nn.Linear(d, sub_h, bias=False) for _ in range(c.moe_experts))
            self.reduce = nn.ModuleList(nn.Linear(sub_h, d, bias=False) for _ in range(c.moe_experts))
            self.shared_ffn = DenseFFN(d, sub_h, c.ffn_act) if c.moe_shared else None
            self.ffn = None
        else:
            self.router = None
            self.shared_ffn = None
            self.ffn = DenseFFN(d, h, c.ffn_act)

    def _attention(self, z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                   v0: torch.Tensor | None, attn_mask: torch.Tensor | None, doc_id: torch.Tensor):
        b, t, d = z.shape
        qkv = self.qkv(z)
        q, k, v = qkv.split([d, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if self.is_gla:
            # Exact causal parallel Gated Linear Attention (feature-mapped SiLU(q), SiLU(k), data-dependent log-decay)
            qf = F.silu(q).float()
            kf = F.silu(k_full).float() * (self.head_dim ** -0.5)
            # Negative log-decay g_t in (-4, -0.02)
            log_g = -F.softplus(self.gla_decay(z).float().transpose(1, 2) + 1.5).clamp(max=4.0)  # [B, H, T]
            cs = log_g.cumsum(dim=-1)
            diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(max=0.0)  # [B, H, T, T]
            causal = attn_mask if attn_mask is not None else torch.ones((1, 1, t, t), device=z.device, dtype=torch.bool).tril()
            decay_mat = torch.where(causal, torch.exp(diff), torch.zeros_like(diff))
            scores = (qf @ kf.transpose(-1, -2)) * decay_mat
            denom = scores.abs().sum(dim=-1, keepdim=True).clamp_min(1.0)
            a = ((scores / denom).to(v_full.dtype)) @ v_full
        else:
            if attn_mask is not None:
                a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
            else:
                a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.xsa:
            u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, d)), v0_out

    def _route_moe(self, z: torch.Tensor):
        x = z.flatten(0, 1)
        n_tok = x.size(0)
        scores = self.router(x).float()
        sel_scores = scores + self.router_bias if self.moe_bias_balance else scores
        k = self.moe_topk
        if k == 1:
            _, idx = sel_scores.max(-1)
            raw_val = scores.gather(-1, idx[:, None]).squeeze(-1)
            flat_idx = idx
            flat_x = x
            flat_w = (2.0 * raw_val.sigmoid()).to(x.dtype)
        else:
            _, top_idx = sel_scores.topk(k, dim=-1)
            raw_top = scores.gather(-1, top_idx)
            top_w = (k * raw_top.softmax(-1)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            flat_x = x.repeat_interleave(k, dim=0)
            flat_w = top_w.reshape(-1)

        load = (flat_idx[:, None] == torch.arange(self.moe_experts, device=x.device)).sum(0)
        order = flat_idx.argsort()
        sorted_x = flat_x[order]
        use_grouped = x.is_cuda and hasattr(F, "grouped_mm") and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
        if use_grouped:
            offs = load.cumsum(0, dtype=torch.int32)
            sx = sorted_x.bfloat16()
            w_up = torch.stack([m.weight for m in self.expand]).bfloat16()
            w_dn = torch.stack([m.weight for m in self.reduce]).bfloat16()
            h_mid = F.relu(F.grouped_mm(sx, w_up.mT, offs=offs)).square().bfloat16()
            sorted_y = F.grouped_mm(h_mid, w_dn.mT, offs=offs).to(x.dtype)
        else:
            chunks = sorted_x.split(load.tolist())
            outs = []
            for t_c, a_m, b_m in zip(chunks, self.expand, self.reduce):
                outs.append(t_c.new_empty((0, self.d)) if t_c.numel() == 0 else b_m(F.relu(a_m(t_c)).square()))
            sorted_y = torch.cat(outs, dim=0)

        unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
        weighted = unsorted * flat_w[:, None]
        out = weighted.view(n_tok, k, self.d).sum(dim=1) if k > 1 else weighted

        if self.moe_bias_balance:
            self._last_load = load.detach()
        balance = (scores.softmax(-1).mean(0) * (self.moe_experts * load.float() / max(1, flat_idx.numel()))).sum()
        return out.view_as(z), balance

    def _ffn_subblock(self, zn: torch.Tensor):
        if self.router is None:
            return self.ffn(zn), 0.0
        out = self.shared_ffn(zn) if self.shared_ffn is not None else 0.0
        extra, bal = self._route_moe(zn)
        return out + extra, bal

    def forward(self, x: torch.Tensor, start: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                v0: torch.Tensor | None, attn_mask: torch.Tensor | None, doc_id: torch.Tensor):
        if self.mhc_s == 1:
            x = x + self.mix.to(x.dtype) * start
            z = rms_norm(x)
            if self.canon_a is not None:
                z = self.canon_a(z, doc_id)
            a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask, doc_id)
            x = x + a_out
            zn = rms_norm(x)
            if self.canon_c is not None:
                zn = self.canon_c(zn, doc_id)
            f_out, bal = self._ffn_subblock(zn)
            return x + f_out, v0_out, bal
        else:
            # x: [B, T, S, D], start: [B, T, D]
            x = x + (self.mix.to(x.dtype) * start).unsqueeze(2)
            pre_a = F.softmax(self.mhc_pre_a.float(), dim=0).to(x.dtype)
            post_a = (self.mhc_s * F.softmax(self.mhc_post_a.float(), dim=0)).to(x.dtype)
            res_a = sinkhorn_knopp(self.mhc_res_a).to(x.dtype)
            z = rms_norm(torch.einsum("btsd,s->btd", x, pre_a))
            if self.canon_a is not None:
                z = self.canon_a(z, doc_id)
            a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask, doc_id)
            x = torch.einsum("btsd,rs->btrd", x, res_a) + a_out.unsqueeze(2) * post_a.view(1, 1, self.mhc_s, 1)

            pre_f = F.softmax(self.mhc_pre_f.float(), dim=0).to(x.dtype)
            post_f = (self.mhc_s * F.softmax(self.mhc_post_f.float(), dim=0)).to(x.dtype)
            res_f = sinkhorn_knopp(self.mhc_res_f).to(x.dtype)
            zn = rms_norm(torch.einsum("btsd,s->btd", x, pre_f))
            if self.canon_c is not None:
                zn = self.canon_c(zn, doc_id)
            f_out, bal = self._ffn_subblock(zn)
            x = torch.einsum("btsd,rs->btrd", x, res_f) + f_out.unsqueeze(2) * post_f.view(1, 1, self.mhc_s, 1)
            return x, v0_out, bal


class GolfoFrontierLM(PreTrainedModel):
    config_class = GolfoFrontierConfig
    _supports_sdpa = True

    def __init__(self, config: GolfoFrontierConfig):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None
        self.layers = nn.ModuleList(GolfoFrontierBlock(c, i) for i in range(c.num_hidden_layers))
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
        if c.adaptive_output_v4:
            assert c.pointer % c.pointer_heads == 0
            self.ptr_log_temp = nn.Parameter(torch.zeros(c.pointer_heads, dtype=torch.float32))
            self.ptr_dist_bias = nn.Parameter(torch.zeros(c.pointer_heads, c.pointer_dist_buckets, dtype=torch.float32))
            self.ptr_freq_scale = nn.Parameter(torch.zeros(c.pointer_heads, dtype=torch.float32))
            self.ptr_lex_bias_h = nn.Parameter(torch.zeros(c.pointer_heads, 3, dtype=torch.float32))
            self.suf_recency = nn.Parameter(torch.full((5,), math.log(math.expm1(0.5)), dtype=torch.float32))
            self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
            n_br = 1 + c.pointer_heads + 5
            self.gate = nn.Linear(d, n_br, bias=False)
            self.suf_v3_gate = nn.Linear(6, n_br, bias=False)
        else:
            if c.pointer_heads > 1:
                assert c.pointer % c.pointer_heads == 0
                self.pointer_head_scale = nn.Parameter(torch.full((c.pointer_heads,), float(c.pointer_scale)))
                self.pointer_mix = nn.Linear(d, c.pointer_heads, bias=False)
            self.gate = nn.Linear(d, 3 if c.suffix_branch else 1, bias=False)
            if c.suffix_v3:
                self.suf_log_w = nn.Parameter(torch.tensor([0.0, 2.08, 4.16, 6.24, 8.32, 10.40, 1.50], dtype=torch.float32))
                self.suf_decay = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
                self.suf_v3_gate = nn.Linear(6, 3, bias=False)
            if c.ptr_v3:
                self.ptr_recency = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))
                self.ptr_lex_bias = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        if c.rosa_layer0:
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        if c.unet_skips:
            if c.unet_per_channel:
                self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
            else:
                self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if c.pointer_suffix_feats:
            self.suffix_gate = nn.Parameter(torch.zeros(2))
        if c.lex_v3_tables > 0:
            primes_big = (131071, 131063, 131059, 131041)
            primes_small = (251, 241, 239, 233)
            mods = primes_small[:c.lex_v3_tables] if c.lex_v3_buckets <= 512 else tuple(min(p, c.lex_v3_buckets) for p in primes_big[:c.lex_v3_tables])
            self.lex_v3_mods = mods
            self.lex_v3_embs = nn.ModuleList(nn.Embedding(m, c.lex_v3_dim) for m in mods)
            self.lex_v3_proj = nn.Linear(c.lex_v3_tables * c.lex_v3_dim, d, bias=False)
            self.lex_v3_gates = nn.Linear(d, c.lex_v3_tables, bias=False)
            if c.lex_v3_canon:
                self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        elif c.dual_bigrams:
            half_pd = c.pair_dim // 2
            self.pairs_a = nn.Embedding(c.dual_pair_p1, half_pd)
            self.pairs_b = nn.Embedding(c.dual_pair_p2, c.pair_dim - half_pd)
            self.lexproj = nn.Linear(c.pair_dim, d, bias=False)
            self.lexgate_a = nn.Linear(d, 1, bias=False)
            self.lexgate_b = nn.Linear(d, 1, bias=False)
        elif c.pairs:
            self.pairs = nn.Embedding(c.pairs, c.pair_dim)
            self.lexproj = nn.Linear(c.pair_dim, d, bias=False)
            self.lexgate = nn.Linear(d, 1, bias=False)
        if c.trigrams:
            self.trigrams = nn.Embedding(c.trigrams, c.trigram_dim)
            self.triproj = nn.Linear(c.trigram_dim, d, bias=False)
            self.trigate = nn.Linear(d, 1, bias=False)
        if c.fourgrams:
            self.fourgrams = nn.Embedding(c.fourgrams, c.fourgram_dim)
            self.fourproj = nn.Linear(c.fourgram_dim, d, bias=False)
            self.fourgate = nn.Linear(d, 1, bias=False)
        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        pos = torch.arange(c.max_position_embeddings, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(c.max_position_embeddings, c.max_position_embeddings, dtype=torch.bool).tril(), persistent=False)
        dist_m = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        self.register_buffer("dist_mat", dist_m, persistent=False)
        self.register_buffer("log_dist_mat", torch.log1p(dist_m), persistent=False)
        if c.adaptive_output_v4:
            # 32 logarithmic relative-distance buckets (exact 0..7, log-spaced 8..max_len-1)
            nb = c.pointer_dist_buckets
            dist_l = dist_m.long()
            exact = min(8, nb)
            if nb <= exact:
                buckets = dist_l.clamp(max=nb - 1)
            else:
                max_d = max(exact + 1, c.max_position_embeddings - 1)
                ratio = torch.log(dist_l.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
                far = exact + (ratio * (nb - exact - 1)).long()
                buckets = torch.where(dist_l < exact, dist_l, far.clamp(max=nb - 1))
            self.register_buffer("dist_buckets", buckets, persistent=False)
            init_b = [0.0] + [-2.0] * c.pointer_heads + [-3.2, -2.6, -2.2, -1.8, -1.8]
            self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        elif c.suffix_branch:
            self.register_buffer("router_bias_init", torch.tensor([0.0, -2.0, -2.0], dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.zeros_(self.gate.weight)
        if c.adaptive_output_v4:
            nn.init.zeros_(self.ptr_log_temp)
            nn.init.zeros_(self.ptr_dist_bias)
            nn.init.zeros_(self.ptr_freq_scale)
            nn.init.zeros_(self.ptr_lex_bias_h)
            with torch.no_grad():
                self.suf_recency.fill_(math.log(math.expm1(0.5)))
                self.suf56_log_w.copy_(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
            nn.init.zeros_(self.suf_v3_gate.weight)
        elif c.pointer_heads > 1:
            nn.init.zeros_(self.pointer_mix.weight)
            nn.init.constant_(self.pointer_head_scale, float(c.pointer_scale))
        if c.rosa_layer0:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if c.lex_v3_tables > 0:
            for tbl in self.lex_v3_embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.zeros_(self.lex_v3_gates.weight)
        elif c.dual_bigrams:
            nn.init.zeros_(self.lexgate_a.weight)
            nn.init.zeros_(self.lexgate_b.weight)
        elif c.pairs:
            nn.init.zeros_(self.lexgate.weight)
        if c.trigrams:
            nn.init.zeros_(self.trigate.weight)
        if c.fourgrams:
            nn.init.zeros_(self.fourgate.weight)
        if c.pointer_suffix_feats:
            nn.init.zeros_(self.suffix_gate)
        if not c.adaptive_output_v4:
            if c.suffix_v3:
                with torch.no_grad():
                    self.suf_log_w.copy_(torch.tensor([0.0, 2.08, 4.16, 6.24, 8.32, 10.40, 1.50], dtype=torch.float32))
                    self.suf_decay.fill_(-2.0)
                nn.init.zeros_(self.suf_v3_gate.weight)
            if c.ptr_v3:
                with torch.no_grad():
                    self.ptr_recency.fill_(-3.0)
                nn.init.zeros_(self.ptr_lex_bias)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            if layer.ffn is not None:
                nn.init.normal_(layer.ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn is not None:
                nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.is_moe:
                for m in layer.reduce:
                    nn.init.normal_(m.weight, 0.0, res_std)
            if layer.gla_decay is not None:
                nn.init.zeros_(layer.gla_decay.weight)

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.001):
        for layer in self.layers:
            if layer.is_moe and layer.moe_bias_balance and hasattr(layer, "_last_load"):
                load = layer._last_load.float()
                expected = load.mean()
                layer.router_bias.add_(gamma * torch.sign(expected - load))

    def _suffix_features(self, ids: torch.Tensor, allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = ids.shape
        eos = self.config.eos_token_id
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        pair_eq = (ids[:, :, None] == ids[:, None, :]) & (prev1[:, :, None] == prev1[:, None, :]) & strict_prev
        cnt = pair_eq.sum(dim=-1).float()
        f1 = torch.log1p(cnt)
        next_tok = F.pad(ids[:, 1:], (0, 1), value=-1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)
        last_j = (pair_eq.long() * pos_idx[None, None, :]).argmax(dim=-1)
        ref_next = next_tok.gather(-1, last_j)
        agree = (pair_eq & (next_tok[:, None, :] == ref_next[:, :, None])).sum(dim=-1).float()
        f2 = torch.where(cnt > 0, agree / cnt.clamp_min(1.0), torch.zeros_like(cnt))
        return f1, f2

    def _causal_suffix_masks(self, ids: torch.Tensor, allowed: torch.Tensor):
        b, t = ids.shape
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        eq0 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        m1 = eq0

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(eq0) & same_prev_doc
        m3 = m2 & shift_diag(m2) & same_prev_doc
        m4 = m3 & shift_diag(m3) & same_prev_doc
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return eq0, same_prev_doc, m1, m2, m3, m4, cont_toks

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        cont_toks: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-matmul Layer-0 causal ROSA reader (trigram match, fallback to bigram, <eos>-isolated)."""
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        prio = m3.long() * ((t + 2) + pos_idx) + m2.long() * pos_idx
        best_val, best_j = prio.max(dim=-1)
        has_rosa = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
        pred_tok = cont_toks.gather(-1, best_j)
        rosa_emb = rms_norm(self.tokens(pred_tok))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _suffix_continuation(self, ids: torch.Tensor, allowed: torch.Tensor, precomp=None):
        """Causal suffix continuation (0 matmul FLOPs).

        Standard mode: parameter-free 1..4-gram exact match (1/8/64/512).
        suffix_v3 mode: learned-weight 1..6-gram + 1-skip bigram with learned recency decay and 6 match stats.
        """
        b, t = ids.shape
        eq0, same_prev_doc, m1, m2, m3, m4, cont_toks = (
            precomp if precomp is not None else self._causal_suffix_masks(ids, allowed)
        )

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        if not self.config.suffix_v3:
            w = m1.float() + 7.0 * m2.float() + 56.0 * m3.float() + 448.0 * m4.float()
            denom = w.sum(dim=-1, keepdim=True)
            has_match = denom.squeeze(-1) > 0.0
            cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1.0), torch.zeros_like(w))
            return cont_w, cont_toks, has_match, None, (m1, m2, m3)

        m5 = m4 & shift_diag(m4) & same_prev_doc
        m6 = m5 & shift_diag(m5) & same_prev_doc
        # 1-skip bigram: ids[t-2]==ids[j-2] and ids[t]==ids[j] within same doc (captures inflected stems & numbered clauses)
        m_skip = m1 & shift_diag(shift_diag(eq0)) & same_prev_doc & shift_diag(same_prev_doc)

        # Exclusive highest-order weighting with learnable log-weights + exponential recency decay
        ow = self.suf_log_w.float().clamp(-4.0, 14.0).exp()  # [7]: w1..w6, w_skip
        w_raw = (
            ow[0] * (m1 & ~m2).float()
            + ow[1] * (m2 & ~m3).float()
            + ow[2] * (m3 & ~m4).float()
            + ow[3] * (m4 & ~m5).float()
            + ow[4] * (m5 & ~m6).float()
            + ow[5] * m6.float()
            + ow[6] * (m_skip & ~m3).float()
        )
        decay_rate = F.softplus(self.suf_decay.float()) / 128.0
        rec_w = torch.exp(-decay_rate * self.dist_mat[:t, :t])[None, :, :]
        w = w_raw * rec_w
        denom = w.sum(dim=-1, keepdim=True)
        has_match = denom.squeeze(-1) > 0.0
        cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1e-12), torch.zeros_like(w))

        # 6 rich zero-FLOP match statistics for 3-way output mixer gate
        max_ord = (
            m1.any(-1).float() + m2.any(-1).float() + m3.any(-1).float()
            + m4.any(-1).float() + m5.any(-1).float() + m6.any(-1).float()
        ) / 6.0
        c1 = torch.log1p(m1.sum(dim=-1).float()) / 5.0
        c2 = torch.log1p(m2.sum(dim=-1).float()) / 4.0
        c3 = torch.log1p(m3.sum(dim=-1).float()) / 3.0
        conc = (cont_w * cont_w).sum(dim=-1)
        best_rec = (cont_w * torch.exp(-self.dist_mat[:t, :t] / 64.0)[None, :, :]).sum(dim=-1)
        v3_feats = torch.stack((max_ord, c1, c2, c3, conc, best_rec), dim=-1)  # [B, T, 6]
        return cont_w, cont_toks, has_match, v3_feats, (m1, m2, m3)

    def _suffix_branches_v4(self, ids: torch.Tensor, allowed: torch.Tensor, precomp):
        """5 separate order-specific suffix branches [1g, 2g, 3g, 4g, 5g+6g+1skip] with learned recency decay + 6 match stats."""
        b, t = ids.shape
        eq0, same_prev_doc, m1, m2, m3, m4, cont_toks = precomp

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        m5 = m4 & shift_diag(m4) & same_prev_doc
        m6 = m5 & shift_diag(m5) & same_prev_doc
        m_skip = m1 & shift_diag(shift_diag(eq0)) & same_prev_doc & shift_diag(same_prev_doc)

        # Length-invariant normalized distance (exact prefix causality at any t <= max_position_embeddings)
        dist_norm = self.dist_mat[:t, :t] / float(max(1, self.config.max_position_embeddings))
        decays = F.softplus(self.suf_recency.float())  # [5]
        ow56 = self.suf56_log_w.float().clamp(-4.0, 12.0).exp()  # [3]

        raw_list = [
            m1.float(),
            m2.float(),
            m3.float(),
            m4.float(),
            ow56[0] * (m5 & ~m6).float() + ow56[1] * m6.float() + ow56[2] * (m_skip & ~m3).float(),
        ]
        norm_list = []
        has_list = []
        for idx_k, rk in enumerate(raw_list):
            wk = rk * torch.exp(-decays[idx_k] * dist_norm)[None, :, :]
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            norm_list.append(wk)
            has_list.append(has_k)

        suf_w = torch.stack(norm_list, dim=1)       # [B, 5, T, T]
        has_suf = torch.stack(has_list, dim=-1)     # [B, T, 5]

        # 6 rich zero-FLOP match statistics fed into the 8-way router
        max_ord = (
            m1.any(-1).float() + m2.any(-1).float() + m3.any(-1).float()
            + m4.any(-1).float() + m5.any(-1).float() + m6.any(-1).float()
        ) / 6.0
        c1 = torch.log1p(m1.sum(dim=-1).float()) / 5.0
        c2 = torch.log1p(m2.sum(dim=-1).float()) / 4.0
        c3 = torch.log1p(m3.sum(dim=-1).float()) / 3.0
        conc = (norm_list[1] * norm_list[1]).sum(dim=-1)
        best_rec = (norm_list[0] * torch.exp(-self.dist_mat[:t, :t] / 64.0)[None, :, :]).sum(dim=-1)
        v3_feats = torch.stack((max_ord, c1, c2, c3, conc, best_rec), dim=-1)  # [B, T, 6]
        return suf_w, cont_toks, has_suf, v3_feats, (m1, m2, m3)

    def distributions(self, ids: torch.Tensor, aux: bool = False):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        precomp_suf = (
            self._causal_suffix_masks(ids, allowed)
            if (c.rosa_layer0 or c.adaptive_output_v4 or c.suffix_branch or c.ptr_v3)
            else None
        )

        x = rms_norm(self.tokens(ids))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        if c.lex_v3_tables > 0:
            # Table 0 keeps exact raw token IDs (preserves capitalization/punctuation);
            # Tables 1..K-1 optionally use canonical NFKC+lower+space-stripped IDs (PR #98) for 2-2.5x denser 3/4-grams!
            cid = self.canon_table[ids] if c.lex_v3_canon else ids
            cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            idxs = [
                (prev1 * 40503 + ids) % self.lex_v3_mods[0],
                (cid * 32771 + cprev1) % self.lex_v3_mods[1],
            ]
            if c.lex_v3_tables >= 3:
                idxs.append((cprev2 * 68917 + cprev1 * 31337 + cid) % self.lex_v3_mods[2])
            if c.lex_v3_tables >= 4:
                cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos) | (cprev2 == eos), eos)
                idxs.append((cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % self.lex_v3_mods[3])
            g_lex = torch.sigmoid(self.lex_v3_gates(x) - 1.5)  # [B, T, K]
            parts = [rms_norm(tbl(ix)) * g_lex[..., k:k + 1] for k, (tbl, ix) in enumerate(zip(self.lex_v3_embs, idxs))]
            x = x + self.lex_v3_proj(torch.cat(parts, dim=-1))
        elif c.dual_bigrams:
            u_idx = (65599 * ids + prev1) % c.dual_pair_p1
            v_idx = (32771 * prev1 + ids) % c.dual_pair_p2
            ea = rms_norm(self.pairs_a(u_idx)) * torch.sigmoid(self.lexgate_a(x) - 1.5)
            eb = rms_norm(self.pairs_b(v_idx)) * torch.sigmoid(self.lexgate_b(x) - 1.5)
            x = x + self.lexproj(torch.cat((ea, eb), dim=-1))
        elif c.pairs:
            p_idx = ((prev1 * 64513) ^ (ids * 92821)) % c.pairs
            extra = rms_norm(self.lexproj(rms_norm(self.pairs(p_idx))))
            x = x + extra * torch.sigmoid(self.lexgate(x) - 1.5)
        if c.trigrams or c.fourgrams:
            prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        if c.trigrams:
            t_idx = ((prev2 * 104729) ^ (prev1 * 64513) ^ (ids * 92821)) % c.trigrams
            extra3 = rms_norm(self.triproj(rms_norm(self.trigrams(t_idx))))
            x = x + extra3 * torch.sigmoid(self.trigate(x) - 2.0)
        if c.fourgrams:
            prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos) | (prev2 == eos), eos)
            f_idx = ((prev3 * 131071) ^ (prev2 * 104729) ^ (prev1 * 64513) ^ (ids * 92821)) % c.fourgrams
            extra4 = rms_norm(self.fourproj(rms_norm(self.fourgrams(f_idx))))
            x = x + extra4 * torch.sigmoid(self.fourgate(x) - 2.5)

        if c.rosa_layer0:
            x = self._rosa_layer0_inject(ids, x, precomp_suf[3], precomp_suf[4], precomp_suf[6])

        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos, sin = self.cos[:, :, :t].to(x.dtype), self.sin[:, :, :t].to(x.dtype)

        h = x if c.mhc_streams == 1 else x.unsqueeze(2).expand(b, t, c.mhc_streams, c.hidden_size).clone()
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        half_l = c.num_hidden_layers // 2
        enc_skips = []
        for idx_l, layer in enumerate(self.layers):
            if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]
            h, v0, bl = layer(h, start, cos, sin, v0, attn_mask, doc)
            if c.unet_skips and idx_l < half_l:
                enc_skips.append(h)
            if layer.is_moe:
                balance = balance + bl
                n_moe += 1
        x = rms_norm(h if c.mhc_streams == 1 else h.mean(dim=2))

        if c.adaptive_output_v4:
            suf_w, cont_toks, has_suf, v3_feats, (m1_p, m2_p, m3_p) = self._suffix_branches_v4(ids, allowed, precomp_suf)
            ph = c.pointer_heads
            pd = c.pointer // ph
            pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
            pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * (ids != eos).unsqueeze(-1).to(pcurr.dtype)
            pq_h = rms_norm(pq.view(b, t, ph, pd)).transpose(1, 2)
            pk_h = rms_norm(pkey.view(b, t, ph, pd)).transpose(1, 2)
            temps = (c.pointer_scale / math.sqrt(pd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
            sc = (pq_h @ pk_h.mT).float() * temps[None, :, None, None]
            sc = sc + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
            sc = sc + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]
            m1_s = F.pad(m1_p[:, :, :-1], (1, 0), value=False) & allowed
            m2_s = F.pad(m2_p[:, :, :-1], (1, 0), value=False) & allowed
            m3_s = F.pad(m3_p[:, :, :-1], (1, 0), value=False) & allowed
            lb = self.ptr_lex_bias_h.float()
            sc = (
                sc
                + lb[:, 0][None, :, None, None] * m1_s[:, None].float()
                + lb[:, 1][None, :, None, None] * m2_s[:, None].float()
                + lb[:, 2][None, :, None, None] * m3_s[:, None].float()
            )
            sc = sc.masked_fill(~allowed.unsqueeze(1), float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, ph, t, 1), device=sc.device, dtype=torch.float32)
                full_h = torch.cat([sc, null_col], dim=-1).softmax(-1)
                copy_h = full_h[..., :-1]
                null_h = full_h[..., -1]  # [B, H, T]
            else:
                copy_h = sc.softmax(-1)
                null_h = None

            logits = self.head(x).float()
            if c.logit_calib:
                logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

            r_logits = self.gate(x).float() + self.router_bias_init
            r_logits = r_logits + self.suf_v3_gate(v3_feats.to(self.suf_v3_gate.weight.dtype)).float()
            no_mask = torch.zeros((b, t, 1 + ph), device=ids.device, dtype=torch.bool)
            branch_mask = torch.cat([no_mask, ~has_suf], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)  # [B, T, 1 + H + 5]
            pkg_v4 = ("v4", suf_w, cont_toks, ph)
            if aux:
                return logits, copy_h, mix_probs, null_h, pkg_v4, balance / max(1, n_moe)
            return logits, copy_h, mix_probs, null_h, pkg_v4

        suf_out = self._suffix_continuation(ids, allowed, precomp=precomp_suf) if (c.suffix_branch or c.ptr_v3) else None
        ptr_bias = None
        if c.ptr_v3:
            m1_p, m2_p, m3_p = suf_out[4]
            # Shift right by 1 column: m_k[t, j-1] means ids[j] is the exact k-gram continuation of ids[t] (strictly j <= t!)
            m1_s = F.pad(m1_p[:, :, :-1], (1, 0), value=False) & allowed
            m2_s = F.pad(m2_p[:, :, :-1], (1, 0), value=False) & allowed
            m3_s = F.pad(m3_p[:, :, :-1], (1, 0), value=False) & allowed
            pb = self.ptr_lex_bias.float()
            ptr_bias = (
                -F.softplus(self.ptr_recency.float()) * self.log_dist_mat[:t, :t][None, :, :]
                + pb[0] * m1_s.float() + pb[1] * m2_s.float() + pb[2] * m3_s.float()
            )

        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0))
        if c.pointer_heads > 1:
            ph = c.pointer_heads
            pd = c.pointer // ph
            pq_h = rms_norm(pq.view(b, t, ph, pd)).transpose(1, 2)       # [B, H, T, pd]
            pk_h = rms_norm(pkey.view(b, t, ph, pd)).transpose(1, 2)     # [B, H, T, pd]
            sc = (pq_h @ pk_h.mT).float() * (self.pointer_head_scale.float().view(1, ph, 1, 1) / math.sqrt(pd))
            if ptr_bias is not None:
                sc = sc + ptr_bias.unsqueeze(1)
            sc = sc.masked_fill(~allowed.unsqueeze(1), float("-inf"))
            w_h = self.pointer_mix(x).float().softmax(dim=-1)            # [B, T, H]
            if c.pointer_null_key:
                null_col = torch.zeros((b, ph, t, 1), device=sc.device, dtype=torch.float32)
                full_h = torch.cat([sc, null_col], dim=-1).softmax(-1)
                copy_h = full_h[..., :-1]
                null_h = full_h[..., -1]                                 # [B, H, T]
                copy = torch.einsum("bth,bhtj->btj", w_h, copy_h)
                null_mass = (w_h * null_h.transpose(1, 2)).sum(dim=-1)
            else:
                copy_h = sc.softmax(-1)
                copy = torch.einsum("bth,bhtj->btj", w_h, copy_h)
                null_mass = None
        else:
            score = (rms_norm(pq) @ rms_norm(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.pointer))
            if ptr_bias is not None:
                score = score + ptr_bias
            score = score.masked_fill(~allowed, float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
                full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
                copy = full_copy[..., :-1]
                null_mass = full_copy[..., -1]
            else:
                copy = score.softmax(-1)
                null_mass = None

        logits = self.head(x).float()
        if c.logit_calib:
            logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        if c.suffix_branch:
            cont_w, cont_toks, has_match, v3_feats, _ = suf_out
            r_logits = self.gate(x).float()  # [B, T, 3]: [gen, neural_copy, suffix_cont]
            # Initialize bias favoring gen slightly at step 0: [0, -2.0, -2.0]
            r_logits = r_logits + self.router_bias_init
            if c.pointer_suffix_feats:
                f1, f2 = self._suffix_features(ids, allowed)
                suf_bonus = f1 * self.suffix_gate[0] + f2 * self.suffix_gate[1]
                r_logits = r_logits + torch.stack([torch.zeros_like(suf_bonus), torch.zeros_like(suf_bonus), suf_bonus], dim=-1)
            if c.suffix_v3 and v3_feats is not None:
                r_logits = r_logits + self.suf_v3_gate(v3_feats.to(self.suf_v3_gate.weight.dtype)).float()
            r_logits = r_logits.masked_fill(
                torch.stack([torch.zeros_like(has_match), torch.zeros_like(has_match), ~has_match], dim=-1),
                float("-inf"),
            )
            mix_probs = r_logits.softmax(dim=-1)  # [B, T, 3]
            if aux:
                return logits, copy, mix_probs, null_mass, (cont_w, cont_toks), balance / max(1, n_moe)
            return logits, copy, mix_probs, null_mass, (cont_w, cont_toks)

        gate = self.gate(x).squeeze(-1).float() - 2.0
        if c.pointer_suffix_feats:
            f1, f2 = self._suffix_features(ids, allowed)
            gate = gate + f1 * self.suffix_gate[0] + f2 * self.suffix_gate[1]

        if aux:
            return logits, copy, gate, null_mass, None, balance / max(1, n_moe)
        return logits, copy, gate, null_mass, None

    def objective(self, ids: torch.Tensor, y: torch.Tensor,
                  row_weights: torch.Tensor | None = None,
                  tok_weights: torch.Tensor | None = None,
                  global_rw_norm: bool = False):
        logits, copy, gate, null_mass, suffix_pkg, balance = self.distributions(ids, aux=True)
        log_z = logits.logsumexp(-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        if suffix_pkg is not None and len(suffix_pkg) == 4 and suffix_pkg[0] == "v4":
            _, suf_w, cont_toks, ph = suffix_pkg
            w_gen = gate[..., 0]
            w_ptr = gate[..., 1 : 1 + ph]
            w_suf = gate[..., 1 + ph :]
            if null_mass is not None:
                w_gen = w_gen + (w_ptr * null_mass.transpose(1, 2)).sum(dim=-1)
            id_eq = (ids[:, None, :] == y[:, :, None]).float()
            cont_eq = (cont_toks[:, None, :] == y[:, :, None]).float()
            p_ptr = torch.einsum("bth,bhtj,btj->bt", w_ptr, copy, id_eq)
            p_suf = torch.einsum("bts,bstj,btj->bt", w_suf, suf_w, cont_eq)
            log_p_gen = w_gen.clamp_min(1e-30).log() - ce
            log_p_cpy = (p_ptr + p_suf).clamp_min(1e-30).log()
            tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)
        else:
            match_copy = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
            if suffix_pkg is not None:
                cont_w, cont_toks = suffix_pkg
                match_suf = (cont_w * (cont_toks[:, None, :] == y[:, :, None])).sum(-1)
                w_gen, w_cpy, w_suf = gate[..., 0], gate[..., 1], gate[..., 2]
                if null_mass is not None:
                    w_gen = w_gen + w_cpy * null_mass
                log_p_gen = w_gen.clamp_min(1e-30).log() - ce
                log_p_cpy = (w_cpy * match_copy + w_suf * match_suf).clamp_min(1e-30).log()
                tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)
            elif null_mass is not None:
                p0_w = (1.0 - gate.sigmoid() + gate.sigmoid() * null_mass).clamp_min(1e-30)
                tok_nll = -torch.logaddexp(p0_w.log() - ce, F.logsigmoid(gate) + match_copy.clamp_min(1e-30).log())
            else:
                tok_nll = -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match_copy.clamp_min(1e-30).log())

        if tok_weights is not None:
            w = tok_weights.float()
            if row_weights is not None:
                w = w * row_weights[:, None].float()
            main_loss = (tok_nll * w).sum() / w.sum().clamp_min(1e-12)
        elif row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (tok_nll.mean(dim=-1) * rw).mean()
            else:
                main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if self.config.moe_layers and self.config.moe_aux_weight > 0.0:
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + self.config.z_loss_weight * log_z.square().mean()
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        logits, copy, gate, null_mass, suffix_pkg = self.distributions(input_ids, aux=False)
        if suffix_pkg is not None and len(suffix_pkg) == 4 and suffix_pkg[0] == "v4":
            _, suf_w, cont_toks, ph = suffix_pkg
            w_gen = gate[..., 0:1]
            w_ptr = gate[..., 1 : 1 + ph]
            w_suf = gate[..., 1 + ph :]
            if null_mass is not None:
                w_gen = w_gen + (w_ptr * null_mass.transpose(1, 2)).sum(dim=-1, keepdim=True)
            cpy_total = torch.einsum("bth,bhtj->btj", w_ptr, copy)
            suf_total = torch.einsum("bts,bstj->btj", w_suf, suf_w)
            probs = w_gen * logits.softmax(-1)
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, input_ids.size(1), -1), cpy_total)
            probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, input_ids.size(1), -1), suf_total)
        elif suffix_pkg is not None:
            cont_w, cont_toks = suffix_pkg
            w_gen, w_cpy, w_suf = gate[..., 0:1], gate[..., 1:2], gate[..., 2:3]
            if null_mass is not None:
                w_gen = w_gen + w_cpy * null_mass.unsqueeze(-1)
            probs = w_gen * logits.softmax(-1)
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, input_ids.size(1), -1), w_cpy * copy)
            probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, input_ids.size(1), -1), w_suf * cont_w)
        else:
            if null_mass is not None:
                p0_w = (1.0 - gate.sigmoid() + gate.sigmoid() * null_mass).clamp_min(1e-30).unsqueeze(-1)
                probs = p0_w * logits.softmax(-1)
            else:
                probs = gate.sigmoid().neg().add(1.0).unsqueeze(-1) * logits.softmax(-1)
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, input_ids.size(1), -1),
                               gate.sigmoid().unsqueeze(-1) * copy)
        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(logprobs[:, :-1].reshape(-1, logprobs.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logprobs)
