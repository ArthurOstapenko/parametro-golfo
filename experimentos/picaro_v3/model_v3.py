"""Self-contained HF-compatible Picaro v3 architecture (GolfoV3LM).

Grand Synthesis + Original Frontier Innovations for Minigolfo (<= 3.0e17 FLOPs, max_length=1000):
- Pair-shared MoRE (Depth-Conditioned Mixture of Reused Experts) with fused BF16 F.grouped_mm,
  per-pool 7-knot C1 Spline-KAN (wd=0), per-layer FP32 router, depth_input/depth_scale, gated shared FFN,
  exact cross-microbatch load accumulation, and dual router balance (bias + Switch aux).
- Decoupled Q/KV GQA attention with QK-Norm, RoPE, learned Soft-XSA filter, head-gated attention,
  Value Residual v0, Canon-A/C (k=4, <eos>-reset), intra-doc SDPA mask, and per-channel U-Net skips.
- MorphEmbed (exact ByteLevel+UTF-8 char 2..4-gram CSR composition) + MoS-Morph (low-rank r=64 2nd generative head).
- Super-sparse zero-matmul memory: 8-table ByteLevel-UTF8 lex_v6 (262k..524k buckets) + all-layer low-rank PLE
  + multi-depth DeepSeek Engram (incl. post_backbone pre-readout) + 2-depth causal ROSA (L0 6g + mid canonical h_{j+1}).
- Original Causal Error-Driven Fast-Weight Readout (Causal Delta-Memory inside T=1000):
  strictly causal j < t (j+1 <= t) error-vector retrieval in hidden space before LM head (0 cross-call state).
- 11-branch CopyAbstain verified adaptive output: [gen(MoS-Morph), 4-head multi-layer copy+induction ptr,
  4 exact discounted suffix orders (exact U_k/C_k + H_k), 5-6g+1skip, ByteLevel canonical suffix] with
  exact log p_gen(c_k) verification and cross-branch corroboration fed into the output router.
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def _gpt2_bytes_to_unicode() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_tokenizer_tables(tok_path: Path) -> dict[str, torch.Tensor | int]:
    """Deterministic ByteLevel UTF-8 canonical, prefix, suffix, and char 2..4-gram CSR tables."""
    obj = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = obj["model"]["vocab"]
    u2b = _gpt2_bytes_to_unicode()
    v_size = max(vocab.values()) + 1
    id2str = [""] * v_size
    for s, idx in vocab.items():
        id2str[idx] = s

    canon_map: dict[str, int] = {}
    pref_map: dict[str, int] = {}
    suf_map: dict[str, int] = {}
    suf4_map: dict[str, int] = {}
    canon_lut = torch.arange(v_size, dtype=torch.long)
    pref_lut = torch.zeros(v_size, dtype=torch.long)
    suf_lut = torch.zeros(v_size, dtype=torch.long)
    suf4_lut = torch.zeros(v_size, dtype=torch.long)

    gram_map: dict[str, int] = {"<unk>": 0}
    flat_ids: list[int] = []
    offsets: list[int] = [0]

    for i, s in enumerate(id2str):
        if i <= 1:
            canon_lut[i] = i
            flat_ids.append(0)
            offsets.append(len(flat_ids))
            continue
        raw_bytes = bytes([u2b[ch] for ch in s if ch in u2b])
        decoded = raw_bytes.decode("utf-8", errors="surrogateescape")
        normed = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold()
        if not normed:
            normed = s
        if normed not in canon_map:
            canon_map[normed] = i
        canon_lut[i] = canon_map[normed]

        p3 = normed[:3]
        if p3 not in pref_map:
            pref_map[p3] = len(pref_map) + 1
        pref_lut[i] = pref_map[p3]

        s3 = normed[-3:]
        if s3 not in suf_map:
            suf_map[s3] = len(suf_map) + 1
        suf_lut[i] = suf_map[s3]

        s4 = normed[-4:]
        if s4 not in suf4_map:
            suf4_map[s4] = len(suf4_map) + 1
        suf4_lut[i] = suf4_map[s4]

        padded = f"<{normed}>"
        grams: list[int] = []
        for n_len in (2, 3, 4):
            if len(padded) >= n_len:
                for pos in range(len(padded) - n_len + 1):
                    g = padded[pos : pos + n_len]
                    gid = gram_map.get(g)
                    if gid is None:
                        gid = len(gram_map)
                        gram_map[g] = gid
                    grams.append(gid)
        if not grams:
            grams.append(0)
        flat_ids.extend(grams)
        offsets.append(len(flat_ids))

    return {
        "canon_table": canon_lut,
        "prefix_table": pref_lut,
        "suffix_table": suf_lut,
        "suffix4_table": suf4_lut,
        "morph_flat_ids": torch.tensor(flat_ids, dtype=torch.int32),
        "morph_offsets": torch.tensor(offsets, dtype=torch.int32),
        "morph_count": len(gram_map),
        "morph_flat_len": len(flat_ids),
    }


def _top_primes_below(limit: int, k: int) -> tuple[int, ...]:
    def is_prime(n: int) -> bool:
        if n < 2 or n % 2 == 0:
            return n == 2
        d = 3
        while d * d <= n:
            if n % d == 0:
                return False
            d += 2
        return True

    out: list[int] = []
    cand = limit if limit % 2 == 1 else limit - 1
    while len(out) < k and cand >= 3:
        if is_prime(cand):
            out.append(cand)
        cand -= 2
    return tuple(out)


class GolfoV3Config(PretrainedConfig):
    model_type = "golfo_v3"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 320,
        num_hidden_layers: int = 14,
        head_dim: int = 64,
        num_attention_heads: int = 4,     # decoupled Q_dim = num_attention_heads * head_dim (e.g. 4*64=256)
        num_kv_heads: int = 2,            # decoupled KV_dim = num_kv_heads * head_dim (e.g. 2*64=128)
        # MoRE (pair-shared expert pools)
        moe_pools: int = 7,               # 7 pools across 14 layers -> 2 layers/pool (set = num_hidden_layers for unshared)
        moe_experts: int = 64,
        moe_topk: int = 3,
        moe_expert_dim: int = 256,
        moe_shared_dim: int = 448,
        moe_gated_shared: bool = True,
        moe_bias_balance: bool = True,
        moe_weighted_balance: bool = True,
        moe_aux_weight: float = 0.005,
        ffn_act: str = "splinekan",       # "splinekan" (7-knot C1) | "relu2"
        # Backbone attention & residuals
        soft_xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_skips: bool = True,
        canon_conv: bool = True,
        canon_kernel: int = 4,
        lag2: bool = True,
        intra_doc_mask: bool = True,
        # MorphEmbed + MoS-Morph + optional bottleneck head
        use_morph_embed: bool = True,
        morph_count: int = 32768,
        morph_flat_len: int = 327680,
        morph_dim: int = 64,
        use_mos_morph: bool = True,
        mos_rank: int = 64,
        head_bottleneck_dim: int = 0,     # 0 = full d->V head; e.g. 256 = d->256->V
        # Super-sparse memory (lex_v6 + PLE + multi-depth Engram + 2-depth ROSA)
        lex_tables: int = 8,
        lex_buckets: int = 262144,
        lex_dim: int = 96,
        lex_mid_inject: bool = True,
        ple_rank: int = 32,
        engram_layers: tuple[int, ...] = (4, 9),
        engram_post_backbone: bool = True,
        engram_dim: int = 32,
        engram_buckets: int = 65536,
        rosa_l0: bool = True,
        rosa_mid: bool = True,
        # Original Causal Error-Driven Fast-Weight Readout (Delta-Memory inside T=1000)
        use_delta_readout: bool = True,
        delta_dim: int = 128,
        delta_heads: int = 2,
        # Multi-layer 4-head copy+induction pointer + CopyAbstain 11-branch adaptive output
        pointer_dim: int = 128,           # 4 heads x 32 dim
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        use_induction_ptr: bool = True,   # head 3 predicts j<t -> ids[j+1]
        use_copy_abstain: bool = True,    # feed exact log p_gen(c_k) + corroboration into 2-layer router MLP
        use_canon_suffix: bool = True,    # ByteLevel canonical 1..4g suffix branch
        use_suffix_discount: bool = True, # exact absolute discount + U_k/C_k + H_k
        logit_calib: bool = True,
        z_loss_weight: float = 1e-4,
        lex_dropout: float = 0.0,
        resid_dropout: float = 0.0,
        # Standard HF fields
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
        self.head_dim = head_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.moe_pools = moe_pools
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_dim = moe_shared_dim
        self.moe_gated_shared = moe_gated_shared
        self.moe_bias_balance = moe_bias_balance
        self.moe_weighted_balance = moe_weighted_balance
        self.moe_aux_weight = moe_aux_weight
        self.ffn_act = ffn_act
        self.soft_xsa = soft_xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_skips = unet_skips
        self.canon_conv = canon_conv
        self.canon_kernel = canon_kernel
        self.lag2 = lag2
        self.intra_doc_mask = intra_doc_mask
        self.use_morph_embed = use_morph_embed
        self.morph_count = morph_count
        self.morph_flat_len = morph_flat_len
        self.morph_dim = morph_dim
        self.use_mos_morph = use_mos_morph
        self.mos_rank = mos_rank
        self.head_bottleneck_dim = head_bottleneck_dim
        self.lex_tables = lex_tables
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.lex_mid_inject = lex_mid_inject
        self.ple_rank = ple_rank
        self.engram_layers = tuple(int(x) for x in engram_layers)
        self.engram_post_backbone = engram_post_backbone
        self.engram_dim = engram_dim
        self.engram_buckets = engram_buckets
        self.rosa_l0 = rosa_l0
        self.rosa_mid = rosa_mid
        self.use_delta_readout = use_delta_readout
        self.delta_dim = delta_dim
        self.delta_heads = delta_heads
        self.pointer_dim = pointer_dim
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_dist_buckets = pointer_dist_buckets
        self.use_induction_ptr = use_induction_ptr
        self.use_copy_abstain = use_copy_abstain
        self.use_canon_suffix = use_canon_suffix
        self.use_suffix_discount = use_suffix_discount
        self.logit_calib = logit_calib
        self.z_loss_weight = z_loss_weight
        self.lex_dropout = float(lex_dropout)
        self.resid_dropout = float(resid_dropout)
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


class SplineKAN7(nn.Module):
    """Per-channel 7-knot C1 quadratic spline (knots 0, +-0.75, +-1.75, +-3.0; exact ReLU^2 at init)."""

    def __init__(self, width: int):
        super().__init__()
        init = torch.zeros(9, width, dtype=torch.float32)
        init[1] = 1.0
        self.spline_coeff = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.float()
        c = self.spline_coeff.float()
        zp = z.relu()
        zn = (-z).relu()
        out = c[0] * z + c[1] * zp.square() - c[2] * zn.square()
        out = out + c[3] * (z - 0.75).relu().square() + c[4] * (z - 1.75).relu().square() + c[5] * (z - 3.0).relu().square()
        out = out - c[6] * (-z - 0.75).relu().square() - c[7] * (-z - 1.75).relu().square() - c[8] * (-z - 3.0).relu().square()
        return out.to(x.dtype)


class CausalCanonConv(nn.Module):
    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same = F.pad(doc_id[:, off:] == doc_id[:, :-off], (off, 0), value=False)
            out = out + (shifted * same.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class ExpertPoolV3(nn.Module):
    """Shared expert pool for MoRE (reused across adjacent layer pairs -> 2x tokens/expert, 0.5x NS-3 FLOPs)."""

    def __init__(self, c: GolfoV3Config):
        super().__init__()
        e, h, d = c.moe_experts, c.moe_expert_dim, c.hidden_size
        self.e = e
        self.h = h
        self.d = d
        self.w_up = nn.Parameter(torch.empty(e, h, d))
        self.w_down = nn.Parameter(torch.empty(e, d, h))
        self.act = SplineKAN7(h) if c.ffn_act == "splinekan" else None

    @torch.compiler.disable
    def _dispatch_fallback(self, sorted_x: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        chunks = sorted_x.split(load.tolist())
        outs = []
        for ei, tc in enumerate(chunks):
            if tc.numel() == 0:
                outs.append(tc.new_empty((0, self.d)))
            else:
                hm = F.linear(tc, self.w_up[ei].to(tc.dtype))
                hm = self.act(hm) if self.act is not None else F.relu(hm).square()
                outs.append(F.linear(hm, self.w_down[ei].to(tc.dtype)))
        return torch.cat(outs, dim=0)

    def dispatch(self, x: torch.Tensor, flat_idx: torch.Tensor, top_w_flat: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        n_tok = x.size(0)
        k = flat_idx.numel() // n_tok
        order = flat_idx.argsort(stable=False)
        sorted_tok = order // k
        sorted_x = x.index_select(0, sorted_tok)
        gmm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
        use_gmm = (
            sorted_x.is_cuda
            and gmm is not None
            and (sorted_x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
            and torch.cuda.get_device_capability(sorted_x.device)[0] >= 9
        )
        if use_gmm:
            offs = load.cumsum(0, dtype=torch.int32)
            sx = sorted_x.bfloat16()
            h_mid = gmm(sx, self.w_up.bfloat16().mT, offs=offs, out_dtype=torch.bfloat16)
            h_mid = (self.act(h_mid) if self.act is not None else F.relu(h_mid).square()).bfloat16()
            sorted_y = gmm(h_mid, self.w_down.bfloat16().mT, offs=offs, out_dtype=torch.bfloat16).to(x.dtype)
        else:
            sorted_y = self._dispatch_fallback(sorted_x, load)
        sorted_y = sorted_y * top_w_flat.index_select(0, order).unsqueeze(-1).to(sorted_y.dtype)
        out = torch.zeros_like(x)
        out.index_add_(0, sorted_tok, sorted_y.to(out.dtype))
        return out


class SharedFFNV3(nn.Module):
    def __init__(self, d: int, h: int, act: str = "splinekan", gated: bool = True):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.act = SplineKAN7(h) if act == "splinekan" else None
        self.gate = nn.Linear(d, 1, bias=False) if gated else None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        hm = self.up(z)
        hm = self.act(hm) if self.act is not None else F.relu(hm).square()
        out = self.down(hm)
        if self.gate is not None:
            out = out * (2.0 * torch.sigmoid(self.gate(z)))
        return out


class EngramV3(nn.Module):
    """Lightweight context-gated multi-order DeepSeek Engram module (0 matmul FLOPs for lookups)."""

    def __init__(self, d: int, buckets: int, edim: int, eos_id: int = 1):
        super().__init__()
        self.d = d
        self.eos_id = eos_id
        self.mods = _top_primes_below(buckets, 6)
        self.embs = nn.ModuleList(nn.Embedding(m, edim) for m in self.mods)
        cat_d = 6 * edim
        self.w_k = nn.Linear(cat_d, d, bias=False)
        self.w_v = nn.Linear(cat_d, d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.dw_conv = CausalCanonConv(d, k=4)

    def forward(self, h: torch.Tensor, raw_ids: torch.Tensor, cid: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        eos = self.eos_id
        not_eos = raw_ids.ne(eos)
        t = raw_ids.size(1)
        if t > 1:
            c1 = F.pad(cid[:, :-1], (1, 0), value=eos)
            r1 = F.pad(raw_ids[:, :-1], (1, 0), value=eos)
            v1 = not_eos & F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & F.pad(not_eos[:, :-1], (1, 0), value=False)
        else:
            c1 = torch.full_like(cid, eos)
            r1 = torch.full_like(raw_ids, eos)
            v1 = torch.zeros_like(not_eos)
        if t > 2:
            c2 = F.pad(cid[:, :-2], (2, 0), value=eos)
            v2 = v1 & F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False) & F.pad(not_eos[:, :-2], (2, 0), value=False)
        else:
            c2 = torch.full_like(cid, eos)
            v2 = torch.zeros_like(not_eos)

        m1 = v1.unsqueeze(-1).to(h.dtype)
        m2 = v2.unsqueeze(-1).to(h.dtype)
        idxs = (
            ((c1 * 1_000_003) ^ (cid * 92_821 + 17)) % self.mods[0],
            ((c1 * 2_654_435_761) ^ (cid * 64_513 + 31337)) % self.mods[1],
            ((c2 * 1_000_033) ^ (c1 * 19_349_663) ^ (cid * 83_492_791)) % self.mods[2],
            ((c2 * 73_856_093) ^ (cid * 19_349_663 + 997)) % self.mods[3],
            ((r1 * 2_654_435_761) ^ (raw_ids * 1_000_003 + 131)) % self.mods[4],
            ((c2 * 32_452_843) ^ (c1 * 49_979_687) ^ (cid * 15_485_863)) % self.mods[5],
        )
        masks = (m1, m1, m2, m2, m1, m2)
        feats = [emb(ix).to(h.dtype) * mk for emb, ix, mk in zip(self.embs, idxs, masks)]
        ecat = rms_norm(torch.cat(feats, dim=-1))
        kt = self.w_k(ecat)
        vt = self.w_v(ecat)
        dot = (rms_norm(h).float() * rms_norm(kt).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(h.dtype)
        gv = alpha * vt
        gv = gv + F.silu(self.dw_conv(gv, doc_id))
        return h + gv * m1


class CausalDeltaReadout(nn.Module):
    """Original Differentiable Causal Error-Driven Fast-Weight Readout strictly within T=1000.

    At each j < t in the same doc, observes true next-token embedding e_{j+1} (j+1 <= t -> 100% causal!)
    and computes surprise vector r_j = W_val(e_{j+1}) - W_pred(x_j). Position t retrieves weighted surprise
    corrections from similar past contexts j < t with learned recency decay and null-key abstention.
    """

    def __init__(self, d: int, delta_dim: int = 128, n_heads: int = 2):
        super().__init__()
        assert delta_dim % n_heads == 0
        self.d = d
        self.delta_dim = delta_dim
        self.n_heads = n_heads
        self.hd = delta_dim // n_heads
        self.q_proj = nn.Linear(d, delta_dim, bias=False)
        self.k_proj = nn.Linear(d, delta_dim, bias=False)
        self.val_emb = nn.Linear(d, delta_dim, bias=False)
        self.pred_x = nn.Linear(d, delta_dim, bias=False)
        self.out_proj = nn.Linear(delta_dim, d, bias=False)
        self.out_gate = nn.Linear(d, 1, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        self.recency = nn.Parameter(torch.full((n_heads,), -2.0, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        tok_embs: torch.Tensor,
        ids: torch.Tensor,
        strict_same_doc: torch.Tensor,
        log_dist: torch.Tensor,
        eos_id: int,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        # e_next[:, j] = emb(ids[:, j+1]), strictly valid only when j+1 < t and ids[:, j+1] != eos
        next_ids = F.pad(ids[:, 1:], (0, 1), value=eos_id)
        e_next = rms_norm(F.embedding(next_ids, tok_embs)).to(x.dtype)
        # Surprise residual r_j at every j
        r = self.val_emb(e_next) - self.pred_x(x)  # [B, T, delta_dim]

        q = rms_norm(self.q_proj(x).view(b, t, self.n_heads, self.hd)).transpose(1, 2)  # [B, H, T, hd]
        k = rms_norm(self.k_proj(x).view(b, t, self.n_heads, self.hd)).transpose(1, 2)
        v = r.view(b, t, self.n_heads, self.hd).transpose(1, 2)

        scale = (1.5 / math.sqrt(self.hd)) * torch.exp(self.log_temp.float().clamp(-2.0, 2.0))
        sc = (q @ k.mT).float() * scale[None, :, None, None]
        sc = sc - F.softplus(self.recency.float())[None, :, None, None] * log_dist[None, None, :t, :t]

        # Valid key j must satisfy strict_same_doc[b, t, j] (i.e. j < t and same doc -> j+1 <= t!) AND next_ids[j] != eos
        valid_j = strict_same_doc & (next_ids != eos_id)[:, None, :]
        sc = sc.masked_fill(~valid_j.unsqueeze(1), float("-inf"))
        # Append null-key column so positions with no matching past error output exact 0
        null_col = torch.zeros((b, self.n_heads, t, 1), device=sc.device, dtype=torch.float32)
        attn = torch.cat([sc, null_col], dim=-1).softmax(dim=-1)[..., :-1].to(v.dtype)
        ret = (attn @ v).transpose(1, 2).reshape(b, t, self.delta_dim)
        gate = torch.sigmoid(self.out_gate(x) - 1.5).to(x.dtype)
        return x + gate * self.out_proj(ret)


class GolfoV3Block(nn.Module):
    def __init__(self, c: GolfoV3Config, layer_idx: int):
        super().__init__()
        d = c.hidden_size
        self.layer_idx = layer_idx
        self.pool_id = layer_idx * c.moe_pools // c.num_hidden_layers
        self.d = d
        self.heads = c.num_attention_heads
        self.kv_heads = c.num_kv_heads
        self.head_dim = c.head_dim
        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        assert self.heads % self.kv_heads == 0

        self.qkv = nn.Linear(d, self.q_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.q_dim, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        self.xsa_filter = nn.Parameter(torch.ones(self.heads, 1, 1)) if c.soft_xsa else None
        self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15)) if (c.value_residual and layer_idx > 0) else None
        self.canon_a = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None

        # MoRE layer-local routing + depth modulation + gated shared FFN
        self.router = nn.Linear(d, c.moe_experts, bias=False)
        self.moe_experts = c.moe_experts
        self.moe_topk = c.moe_topk
        self.moe_bias_balance = c.moe_bias_balance
        if c.moe_bias_balance:
            self.register_buffer("router_bias", torch.zeros(c.moe_experts, dtype=torch.float32))
        self.register_buffer("_load_acc", torch.zeros(c.moe_experts, dtype=torch.float32), persistent=False)
        self.depth_input = nn.Parameter(torch.zeros(d))
        self.depth_scale = nn.Parameter(torch.zeros(d))
        self.shared_ffn = SharedFFNV3(d, c.moe_shared_dim, c.ffn_act, gated=c.moe_gated_shared)

    def _attention(self, z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v0, attn_mask):
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v0_out = v if v0 is None else v0
        if self.v_lambda is not None and v0 is not None:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_att = k.repeat_interleave(rep, dim=1)
            v_att = v.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k, v
        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=True)
        if self.xsa_filter is not None:
            u = F.normalize(v_att.float(), dim=-1, eps=1e-6).to(a.dtype)
            filt = self.xsa_filter.float().clamp(0.0, 1.5).to(a.dtype)
            a = a - filt * ((a * u).sum(-1, keepdim=True) * u)
        a = a.transpose(1, 2)
        if self.gate is not None:
            g = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * g.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.q_dim)), v0_out

    def _route_more(self, zn: torch.Tensor, pool: ExpertPoolV3, tok_bal_w: torch.Tensor | None = None):
        z_in = zn + self.depth_input.to(zn.dtype)
        x = z_in.flatten(0, 1)
        with torch.autocast(x.device.type, enabled=False):
            scores = F.linear(x.float(), self.router.weight.float())
            sel = scores + self.router_bias.float() if self.moe_bias_balance else scores
            _, top_idx = sel.topk(self.moe_topk, dim=-1)
            raw_sig = scores.gather(-1, top_idx).sigmoid()
            top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            load = torch.zeros(self.moe_experts, device=x.device, dtype=torch.long).scatter_add_(
                0, flat_idx, torch.ones_like(flat_idx)
            )
            if tok_bal_w is not None and self.training:
                w_flat = tok_bal_w[:, None].expand(-1, self.moe_topk).reshape(-1)
                load_w = torch.zeros(self.moe_experts, device=x.device, dtype=torch.float32).scatter_add_(0, flat_idx, w_flat)
                w_sum = tok_bal_w.sum().clamp_min(1e-6)
                probs_sm = (scores.softmax(-1) * tok_bal_w[:, None]).sum(0) / w_sum
                balance = (probs_sm * (self.moe_experts * load_w / (w_sum * float(self.moe_topk)))).sum()
                self._load_acc.add_(load_w.detach())
            else:
                probs_sm = scores.softmax(-1).mean(0)
                balance = (probs_sm * (self.moe_experts * load.float() / max(1, flat_idx.numel()))).sum()
                if self.training:
                    self._load_acc.add_(load.detach().float())
        mixed = pool.dispatch(x, flat_idx, top_w.reshape(-1), load)
        return (1.0 + self.depth_scale.to(zn.dtype)) * mixed.view_as(zn), balance

    def forward(
        self,
        x,
        start,
        cos,
        sin,
        v0,
        attn_mask,
        doc_id,
        pool: ExpertPoolV3,
        resid_dropout: float = 0.0,
        tok_bal_w: torch.Tensor | None = None,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)
        if resid_dropout > 0.0 and self.training:
            a_out = F.dropout(a_out, p=resid_dropout, training=True)
        x = x + a_out
        zn = rms_norm(x)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        routed, bal = self._route_more(zn, pool, tok_bal_w=tok_bal_w)
        ffn_out = self.shared_ffn(zn) + routed
        if resid_dropout > 0.0 and self.training:
            ffn_out = F.dropout(ffn_out, p=resid_dropout, training=True)
        return x + ffn_out, v0_out, bal


def _token_bins(tokens: torch.Tensor) -> torch.Tensor:
    ordered, perm = tokens.sort(-1)
    groups = F.pad((ordered[:, 1:] != ordered[:, :-1]).long().cumsum(-1), (1, 0))
    return torch.empty_like(groups).scatter_(1, perm, groups)


def _log_mass(p: torch.Tensor) -> torch.Tensor:
    empty = p <= 0.0
    return p.masked_fill(empty, 1.0).log().masked_fill(empty, float("-inf"))


def _modal_features_batched(
    probs: torch.Tensor, valid: torch.Tensor, tokens: torch.Tensor, bins: torch.Tensor, dist: torch.Tensor
):
    """Vectorized no_grad modal extraction for K branches at once: probs [B, K, T, T] -> [B, T, K] each."""
    with torch.no_grad():
        b, k, t, _ = probs.shape
        index = bins[:, None, None, :].expand(b, k, t, t)
        totals = torch.zeros_like(probs).scatter_add_(-1, index, probs)
        conf, best = totals.gather(-1, index).masked_fill(~valid, 0.0).max(-1)  # [B, K, T]
        tok_k = tokens[:, None, :].expand(b, k, t)
        cand = tok_k.gather(-1, best)  # [B, K, T]
        same = valid & (tokens[:, None, None, :] == cand[..., None])
        last_dist = dist[None, None, :, :].expand(b, k, t, t).masked_fill(~same, float(t)).amin(-1)
        avail = valid.any(-1)
        rec = torch.log1p(last_dist.masked_fill(~avail, 0.0)) / math.log(1001.0)
        return (
            cand.masked_fill(~avail, 0).transpose(1, 2),
            conf.transpose(1, 2),
            rec.transpose(1, 2),
            avail.transpose(1, 2),
        )


class GolfoV3LM(PreTrainedModel):
    config_class = GolfoV3Config
    _supports_sdpa = True

    def __init__(self, config: GolfoV3Config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None

        # Persistent deterministic tokenizer tables
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("prefix_table", torch.zeros(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix_table", torch.zeros(c.vocab_size, dtype=torch.long), persistent=True)
        if c.lex_tables > 8:
            self.register_buffer("suffix4_table", torch.zeros(c.vocab_size, dtype=torch.long), persistent=True)

        # MorphEmbed + MoS-Morph
        if c.use_morph_embed:
            self.register_buffer("morph_flat_ids", torch.zeros(c.morph_flat_len, dtype=torch.int32), persistent=True)
            self.register_buffer("morph_offsets", torch.arange(c.vocab_size + 1, dtype=torch.int32), persistent=True)
            self.morph_emb = nn.Embedding(c.morph_count, c.morph_dim)
            self.morph_proj = nn.Linear(c.morph_dim, d, bias=False)
            self.head_morph_proj = nn.Linear(c.morph_dim, c.head_bottleneck_dim if c.head_bottleneck_dim > 0 else d, bias=False)
        else:
            self.morph_emb = None

        if c.use_mos_morph:
            self.mos_base = nn.Embedding(c.vocab_size, c.mos_rank)
            self.mos_proj = nn.Linear(d, c.mos_rank, bias=False)
            self.mos_gate = nn.Linear(d, 2)
            if c.use_morph_embed and c.morph_dim != c.mos_rank:
                self.mos_morph_proj = nn.Linear(c.morph_dim, c.mos_rank, bias=False)
            else:
                self.mos_morph_proj = None
        else:
            self.mos_base = None

        # Super-sparse Layer-0 lex_v6 + all-layer PLE + mid-layer re-gated injection
        if c.lex_tables > 0:
            self.lex_mods = _top_primes_below(c.lex_buckets, c.lex_tables)
            self.lex_embs = nn.ModuleList(nn.Embedding(m, c.lex_dim) for m in self.lex_mods)
            self.lex_gates = nn.Linear(d, c.lex_tables, bias=False)
            self.lex_proj = nn.Linear(c.lex_tables * c.lex_dim, d, bias=False)
            if c.lex_mid_inject:
                self.lex_mid_gates = nn.Linear(d, c.lex_tables, bias=False)
                self.lex_mid_proj = nn.Linear(c.lex_tables * c.lex_dim, d, bias=False)
            else:
                self.lex_mid_gates = None
                self.lex_mid_proj = None
            if c.ple_rank > 0:
                self.ple_down = nn.Linear(c.lex_tables * c.lex_dim, c.ple_rank, bias=False)
                self.ple_gates = nn.ModuleList(nn.Linear(d, c.ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1))
                self.ple_ups = nn.ModuleList(nn.Linear(c.ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1))
            else:
                self.ple_down = None
        else:
            self.lex_embs = None
            self.ple_down = None

        # 2-depth ROSA
        if c.rosa_l0:
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_scale = None
        if c.rosa_mid:
            self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
            self.rosa_mid_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_mid_scale = None

        # MoRE pools & transformer blocks
        self.pools = nn.ModuleList(ExpertPoolV3(c) for _ in range(c.moe_pools))
        self.layers = nn.ModuleList(GolfoV3Block(c, i) for i in range(c.num_hidden_layers))
        if c.unet_skips:
            self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))

        # Multi-depth DeepSeek Engram (backbone layers + post_backbone)
        self.engram_layer_set = set(c.engram_layers)
        self.engrams = nn.ModuleDict({
            str(li): EngramV3(d, c.engram_buckets, c.engram_dim, c.eos_token_id)
            for li in c.engram_layers
        })
        self.engram_post = (
            EngramV3(d, c.engram_buckets, c.engram_dim, c.eos_token_id)
            if c.engram_post_backbone
            else None
        )

        # Original Causal Error-Driven Fast-Weight Readout
        self.delta_readout = (
            CausalDeltaReadout(d, c.delta_dim, c.delta_heads)
            if c.use_delta_readout
            else None
        )

        # LM head (full or bottleneck)
        if c.head_bottleneck_dim > 0:
            self.head_down = nn.Linear(d, c.head_bottleneck_dim, bias=False)
            self.head = nn.Linear(c.head_bottleneck_dim, c.vocab_size, bias=False)
        else:
            self.head_down = None
            self.head = nn.Linear(d, c.vocab_size, bias=False)
        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Multi-layer 4-head Copy + Induction Pointer
        assert c.pointer_dim % c.pointer_heads == 0
        self.ptr_heads = c.pointer_heads
        self.ptr_hd = c.pointer_dim // c.pointer_heads
        self.pointer = nn.Linear(d, 3 * c.pointer_dim, bias=False)
        self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_hd), bias=False) if c.pointer_heads >= 4 else None
        self.ptr_log_temp = nn.Parameter(torch.zeros(c.pointer_heads, dtype=torch.float32))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(c.pointer_heads, c.pointer_dist_buckets, dtype=torch.float32))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(c.pointer_heads, dtype=torch.float32))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(c.pointer_heads, 3, dtype=torch.float32))

        # Suffix branches: 4 exact orders + 5-6g+1skip + optional canon_suffix = 5 or 6
        self.n_suf_branches = 6 if c.use_canon_suffix else 5
        self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), math.log(math.expm1(0.5)), dtype=torch.float32))
        self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
        if c.use_suffix_discount:
            self.suf_discount_raw = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        else:
            self.suf_discount_raw = None

        self.n_non_gen = self.ptr_heads + self.n_suf_branches
        n_total_br = 1 + self.n_non_gen
        n_suf_stats = 14 if c.use_suffix_discount else 6
        if c.use_copy_abstain:
            # Inputs: x [d] + suf_stats [14/6] + (conf, rec, agree, verify_logp) * n_non_gen + z_norm [1]
            in_r = d + n_suf_stats + 4 * self.n_non_gen + 1
            self.abstain_router = nn.Sequential(
                nn.Linear(in_r, 64),
                nn.SiLU(),
                nn.Linear(64, n_total_br),
            )
            self.gate = None
            self.suf_feat_gate = None
        else:
            self.abstain_router = None
            self.gate = nn.Linear(d, n_total_br, bias=False)
            self.suf_feat_gate = nn.Linear(n_suf_stats, n_total_br, bias=False)

        # Non-persistent geometric buffers
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        dist_m = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        self.register_buffer("dist_mat", dist_m, persistent=False)
        self.register_buffer("log_dist_mat", torch.log1p(dist_m), persistent=False)
        nb = c.pointer_dist_buckets
        dl = dist_m.long()
        exact = min(8, nb)
        max_d = max(exact + 1, max_len - 1)
        ratio = torch.log(dl.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
        far = exact + (ratio * (nb - exact - 1)).long()
        self.register_buffer("dist_buckets", torch.where(dl < exact, dl, far.clamp(max=nb - 1)), persistent=False)
        init_b = [0.0] + [-2.2] * self.ptr_heads + [-3.2, -2.6, -2.2, -1.8, -1.8] + ([-2.2] if c.use_canon_suffix else [])
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def load_tokenizer_tables(self, tok_path: Path):
        tbls = build_tokenizer_tables(tok_path)
        self.canon_table.copy_(tbls["canon_table"].to(self.canon_table.device))
        self.prefix_table.copy_(tbls["prefix_table"].to(self.prefix_table.device))
        self.suffix_table.copy_(tbls["suffix_table"].to(self.suffix_table.device))
        if hasattr(self, "suffix4_table"):
            self.suffix4_table.copy_(tbls["suffix4_table"].to(self.suffix4_table.device))
        if self.morph_emb is not None:
            fl = tbls["morph_flat_ids"].to(self.morph_flat_ids.device)
            of = tbls["morph_offsets"].to(self.morph_offsets.device)
            assert fl.numel() <= self.morph_flat_ids.numel(), (fl.numel(), self.morph_flat_ids.numel())
            self.morph_flat_ids.zero_()
            self.morph_flat_ids[: fl.numel()].copy_(fl)
            self.morph_offsets.copy_(of)

    @torch.no_grad()
    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    m.bias.zero_()
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        if self.head_down is not None:
            nn.init.normal_(self.head_down.weight, 0.0, 0.02 / math.sqrt(c.hidden_size))
        if self.morph_emb is not None:
            nn.init.normal_(self.morph_proj.weight, 0.0, 0.007 / math.sqrt(c.morph_dim))
            nn.init.normal_(self.head_morph_proj.weight, 0.0, 0.007 / math.sqrt(c.morph_dim))
        if self.mos_base is not None:
            nn.init.normal_(self.mos_base.weight, 0.0, 0.007)
            nn.init.normal_(self.mos_proj.weight, 0.0, 0.02 / math.sqrt(c.hidden_size))
            self.mos_gate.weight.zero_()
            self.mos_gate.bias[1] = -2.0
        if self.lex_embs is not None:
            for tbl in self.lex_embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            self.lex_gates.weight.zero_()
            if self.lex_mid_gates is not None:
                self.lex_mid_gates.weight.zero_()
            if self.ple_down is not None:
                for g, u in zip(self.ple_gates, self.ple_ups):
                    g.weight.zero_()
                    nn.init.normal_(u.weight, 0.0, 0.005 / math.sqrt(c.num_hidden_layers))
        if self.rosa_scale is not None:
            self.rosa_scale.data.zero_()
            self.rosa_gate.weight.zero_()
        if self.rosa_mid_scale is not None:
            self.rosa_mid_scale.data.zero_()
            self.rosa_mid_gate.weight.zero_()
        if self.delta_readout is not None:
            self.delta_readout.out_proj.weight.zero_()
            self.delta_readout.out_gate.weight.zero_()
        for pool in self.pools:
            nn.init.normal_(pool.w_up, 0.0, 0.02)
            nn.init.normal_(pool.w_down, 0.0, res_std)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn.gate is not None:
                layer.shared_ffn.gate.weight.zero_()
            layer.depth_input.data.zero_()
            layer.depth_scale.data.zero_()
        if self.abstain_router is not None:
            nn.init.normal_(self.abstain_router[-1].weight, 0.0, 0.01)
            self.abstain_router[-1].bias.data.copy_(self.router_bias_init)
        else:
            self.gate.weight.zero_()
            self.suf_feat_gate.weight.zero_()

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.005):
        if gamma <= 0.0:
            return
        for layer in self.layers:
            if layer.moe_bias_balance:
                load = layer._load_acc.float()
                if load.sum() > 0:
                    expected = load.mean()
                    layer.router_bias.add_(gamma * torch.sign(expected - load))
                layer._load_acc.zero_()

    def _compose_embeddings(self):
        tok_w = self.tokens.weight
        head_w = self.head.weight
        mos_w = self.mos_base.weight if self.mos_base is not None else None
        if self.morph_emb is not None:
            m = F.embedding_bag(
                self.morph_flat_ids,
                self.morph_emb.weight,
                self.morph_offsets,
                mode="mean",
                include_last_offset=True,
            )
            tok_w = tok_w + self.morph_proj(m)
            head_w = head_w + self.head_morph_proj(m)
            if mos_w is not None:
                mos_m = self.mos_morph_proj(m) if self.mos_morph_proj is not None else m
                mos_w = mos_w + mos_m
        return tok_w, head_w, mos_w

    def _causal_masks(self, ids: torch.Tensor, cid: torch.Tensor, allowed: torch.Tensor):
        t = ids.size(1)
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)

        def shift_d(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_d(allowed)
        m1 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        m2 = m1 & shift_d(m1) & same_prev_doc
        m3 = m2 & shift_d(m2) & same_prev_doc
        m4 = m3 & shift_d(m3) & same_prev_doc
        m5 = m4 & shift_d(m4) & same_prev_doc
        m6 = m5 & shift_d(m5) & same_prev_doc
        m_skip = m1 & shift_d(shift_d(m1)) & same_prev_doc & shift_d(same_prev_doc)

        cm1 = (cid[:, :, None] == cid[:, None, :]) & strict_prev
        cm2 = cm1 & shift_d(cm1) & same_prev_doc
        cm3 = cm2 & shift_d(cm2) & same_prev_doc
        cm4 = cm3 & shift_d(cm3) & same_prev_doc
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return strict_prev, (m1, m2, m3, m4, m5, m6, m_skip), (cm1, cm2, cm3, cm4), cont_toks

    def _rosa_l0_inject(self, x_emb, tok_w, ms, cont_toks):
        _, m2, m3, m4, m5, m6, _ = ms
        t = x_emb.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=x_emb.device, dtype=torch.long)[None, None, :]
            s = t + 2
            prio = (
                m6.long() * (4 * s + pos_idx)
                + m5.long() * (3 * s + pos_idx)
                + m4.long() * (2 * s + pos_idx)
                + m3.long() * (s + pos_idx)
                + m2.long() * pos_idx
            )
            best_val, best_j = prio.max(dim=-1)
            has = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
            pred_tok = cont_toks.gather(-1, best_j)
        rosa_e = rms_norm(F.embedding(pred_tok, tok_w)).to(x_emb.dtype)
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has) * rosa_e

    def _rosa_mid_inject(self, h, ms, cms):
        _, _, m3, m4, _, _, _ = ms
        _, cm2, cm3, cm4 = cms
        t = h.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.long)[None, None, :]
            s = t + 2
            prio = (
                m4.long() * (4 * s + pos_idx)
                + cm4.long() * (3 * s + pos_idx)
                + m3.long() * (2 * s + pos_idx)
                + cm3.long() * (s + pos_idx)
                + cm2.long() * pos_idx
            )
            best_val, best_j = prio.max(dim=-1)
            has = (best_val > 0).unsqueeze(-1).to(h.dtype)
        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        gathered = rms_norm(h_cont.gather(1, best_j.unsqueeze(-1).expand(-1, -1, h.size(-1))))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has) * gathered

    def _suffix_branches(self, ms, cms, t: int):
        m1, m2, m3, m4, m5, m6, m_skip = ms
        cm1, cm2, cm3, cm4 = cms
        dist_norm = self.dist_mat[:t, :t] / float(max(1, self.config.max_position_embeddings))
        decays = F.softplus(self.suf_recency.float())

        div_list, ent_list = [], []
        if self.config.use_suffix_discount and self.suf_discount_raw is not None:
            discounts = torch.sigmoid(self.suf_discount_raw.float())
            raw_list = []
            for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
                with torch.no_grad():
                    ordinal = 1 + mk1.sum(dim=-1)
                    first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                    ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                    cnt_k = mk.float().sum(dim=-1)
                    uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                    div_k = uniq_k / cnt_k.clamp_min(1.0)
                    om1 = (ord_j - 1.0).clamp_min(1.0)
                    inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                    sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                    h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                    div_list.append(div_k)
                    ent_list.append(h_k)
                raw_list.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))
        else:
            raw_list = [m1.float(), m2.float(), m3.float(), m4.float()]

        ow56 = self.suf56_log_w.float().clamp(-4.0, 12.0).exp()
        raw_list.append(ow56[0] * (m5 & ~m6).float() + ow56[1] * m6.float() + ow56[2] * (m_skip & ~m3).float())
        if self.config.use_canon_suffix:
            raw_list.append(cm1.float() + 7.0 * cm2.float() + 56.0 * cm3.float() + 448.0 * cm4.float())

        norm_list, has_list = [], []
        for idx_k, rk in enumerate(raw_list):
            wk = rk * torch.exp(-decays[idx_k] * dist_norm)[None, :, :]
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            norm_list.append(wk)
            has_list.append(has_k)

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c56 = torch.log1p((m5 | m6 | m_skip).float().sum(dim=-1))
            max_ord = (m1.any(-1).float() + m2.any(-1).float() + m3.any(-1).float() + m4.any(-1).float() + m5.any(-1).float() + m6.any(-1).float()) / 6.0
            feats = [c1, c2, c3, c4, c56, max_ord]
            if self.config.use_suffix_discount:
                feats.extend(div_list)
                feats.extend(ent_list)
            suf_stats = torch.stack(feats, dim=-1)

        return norm_list, has_list, suf_stats

    def _compute_all(
        self,
        ids: torch.Tensor,
        y: torch.Tensor | None = None,
        router_row_weights: torch.Tensor | None = None,
    ):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        tok_bal_w = (
            router_row_weights.float().unsqueeze(1).expand(b, t).reshape(-1)
            if (router_row_weights is not None and self.training and getattr(c, "moe_weighted_balance", False))
            else None
        )
        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        cid = self.canon_table[ids]
        strict_prev, ms, cms, cont_toks = self._causal_masks(ids, cid, allowed)

        tok_w, head_w, mos_w = self._compose_embeddings()
        x = rms_norm(F.embedding(ids, tok_w))
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))

        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * F.pad(x[:, :-2], (0, 0, 2, 0)) * valid2.unsqueeze(-1)

        # lex_v6 + PLE
        lex_raw_parts = None
        u_ple = None
        if self.lex_embs is not None:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos) | (prev2 == eos), eos)
            suf_id = self.suffix_table[ids]
            pref_id = self.prefix_table[ids]
            mods = self.lex_mods
            idxs = [
                (prev1 * 40503 + ids) % mods[0],
                (cid * 32771 + cprev1) % mods[1],
                (cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(2, len(mods) - 1)],
                (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(3, len(mods) - 1)],
                (cprev2 * 92821 + cid) % mods[min(4, len(mods) - 1)],
                (cprev1 * 65599 + suf_id) % mods[min(5, len(mods) - 1)],
                (prev2 * 104729 + prev1 * 40503 + ids) % mods[min(6, len(mods) - 1)],
                (cprev1 * 92821 + pref_id * 31337 + suf_id) % mods[min(7, len(mods) - 1)],
            ]
            if c.lex_tables > 8:
                cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos) | (prev2 == eos) | (cprev3 == eos), eos)
                suf4_id = self.suffix4_table[ids]
                idxs.append((cprev4 * 196613 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(8, len(mods) - 1)])
                idxs.append((cprev1 * 78643 + suf4_id) % mods[min(9, len(mods) - 1)])
            lex_raw_parts = [rms_norm(tbl(ix)).to(x.dtype) for tbl, ix in zip(self.lex_embs, idxs[: c.lex_tables])]
            if c.lex_dropout > 0.0 and self.training:
                lex_raw_parts = [F.dropout(pk, p=c.lex_dropout, training=True) for pk in lex_raw_parts]
            g_lex = torch.sigmoid(self.lex_gates(x) - 1.5)
            gated = [pk * g_lex[..., k : k + 1] for k, pk in enumerate(lex_raw_parts)]
            x = x + self.lex_proj(torch.cat(gated, dim=-1))
            if self.ple_down is not None:
                u_ple = rms_norm(self.ple_down(torch.cat(lex_raw_parts, dim=-1)))

        if self.rosa_scale is not None:
            x = self._rosa_l0_inject(x, tok_w, ms, cont_toks)

        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        x_mid: torch.Tensor | None = None

        for idx_l, layer in enumerate(self.layers):
            if idx_l >= 1 and u_ple is not None:
                g_ple = torch.sigmoid(self.ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                h = h + self.ple_ups[idx_l - 1](u_ple * g_ple)
            if idx_l == half_l:
                if self.lex_mid_proj is not None and lex_raw_parts is not None:
                    g_mid = torch.sigmoid(self.lex_mid_gates(rms_norm(h)) - 2.0)
                    h = h + self.lex_mid_proj(torch.cat([pk * g_mid[..., k : k + 1] for k, pk in enumerate(lex_raw_parts)], dim=-1))
                if self.rosa_mid_scale is not None:
                    h = self._rosa_mid_inject(h, ms, cms)
                if self.pointer_mid is not None:
                    x_mid = rms_norm(h)
            if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                s_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[s_idx].to(h.dtype) * enc_skips[s_idx]
            h, v0, bl = layer(h, start, cos, sin, v0, attn_mask, doc, self.pools[layer.pool_id], c.resid_dropout, tok_bal_w)
            balance = balance + bl
            if idx_l in self.engram_layer_set:
                h = self.engrams[str(idx_l)](h, ids, cid, doc)
            if c.unet_skips and idx_l < half_l:
                enc_skips.append(h)

        x = rms_norm(h)
        if self.engram_post is not None:
            x = rms_norm(self.engram_post(x, ids, cid, doc))
        if self.delta_readout is not None:
            x = rms_norm(self.delta_readout(x, tok_w, ids, strict_prev, self.log_dist_mat, eos))

        # 1. Multi-layer 4-head Copy + Induction Pointer (computed before chunked vocab head so we gather y + candidates in 1 pass!)
        pq, pb, pc = self.pointer(x).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pc.dtype)
        pk = pc + F.pad(pb[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_h = pq.view(b, t, self.ptr_heads, self.ptr_hd).transpose(1, 2)
        pk_h = pk.view(b, t, self.ptr_heads, self.ptr_hd).transpose(1, 2)
        if self.pointer_mid is not None and x_mid is not None:
            pqm, pbm, pcm = self.pointer_mid(x_mid).chunk(3, -1)
            pkm = pcm + F.pad(pbm[:, :-1], (0, 0, 1, 0)) * non_eos
            pq_mh = pqm.view(b, t, 2, self.ptr_hd).transpose(1, 2)
            pk_mh = pkm.view(b, t, 2, self.ptr_hd).transpose(1, 2)
            # Head 0: final copy | Head 1: mid copy | Head 2: cross (Q_final x K_mid) copy | Head 3: induction (Q_final x K_final -> ids[j+1])
            pq_h = torch.cat((pq_h[:, 0:1], pq_mh[:, 0:1], pq_h[:, 2:3], pq_h[:, 3:4]), dim=1)
            pk_h = torch.cat((pk_h[:, 0:1], pk_mh[:, 0:1], pk_mh[:, 1:2], pk_h[:, 3:4]), dim=1)

        temps = (c.pointer_scale / math.sqrt(self.ptr_hd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
        sc = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        sc = sc + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
        same_tok = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok.sum(dim=-1).float())
        sc = sc + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

        m1, m2, m3 = ms[0], ms[1], ms[2]
        m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
        m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
        m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
        lb = self.ptr_lex_bias_h.float()
        sc = (
            sc
            + lb[:, 0][None, :, None, None] * m1_s[:, None].float()
            + lb[:, 1][None, :, None, None] * m2_s[:, None].float()
            + lb[:, 2][None, :, None, None] * m3_s[:, None].float()
        )

        # Build branch list: (tokens_tensor, prob_matrix [B,T,T], valid_mask [B,T,T], null_mass [B,T] or None)
        branches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
        null_col = torch.zeros((b, t, 1), device=sc.device, dtype=torch.float32)
        for hi in range(self.ptr_heads):
            is_ind = c.use_induction_ptr and (hi == self.ptr_heads - 1)
            mask_h = strict_prev if is_ind else allowed
            toks_h = cont_toks if is_ind else ids
            sch = sc[:, hi].masked_fill(~mask_h, float("-inf"))
            fc = torch.cat([sch, null_col], dim=-1).softmax(dim=-1)
            branches.append((toks_h, fc[..., :-1], mask_h, fc[..., -1]))

        # 2. Suffix branches
        suf_ws, suf_has, suf_stats = self._suffix_branches(ms, cms, t)
        for wk, hk in zip(suf_ws, suf_has):
            branches.append((cont_toks, wk, wk > 0.0, None))

        # 3. Extract modal candidates for CopyAbstain in just 2 batched no_grad calls (zero [B,T,T] backward bloat, 5x smaller compile graph!)
        cand_t = conf_t = rec_t = avail_t = support = None
        if self.abstain_router is not None:
            with torch.no_grad():
                bins_id = _token_bins(ids)
                bins_ct = _token_bins(cont_toks)
                id_idx = [bi for bi in range(len(branches)) if not ((bi >= self.ptr_heads) or (c.use_induction_ptr and bi == self.ptr_heads - 1))]
                ct_idx = [bi for bi in range(len(branches)) if (bi >= self.ptr_heads) or (c.use_induction_ptr and bi == self.ptr_heads - 1)]
                n_br = len(branches)
                cand_t = ids.new_zeros((b, t, n_br))
                conf_t = x.new_zeros((b, t, n_br), dtype=torch.float32)
                rec_t = x.new_zeros((b, t, n_br), dtype=torch.float32)
                avail_t = torch.zeros((b, t, n_br), device=ids.device, dtype=torch.bool)
                if id_idx:
                    p_id = torch.stack([branches[i][1].detach() for i in id_idx], dim=1)
                    m_id = torch.stack([branches[i][2] for i in id_idx], dim=1)
                    ca, co, re, av = _modal_features_batched(p_id, m_id, ids, bins_id, self.dist_mat[:t, :t])
                    cand_t[..., id_idx] = ca; conf_t[..., id_idx] = co; rec_t[..., id_idx] = re; avail_t[..., id_idx] = av
                if ct_idx:
                    p_ct = torch.stack([branches[i][1].detach() for i in ct_idx], dim=1)
                    m_ct = torch.stack([branches[i][2] for i in ct_idx], dim=1)
                    ca, co, re, av = _modal_features_batched(p_ct, m_ct, cont_toks, bins_ct, self.dist_mat[:t, :t])
                    cand_t[..., ct_idx] = ca; conf_t[..., ct_idx] = co; rec_t[..., ct_idx] = re; avail_t[..., ct_idx] = av
                agree = (cand_t[..., :, None] == cand_t[..., None, :]) & avail_t[..., None, :]
                support = (agree.sum(dim=-1) - 1).masked_fill(~avail_t, 0).float() / float(max(1, self.n_non_gen - 1))

        # 4. Generative head (full/bottleneck + logit_calib + MoS-Morph), <=4 chunks during training (fast compile + low VRAM!)
        x_head = rms_norm(self.head_down(x)) if self.head_down is not None else x

        def _gen_chunk(x_c: torch.Tensor, xh_c: torch.Tensor, tgt_c: torch.Tensor | None):
            logits_c = F.linear(xh_c.float(), head_w.float())
            if c.logit_calib:
                logits_c = logits_c + F.logsigmoid(self.calib_a * logits_c + self.calib_b)
            z1_c = logits_c.logsumexp(dim=-1, keepdim=True)
            lp1_c = (logits_c if tgt_c is None else logits_c.gather(-1, tgt_c)) - z1_c
            if mos_w is not None:
                zm_c = F.linear(self.mos_proj(x_c).float(), mos_w.float())
                z2_c = zm_c.logsumexp(dim=-1, keepdim=True)
                lp2_c = (zm_c if tgt_c is None else zm_c.gather(-1, tgt_c)) - z2_c
                lpi_c = self.mos_gate(x_c).float().log_softmax(dim=-1)
                lp_c = torch.logaddexp(lp1_c + lpi_c[..., :1], lp2_c + lpi_c[..., 1:])
            else:
                z2_c = torch.zeros_like(z1_c)
                lp_c = lp1_c
            return lp_c, z1_c, z2_c

        if y is None:
            log_p_gen, log_z1, log_z2 = _gen_chunk(x, x_head, None)
            gen_y_lp = None
            verify_raw = log_p_gen.gather(-1, cand_t) if cand_t is not None else None
        else:
            targets = torch.cat([y.unsqueeze(-1), cand_t], dim=-1) if cand_t is not None else y.unsqueeze(-1)
            x_flat = x.reshape(b * t, -1)
            xh_flat = x_head.reshape(b * t, -1)
            tg_flat = targets.reshape(b * t, -1)
            lp_parts, z1_parts, z2_parts = [], [], []
            chunk_sz = max(4096, (b * t + 3) // 4)
            for ci in range(0, b * t, chunk_sz):
                lp_c, z1_c, z2_c = _gen_chunk(x_flat[ci : ci + chunk_sz], xh_flat[ci : ci + chunk_sz], tg_flat[ci : ci + chunk_sz])
                lp_parts.append(lp_c)
                z1_parts.append(z1_c)
                z2_parts.append(z2_c)
            gathered = torch.cat(lp_parts, dim=0).view(b, t, -1)
            log_z1 = torch.cat(z1_parts, dim=0).view(b, t, 1)
            log_z2 = torch.cat(z2_parts, dim=0).view(b, t, 1)
            log_p_gen = None
            gen_y_lp = gathered[..., 0]
            verify_raw = gathered[..., 1:] if cand_t is not None else None

        # 5. CopyAbstain verified router (uses exact log p_gen(c_k) gathered above with 0 extra matmuls!)
        if self.abstain_router is not None:
            verify_lp = verify_raw.masked_fill(~avail_t, 0.0) / 10.0
            r_in = torch.cat(
                [x.float(), suf_stats, conf_t, rec_t, support, verify_lp, log_z1 / 10.0],
                dim=-1,
            ).to(x.dtype)
            r_logits = self.abstain_router(r_in).float()
            mask_all = torch.cat([torch.zeros((b, t, 1), device=ids.device, dtype=torch.bool), ~avail_t], dim=-1)
            mix_probs = r_logits.masked_fill(mask_all, float("-inf")).softmax(dim=-1)
        else:
            r_logits = self.gate(x).float() + self.router_bias_init + self.suf_feat_gate(suf_stats.to(self.suf_feat_gate.weight.dtype)).float()
            no_mask = torch.zeros((b, t, 1 + self.ptr_heads), device=ids.device, dtype=torch.bool)
            suf_mask = torch.stack([~hk for hk in suf_has], dim=-1)
            if c.use_induction_ptr:
                ind_unavail = ~strict_prev.any(dim=-1, keepdim=True)
                no_mask = torch.cat([no_mask[..., :-1], ind_unavail], dim=-1)
            mix_probs = r_logits.masked_fill(torch.cat([no_mask, suf_mask], dim=-1), float("-inf")).softmax(dim=-1)

        z_sq = log_z1.square().mean() + (log_z2.square().mean() if mos_w is not None else 0.0)
        return log_p_gen, gen_y_lp, z_sq, branches, mix_probs, balance / float(c.num_hidden_layers)

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = False,
        z_loss_scale: float = 1.0,
        router_row_weights: torch.Tensor | None = None,
    ):
        _, gen_y_lp, z_sq, branches, mix_probs, balance = self._compute_all(ids, y, router_row_weights=router_row_weights)

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        id_eq = (ids[:, None, :] == y[:, :, None]).float()
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        cont_eq = (cont_toks[:, None, :] == y[:, :, None]).float()

        for bi, (toks_b, prob_b, _, null_b) in enumerate(branches):
            wb = mix_probs[..., 1 + bi]
            if null_b is not None:
                w_gen = w_gen + wb * null_b
            is_cont = (bi >= self.ptr_heads) or (self.config.use_induction_ptr and bi == self.ptr_heads - 1)
            eq_m = cont_eq if is_cont else id_eq
            p_non_gen = p_non_gen + wb * (prob_b * eq_m).sum(dim=-1)

        tok_nll = -torch.logaddexp(
            _log_mass(w_gen) + gen_y_lp,
            _log_mass(p_non_gen),
        )
        if row_weights is not None:
            rw = row_weights.float()
            main_loss = (tok_nll.mean(dim=-1) * rw).mean() if global_rw_norm else (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()
        loss = main_loss
        if self.config.moe_aux_weight > 0.0:
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * z_sq
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        log_p_gen, _, _, branches, mix_probs, _ = self._compute_all(input_ids, None)
        t = input_ids.size(1)
        w_gen = mix_probs[..., 0:1]
        id_w_total = None
        ct_w_total = None
        for bi, (toks_b, prob_b, _, null_b) in enumerate(branches):
            wb = mix_probs[..., 1 + bi : 2 + bi]
            if null_b is not None:
                w_gen = w_gen + wb * null_b.unsqueeze(-1)
            term = wb * prob_b
            is_cont = (bi >= self.ptr_heads) or (self.config.use_induction_ptr and bi == self.ptr_heads - 1)
            if is_cont:
                ct_w_total = term if ct_w_total is None else (ct_w_total + term)
            else:
                id_w_total = term if id_w_total is None else (id_w_total + term)

        probs = w_gen * log_p_gen.exp()
        if id_w_total is not None:
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), id_w_total)
        if ct_w_total is not None:
            cont_toks = F.pad(input_ids[:, 1:], (0, 1), value=0)
            probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), ct_w_total)
        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(logprobs[:, :-1].reshape(-1, logprobs.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logprobs)


GolfoV3Config.register_for_auto_class()
GolfoV3LM.register_for_auto_class("AutoModelForCausalLM")
