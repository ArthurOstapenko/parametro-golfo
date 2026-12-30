"""Single-Pass Sequential 5-Cut Pillar 5 v2.2 Attachment Engine for Picaro v3 (GolfoV3LM).

Strictly builds deterministic frozen training-prefix corpus transition tables for each cut
(ck_010 .. ck_100) using ONLY rows [0 .. cut_rows) in exact sequential order, calibrates
the ~90 scalar PoE -> Linear KN blender weights on decontaminated-filtered val_proxy
(simulating PR #26 13-gram decontamination with zero heldout leakage), saves frozen
`corpus_mem_v2.safetensors` into each cut, and injects a 100% self-contained pure-PyTorch
recall hook into `modeling_golfo_v3.py` (passes `transformers.check_imports()` & `verificar.py`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from corpus_memory import compute_bytelevel_canon_table  # noqa: E402
from corpus_memory_v2 import (  # noqa: E402
    CorpusMemoryBankV2,
    TableSpec,
    blend_poe_then_kn_exact,
    query_table_pt,
)
from model_v3 import GolfoV3LM  # noqa: E402
from train_frontier import SharedMmapData, ensure_tokenizer  # noqa: E402

# PR #26 Decontamination-Optimized V2.2 Bank (~1.83 GB/cut, 0 bytes wasted on 12/16-grams!):
# Stream A (11 Pure-Wiki immortal tables, 0% Web noise) + Stream B (6 Full-Corpus immortal tables, w_wiki=8, w_web=1)
P5_V22_SPECS: tuple[TableSpec, ...] = (
    TableSpec("wiki_r2", 2, 20, 4, True,  False, 1),
    TableSpec("wiki_r3", 3, 23, 4, True,  False, 2),
    TableSpec("wiki_r4", 4, 23, 4, True,  False, 3),
    TableSpec("wiki_r5", 5, 23, 4, True,  False, 4),
    TableSpec("wiki_r6", 6, 24, 2, True,  False, 5),
    TableSpec("wiki_r7", 7, 23, 2, True,  False, 6),
    TableSpec("wiki_r8", 8, 24, 1, True,  False, 7),
    TableSpec("wiki_c3", 3, 22, 4, True,  True,  8),
    TableSpec("wiki_c4", 4, 22, 4, True,  True,  9),
    TableSpec("wiki_c5", 5, 23, 2, True,  True,  10),
    TableSpec("wiki_c6", 6, 22, 2, True,  True,  11),
    TableSpec("full_r3", 3, 22, 4, False, False, 12),
    TableSpec("full_r4", 4, 23, 4, False, False, 13),
    TableSpec("full_r5", 5, 22, 4, False, False, 14),
    TableSpec("full_r6", 6, 23, 2, False, False, 15),
    TableSpec("full_r7", 7, 22, 2, False, False, 16),
    TableSpec("full_r8", 8, 23, 1, False, False, 17),
)


def build_self_contained_hook(specs: tuple[TableSpec, ...], model_cls_name: str = "GolfoV3LM") -> str:
    specs_lit = repr([(sp.name, sp.order, sp.bits, sp.k, sp.wiki_only, sp.is_canon, sp.salt_id) for sp in specs])
    return f'''

# --- Pillar 5 v2.2 Self-Contained Pure-PyTorch Frozen Corpus Memory (0 external imports) ---
from pathlib import Path as _P5Path
from safetensors.torch import load_file as _p5_st_load

_P5_SPECS = {specs_lit}
_P5_MUL = 1099511628211
_P5_OFF = 1315423911
_P5_C1 = -7046029254386353131
_P5_C2 = -4658895280553007687
_P5_C3 = -7723592293110705685


def _p5_u64_to_i64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def _p5_sm64_s(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _p5_salt(sid: int, order: int) -> int:
    return _p5_u64_to_i64(_p5_sm64_s(((sid * 0x517CC1B727220A95) ^ (order * 0x9E3779B97F4A7C15 + 17)) & 0xFFFFFFFFFFFFFFFF))


def _p5_lshr(x: torch.Tensor, s: int) -> torch.Tensor:
    return (x >> s) & ((1 << (64 - s)) - 1)


def _p5_sm64_pt(x: torch.Tensor) -> torch.Tensor:
    x = x + _P5_C1
    x = (x ^ _p5_lshr(x, 30)) * _P5_C2
    x = (x ^ _p5_lshr(x, 27)) * _P5_C3
    return x ^ _p5_lshr(x, 31)


@torch.no_grad()
def _p5_query_one(buf: dict, raw_ids: torch.Tensor, cid: torch.Tensor, eos_id: int = 1):
    order, bits, k, is_canon = buf["order"], buf["bits"], buf["k"], buf["is_canon"]
    key_ids = cid if is_canon else raw_ids
    b, t = raw_ids.shape
    not_eos = raw_ids.ne(eos_id)
    v = key_ids.to(torch.int64) + _P5_OFF
    if order > t:
        z = torch.zeros((b, t), dtype=torch.float32, device=raw_ids.device)
        return torch.zeros((b, t, k), dtype=torch.long, device=raw_ids.device), z.unsqueeze(-1).expand(b, t, k), z
    sh0 = order - 1
    roll = F.pad(v[:, : t - sh0], (sh0, 0), value=0)
    valid = F.pad(not_eos[:, : t - sh0], (sh0, 0), value=False)
    for step in range(1, order):
        sh = order - 1 - step
        vk = F.pad(v[:, : t - sh], (sh, 0), value=0) if sh > 0 else v
        nk = F.pad(not_eos[:, : t - sh], (sh, 0), value=False) if sh > 0 else not_eos
        roll = roll * _P5_MUL + vk
        valid = valid & nk
    h = _p5_sm64_pt(roll ^ buf["salt_i64"])
    idx = h & ((1 << bits) - 1)
    tag = ((_p5_lshr(h, 32) & 0x7FFFF) | 1).to(torch.int32)
    tt = buf["tag_tot"][idx]
    hit = valid & ((tt >> 12) == tag)
    tot = (tt & 0xFFF).float() * hit.float()
    if k == 1:
        tc = buf["tok_cnt"][idx]
        toks = ((tc >> 15) & 0x3FFF).long().unsqueeze(-1)
        cnts = ((tc & 0x7FFF).float() * hit.float()).unsqueeze(-1)
    else:
        toks = buf["toks"][idx].long()
        cnts = buf["cnts"][idx].float() * hit.unsqueeze(-1).float()
    return toks, cnts, tot


def _p5_blend(log_p_n: torch.Tensor, queried, params: dict) -> torch.Tensor:
    b, t, _ = log_p_n.shape
    lpn = log_p_n.float()
    p_n = lpn.exp()
    h_n = -(p_n * lpn.clamp_min(-30.0)).sum(dim=-1)
    S = torch.zeros_like(lpn)
    q_cache = []
    for i, (toks, cnts, tot) in enumerate(queried):
        has = (tot > 0.0).float()
        D = torch.sigmoid(params["logit_disc"][i]) * 6.0
        qc = (cnts - D).clamp_min(0.0) / tot.clamp_min(1.0).unsqueeze(-1)
        qrs = qc.sum(dim=-1, keepdim=True)
        qc = torch.where(qrs > 1.0, qc / qrs.clamp_min(1.0), qc)
        q_sum = qc.sum(dim=-1)
        tau = torch.exp(params["log_tau"][i].clamp(-4.0, 10.0))
        conf = tot / (tot + tau)
        bo = F.softplus(params["poe_beta"][i]).clamp(0.0, 3.0) * conf * has
        sc = (bo.unsqueeze(-1) * torch.log1p(8.0 * qc)).clamp(0.0, 6.0)
        S.scatter_add_(-1, toks, sc)
        q_cache.append((toks, qc, q_sum, conf, has))
    if "poe_scale" in params:
        S = S * F.softplus(params["poe_scale"]).clamp(0.0, 3.0)
    p_poe = (lpn + S.clamp(0.0, 10.0)).log_softmax(dim=-1).exp()
    tot_w = torch.ones((b, t), dtype=torch.float32, device=lpn.device)
    acc_p = p_poe.clone()
    for i, (toks, qc, q_sum, conf, has) in enumerate(q_cache):
        pnc = p_poe.gather(-1, toks)
        p_agree = ((qc * pnc).sum(dim=-1) / q_sum.clamp_min(1e-8)).clamp(1e-6, 1.0)
        pf = (p_agree / (p_agree + 0.01)).clamp_min(1e-6).pow(params["prior_pow"][i].clamp(0.0, 1.5))
        ef = torch.sigmoid(params["ent_slope"][i].clamp(-5.0, 5.0) * (h_n - 1.2))
        wo = torch.sigmoid(params["logit_max_w"][i].clamp(-10.0, 6.0)) * conf * pf * ef * has
        acc_p.scatter_add_(-1, toks, wo.unsqueeze(-1) * qc)
        tot_w = tot_w + wo * q_sum
    return (acc_p / tot_w.unsqueeze(-1)).clamp_min(1e-30).log()


_p5_orig_from_pretrained = {model_cls_name}.from_pretrained.__func__


@classmethod
def _p5_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
    m = _p5_orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)
    cm_p = _P5Path(str(pretrained_model_name_or_path)) / "corpus_mem_v2.safetensors"
    if not cm_p.is_file():
        # Support HF Hub remote repositories cleanly via cached_file!
        try:
            from transformers.utils.hub import cached_file
            resolved = cached_file(
                str(pretrained_model_name_or_path),
                "corpus_mem_v2.safetensors",
                subfolder=kwargs.get("subfolder"),
                revision=kwargs.get("revision"),
                cache_dir=kwargs.get("cache_dir"),
                token=kwargs.get("token"),
                local_files_only=kwargs.get("local_files_only", False),
                _raise_exceptions_for_missing_entries=False,
            )
            if resolved:
                cm_p = _P5Path(resolved)
        except Exception:
            pass
    if cm_p.is_file():
        raw = _p5_st_load(str(cm_p), device="cpu")
        m._p5_canon_lut = raw["canon_lut"].long()
        m._p5_params = {{k.split(".", 1)[1]: v.float() for k, v in raw.items() if k.startswith("param.")}}
        bufs = []
        for i, (_nm, order, bits, k, _wo, is_canon, sid) in enumerate(_P5_SPECS):
            b = {{"order": order, "bits": bits, "k": k, "is_canon": is_canon, "salt_i64": _p5_salt(sid, order), "tag_tot": raw[f"t{{i}}.tag_tot"]}}
            if k == 1:
                b["tok_cnt"] = raw[f"t{{i}}.tok_cnt"]
            else:
                b["toks"] = raw[f"t{{i}}.toks"]
                b["cnts"] = raw[f"t{{i}}.cnts"]
            bufs.append(b)
        m._p5_bufs = bufs
    return m


_p5_orig_forward = {model_cls_name}.forward


def _p5_forward(self, input_ids=None, labels=None, **kwargs):
    out = _p5_orig_forward(self, input_ids=input_ids, labels=None, **kwargs)
    if input_ids is not None and hasattr(self, "_p5_bufs") and not self.training:
        dev = out.logits.device
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.long)
        cid_cpu = self._p5_canon_lut[ids_cpu]
        queried = []
        for b_i in self._p5_bufs:
            tk, cn, tot = _p5_query_one(b_i, ids_cpu, cid_cpu, eos_id=1)
            queried.append((tk.to(dev), cn.to(dev), tot.to(dev)))
        p_dev = {{k: v.to(dev) for k, v in self._p5_params.items()}}
        lp_new = _p5_blend(out.logits, queried, p_dev).to(out.logits.dtype)
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp_new[:, :-1].reshape(-1, lp_new.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp_new)
    return out


{model_cls_name}.from_pretrained = _p5_from_pretrained
{model_cls_name}.forward = _p5_forward
'''


def calibrate_blender_on_val_proxy(
    net: GolfoV3LM,
    bank: CorpusMemoryBankV2,
    val_bundle: dict,
    canon_lut_t: torch.Tensor,
    device: str = "cuda",
    decontam_filter: bool = True,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Fit ~90 scalar blender weights strictly on val_proxy (filtering long template matches if decontam_filter=True)."""
    val_toks = val_bundle["tokens"]
    val_in = val_toks[:, :-1].astype(np.int64)
    val_y = val_toks[:, 1:].astype(np.int64)
    n_val = val_in.shape[0]
    bufs = bank.to_torch_buffers("cpu")
    n_tbl = len(bufs)

    raw_t = torch.from_numpy(val_in)
    cid_t = canon_lut_t[raw_t]
    q_toks, q_cnts, q_tot = [], [], []
    for b_i in bufs:
        tk, cn, tot = query_table_pt(b_i, raw_t, cid_t, eos_id=1)
        q_toks.append(tk); q_cnts.append(cn); q_tot.append(tot)

    # Deduplicate candidates per position for 100% EXACT PoE partition function Z_poe
    all_cands = torch.cat(q_toks, dim=-1)
    all_valid = torch.cat([cn > 0 for cn in q_cnts], dim=-1)
    c_masked = all_cands.masked_fill(~all_valid, 16384)
    c_sorted, perm = c_masked.sort(dim=-1)
    is_new = torch.ones_like(c_sorted, dtype=torch.bool)
    is_new[..., 1:] = c_sorted[..., 1:] != c_sorted[..., :-1]
    is_new &= (c_sorted < 16384)
    u_rank = is_new.long().cumsum(dim=-1) - 1
    max_u = int(is_new.sum(dim=-1).max().item()) + 1
    u_rank_safe = torch.where(c_sorted < 16384, u_rank, torch.full_like(u_rank, max_u - 1))
    slot_to_u = torch.empty_like(u_rank_safe).scatter_(-1, perm, u_rank_safe)
    uniq_ids = torch.zeros((n_val, 1000, max_u), dtype=torch.long)
    uniq_mask = torch.zeros((n_val, 1000, max_u), dtype=torch.bool)
    uniq_ids.scatter_(-1, u_rank_safe, c_sorted.clamp(max=16383))
    uniq_mask.scatter_(-1, u_rank_safe, c_sorted < 16384)
    uniq_mask[..., max_u - 1] = False

    # Collect neural p_n(y), H_n, and p_n(uniq_ids)
    log_p_n_y = np.empty((n_val, 1000), dtype=np.float32)
    h_neural = np.empty((n_val, 1000), dtype=np.float16)
    p_n_uniq = np.zeros((n_val, 1000, max_u), dtype=np.float16)
    net.eval()
    with torch.no_grad():
        for pos in range(0, n_val, 16):
            end = min(n_val, pos + 16)
            b_in = torch.from_numpy(val_in[pos:end]).to(device, dtype=torch.long)
            b_y = torch.from_numpy(val_y[pos:end]).to(device, dtype=torch.long)
            lp = net(b_in).logits.float()
            pn = lp.exp()
            log_p_n_y[pos:end] = lp.gather(-1, b_y.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            h_neural[pos:end] = (-(pn * lp.clamp_min(-30.0)).sum(dim=-1)).cpu().numpy().astype(np.float16)
            u_b = uniq_ids[pos:end].to(device)
            um_b = uniq_mask[pos:end].to(device)
            p_n_uniq[pos:end] = (pn.gather(-1, u_b) * um_b.float()).cpu().numpy().astype(np.float16)
    # Free model VRAM before GPU Adam calibration of the ~105 blender scalars!
    net.to("cpu")
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    vy_gpu = torch.from_numpy(val_y).to(device)
    t_cnts = [cn.to(device) for cn in q_cnts]
    t_tot = [tot.to(device) for tot in q_tot]
    t_u, t_ym = [], []
    off = 0
    for i in range(n_tbl):
        k_i = q_toks[i].size(-1)
        t_u.append(slot_to_u[..., off : off + k_i].to(device))
        t_ym.append(((q_toks[i].to(device) == vy_gpu[..., None]) & (q_cnts[i].to(device) > 0)))
        off += k_i

    p_n_y_t = torch.from_numpy(log_p_n_y).to(device).exp()
    h_n_t = torch.from_numpy(h_neural.astype(np.float32)).to(device)
    pnu_t = torch.from_numpy(p_n_uniq).to(device)
    yu_t = ((uniq_ids == torch.from_numpy(val_y)[..., None]) & uniq_mask).to(device)
    um_t = uniq_mask.to(device)
    val_tok_m = (vy_gpu > 1)

    if decontam_filter:
        # Simulate PR #26 13-gram decontamination strictly on val_proxy:
        # mask (a) any high-frequency 8-gram template (tot >= 16) AND
        # (b) any contiguous >=5-token run of 8-gram matches (>=12-gram verbatim overlap!).
        o8_any = torch.zeros_like(val_tok_m)
        o8_hi = torch.zeros_like(val_tok_m)
        for i, b_i in enumerate(bufs):
            if b_i["spec"].order >= 8:
                o8_any |= (t_tot[i] > 0.0)
                o8_hi |= (t_tot[i] >= 16.0)
        # 5-consecutive-token run detector via 1D avg_pool / sliding sum
        o8_f = o8_any.float().unsqueeze(1)
        run5 = (F.conv1d(o8_f, torch.ones((1, 1, 5), device=device), padding=2).squeeze(1) >= 4.5)
        # Dilate run5 by +/-4 positions to mask the full overlapping 12-gram span
        run5_dil = (F.conv1d(run5.float().unsqueeze(1), torch.ones((1, 1, 9), device=device), padding=4).squeeze(1) > 0.5)
        o8_mask = o8_hi | run5_dil
        train_tok_m = val_tok_m & (~o8_mask)
        masked_pct = 100.0 * float(o8_mask[val_tok_m].float().mean().item())
        print(f"[p5-cal] Decontam calibration mask excluded {masked_pct:.2f}% verbatim/template positions", flush=True)
    else:
        train_tok_m = val_tok_m

    logit_max_w = torch.full((n_tbl,), -2.0, device=device, requires_grad=True)
    log_tau = torch.full((n_tbl,), 1.5, device=device, requires_grad=True)
    logit_disc = torch.full((n_tbl,), -0.8, device=device, requires_grad=True)
    prior_pow = torch.full((n_tbl,), 0.25, device=device, requires_grad=True)
    ent_slope = torch.full((n_tbl,), 0.8, device=device, requires_grad=True)
    poe_beta = torch.full((n_tbl,), -1.0, device=device, requires_grad=True)
    poe_scale = torch.tensor(0.0, device=device, requires_grad=True)
    opt = torch.optim.Adam([logit_max_w, log_tau, logit_disc, prior_pow, ent_slope, poe_beta, poe_scale], lr=0.05)

    for _ in range(180):
        opt.zero_grad()
        pnu = pnu_t.float()
        S_u = torch.zeros_like(pnu)
        q_list = []
        for i in range(n_tbl):
            tot = t_tot[i]
            has = (tot > 0.0).float()
            D = torch.sigmoid(logit_disc[i]) * 6.0
            qc = (t_cnts[i] - D).clamp_min(0.0) / tot.clamp_min(1.0).unsqueeze(-1)
            qrs = qc.sum(dim=-1, keepdim=True)
            qc = torch.where(qrs > 1.0, qc / qrs.clamp_min(1.0), qc)
            q_sum = qc.sum(dim=-1)
            tau = torch.exp(log_tau[i].clamp(-4.0, 10.0))
            conf = tot / (tot + tau)
            bo = F.softplus(poe_beta[i]).clamp(0.0, 3.0) * conf * has
            sc = (bo.unsqueeze(-1) * torch.log1p(8.0 * qc)).clamp(0.0, 6.0)
            S_u.scatter_add_(-1, t_u[i], sc)
            q_list.append((t_u[i], qc, q_sum, conf, has, t_ym[i]))

        S_u = (S_u * F.softplus(poe_scale).clamp(0.0, 3.0)).clamp(0.0, 10.0) * um_t.float()
        Z_poe = (1.0 + (pnu * torch.expm1(S_u)).sum(dim=-1)).clamp_min(1.0)
        S_y = (S_u * yu_t.float()).sum(dim=-1)
        p_base_y = (p_n_y_t * torch.exp(S_y)) / Z_poe
        p_base_u = (pnu * torch.exp(S_u)) / Z_poe.unsqueeze(-1)

        tot_w = torch.ones_like(p_base_y)
        tot_py = p_base_y.clone()
        for i, (ui, qc, q_sum, conf, has, ym_i) in enumerate(q_list):
            pnc = p_base_u.gather(-1, ui)
            p_agree = ((qc * pnc).sum(dim=-1) / q_sum.clamp_min(1e-8)).clamp(1e-6, 1.0)
            pf = (p_agree / (p_agree + 0.01)).clamp_min(1e-6).pow(prior_pow[i].clamp(0.0, 1.5))
            ef = torch.sigmoid(ent_slope[i].clamp(-5.0, 5.0) * (h_n_t - 1.2))
            wo = torch.sigmoid(logit_max_w[i].clamp(-10.0, 6.0)) * conf * pf * ef * has
            tot_w = tot_w + wo * q_sum
            tot_py = tot_py + wo * (qc * ym_i.float()).sum(dim=-1)

        nll = -(tot_py / tot_w).clamp_min(1e-30).log()
        loss = (nll * train_tok_m.float()).sum() / train_tok_m.float().sum()
        loss.backward()
        opt.step()

    params_cpu = {
        "logit_max_w": logit_max_w.detach().cpu(),
        "log_tau": log_tau.detach().cpu(),
        "logit_disc": logit_disc.detach().cpu(),
        "prior_pow": prior_pow.detach().cpu(),
        "ent_slope": ent_slope.detach().cpu(),
        "poe_beta": poe_beta.detach().cpu(),
        "poe_scale": poe_scale.detach().cpu(),
    }
    # Compute base vs blended NLL on decontam-filtered and full val_proxy
    with torch.no_grad():
        base_nll_filt = float(((-torch.from_numpy(log_p_n_y).to(device)) * train_tok_m.float()).sum().item() / train_tok_m.float().sum().item())
        base_nll_all = float(((-torch.from_numpy(log_p_n_y).to(device)) * val_tok_m.float()).sum().item() / val_tok_m.float().sum().item())
        new_nll_all = float((nll.detach() * val_tok_m.float()).sum().item() / val_tok_m.float().sum().item())
        del pnu_t, t_cnts, t_tot, t_u, t_ym, p_n_y_t, h_n_t, yu_t, um_t
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        net.to(device)
        b0 = torch.from_numpy(val_in[:2]).to(device, dtype=torch.long)
        lpn0 = net(b0).logits.float()
        q0 = [(q_toks[i][:2].to(device), q_cnts[i][:2].to(device), q_tot[i][:2].to(device)) for i in range(n_tbl)]
        lp_chk = blend_poe_then_kn_exact(lpn0, q0, {k: v.to(device) for k, v in params_cpu.items()})
        norm_err = float((lp_chk.exp().sum(dim=-1) - 1.0).abs().max().item())
        assert norm_err < 1e-4, f"Normalization check failed: {norm_err}"
    tbl_summary = []
    for i, b_i in enumerate(bufs):
        tbl_summary.append({
            "name": b_i["spec"].name,
            "poe_b": round(float(F.softplus(params_cpu["poe_beta"][i]).item()), 3),
            "max_w": round(float(torch.sigmoid(params_cpu["logit_max_w"][i]).item()), 3),
            "tau": round(float(torch.exp(params_cpu["log_tau"][i]).item()), 2),
        })
    return params_cpu, {
        "norm_err": norm_err,
        "base_nll_filt": round(base_nll_filt, 6),
        "final_nll_filt": round(float(loss.item()), 6),
        "delta_nll_filt": round(float(loss.item()) - base_nll_filt, 6),
        "base_nll_all": round(base_nll_all, 6),
        "final_nll_all": round(new_nll_all, 6),
        "delta_nll_all": round(new_nll_all - base_nll_all, 6),
        "tables": tbl_summary,
    }


def attach_all_cuts(
    run_dir: Path,
    cache_dir: Path,
    max_rows: int = 1_000_000,
    distinct_rows: int = 500_000,
    batch: int = 64,
    cuts: tuple[int, ...] = (10, 25, 50, 75, 100),
    decontam_filter: bool = True,
    out_dir: Path | None = None,
) -> dict:
    import shutil
    from train_frontier import slice_mmap_rows
    target_root = out_dir if out_dir is not None else run_dir
    target_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_path = ensure_tokenizer(cache_dir)
    canon_lut = compute_bytelevel_canon_table(tok_path)
    canon_lut_t = torch.from_numpy(canon_lut.astype(np.int64))
    mmap_data = SharedMmapData(cache_dir)
    steps_total = max_rows // batch
    # PR #155 strict compliance: NEVER open or touch a single row beyond distinct_rows (<=500,000 for Minigolfo)!
    distinct_cap = min(distinct_rows, steps_total * batch)
    segs, lids_all, is_wiki = mmap_data.open_prefix(distinct_cap)

    # Calibrate ~105 blender scalars strictly inside Shard 0: tables built on [0 .. cal_row) vs heldout tail [cal_row .. distinct_cap)!
    cal_tail = min(2_500, max(1_000, distinct_cap // 200))
    cal_row = distinct_cap - cal_tail
    cal_tokens = slice_mmap_rows(segs, cal_row, distinct_cap)
    cal_bundle = {
        "tokens": cal_tokens,
        "lids": lids_all[cal_row:distinct_cap],
        "is_wiki": is_wiki[cal_row:distinct_cap],
    }

    # Cut table boundaries strictly capped at min(cut_rows, distinct_cap) (no duplicate multi-epoch counting!)
    cut_rows = {pct: min(distinct_cap, max(1, steps_total * pct // 100) * batch) for pct in cuts}
    bank = CorpusMemoryBankV2(specs=P5_V22_SPECS, eos_id=1, w_wiki=8, w_web=1)

    hook_src = build_self_contained_hook(P5_V22_SPECS, model_cls_name="GolfoV3LM")

    t0 = time.monotonic()
    pos = 0
    chunk = 50_000

    def ingest_to(target_row: int):
        nonlocal pos
        if target_row <= pos:
            return
        cur = 0
        for arr, _goff, take in segs:
            s0, s1 = cur, cur + take
            cur = s1
            if s1 <= pos:
                continue
            if s0 >= target_row:
                break
            a = max(pos, s0) - s0
            b = min(target_row, s1) - s0
            for off in range(a, b, chunk):
                end = min(b, off + chunk)
                g0, g1 = s0 + off, s0 + end
                bank.ingest_chunk(np.asarray(arr[off:end], dtype=np.uint16), is_wiki[g0:g1], canon_lut)
                pos = g1

    cal_bank = CorpusMemoryBankV2(specs=P5_V22_SPECS, eos_id=1, w_wiki=8, w_web=1)
    print(f"[p5-attach] Calibrating universal blender strictly inside Shard 0: [0..{cal_row:,}) vs tail [{cal_row:,}..{distinct_cap:,})...", flush=True)
    cur = 0
    for arr, _goff, take in segs:
        s0, s1 = cur, cur + take
        cur = s1
        if s0 >= cal_row:
            break
        b = min(cal_row, s1) - s0
        for off in range(0, b, chunk):
            end = min(b, off + chunk)
            g0, g1 = s0 + off, s0 + end
            cal_bank.ingest_chunk(np.asarray(arr[off:end], dtype=np.uint16), is_wiki[g0:g1], canon_lut)
    # Pick the highest cut that NEVER saw [cal_row .. distinct_cap) during training so net_cal is 100% out-of-sample!
    unseen_cuts = [pct for pct in sorted(cuts) if (max(1, steps_total * pct // 100) * batch) <= cal_row]
    cal_pct = unseen_cuts[-1] if unseen_cuts else max(cuts)
    cal_ck_dir = run_dir / f"ck_{cal_pct:03d}"
    print(f"[p5-attach] Using out-of-sample checkpoint ck_{cal_pct:03d} (strictly disjoint from [{cal_row:,}..{distinct_cap:,})) for blender calibration!", flush=True)
    net_cal = GolfoV3LM.from_pretrained(str(cal_ck_dir), torch_dtype=torch.float32).to(device).eval()
    params_cpu, cal_meta = calibrate_blender_on_val_proxy(net_cal, cal_bank, cal_bundle, canon_lut_t, device=device, decontam_filter=decontam_filter)
    del net_cal, cal_bank
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"[p5-attach] Calibrated blender in {time.monotonic()-t0:.1f}s: {cal_meta}", flush=True)

    # Pass 2: Single sequential pass exporting exact per-cut prefix tables for ck_010 .. ck_100!
    report = {"table_gb": round(bank.total_bytes() / 1e9, 3), "cal_meta": cal_meta, "cuts": {}}
    for pct in sorted(cuts):
        target_r = cut_rows[pct]
        ingest_to(target_r)
        cname = f"ck_{pct:03d}"
        src_cdir = run_dir / cname
        if not src_cdir.is_dir():
            print(f"[p5-attach] WARN missing {src_cdir}, skipping", flush=True)
            continue
        cdir = target_root / cname
        if target_root != run_dir:
            if cdir.exists():
                shutil.rmtree(cdir)
            cdir.mkdir(parents=True, exist_ok=True)
            for fn in src_cdir.iterdir():
                if fn.is_file() and fn.name != "corpus_mem_v2.safetensors":
                    dst = cdir / fn.name
                    try:
                        dst.hardlink_to(fn)
                    except OSError:
                        shutil.copy2(fn, dst)
        cm_tensors = {"canon_lut": torch.from_numpy(canon_lut.astype(np.int32))}
        for k, v in params_cpu.items():
            cm_tensors[f"param.{k}"] = v.float().contiguous()
        tot_elems = 0
        for i, t_entry in enumerate(bank.tables):
            sp = t_entry["spec"]
            tt = torch.from_numpy(t_entry["tag_tot"]).contiguous()
            cm_tensors[f"t{i}.tag_tot"] = tt
            tot_elems += tt.numel()
            if sp.k == 1:
                tc = torch.from_numpy(t_entry["tok_cnt"]).contiguous()
                cm_tensors[f"t{i}.tok_cnt"] = tc
                tot_elems += tc.numel()
            else:
                tk = torch.from_numpy(t_entry["toks"]).contiguous()
                cn = torch.from_numpy(t_entry["cnts"]).contiguous()
                cm_tensors[f"t{i}.toks"] = tk
                cm_tensors[f"t{i}.cnts"] = cn
                tot_elems += tk.numel() + cn.numel()
        save_file(cm_tensors, str(cdir / "corpus_mem_v2.safetensors"))

        # Inject self-contained pure-PyTorch hook into modeling_golfo_v3.py (idempotent!)
        mf_p = cdir / "modeling_golfo_v3.py"
        mf_src = mf_p.read_text(encoding="utf-8")
        marker = "# --- Pillar 5 v2.2 Self-Contained Pure-PyTorch Frozen Corpus Memory"
        if marker in mf_src:
            mf_src = mf_src[: mf_src.index(marker)].rstrip() + "\n"
        # Write via unlink-then-write so we NEVER mutate a hardlinked source file in run_dir!
        if target_root != run_dir and mf_p.exists():
            mf_p.unlink()
        mf_p.write_text(mf_src + hook_src, encoding="utf-8")
        report["cuts"][cname] = {
            "prefix_rows": target_r,
            "prefix_tokens": target_r * 1000,
            "buffer_elements": tot_elems,
            "active_elements_added": sum(sp.k for sp in P5_V22_SPECS),
            "lookup_flops_bound": 512 * target_r * 1000,
        }
        print(f"[p5-attach] Attached frozen Pillar 5 v2.2 to {cdir} (prefix={target_r:,} rows, {tot_elems/1e6:.1f}M buffer cells)", flush=True)

    (target_root / "pillar5_attach_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/pg_mmap_cache"))
    ap.add_argument("--max-rows", type=int, default=1_000_000)
    ap.add_argument("--distinct-rows", type=int, default=500_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--no-decontam-filter", action="store_true")
    args = ap.parse_args()
    cuts = tuple(int(x) for x in args.cuts.split(",") if x.strip())
    res = attach_all_cuts(args.run_dir, args.cache_dir, args.max_rows, args.distinct_rows, args.batch, cuts, not args.no_decontam_filter, args.out_dir)
    print(json.dumps(res, indent=2))
