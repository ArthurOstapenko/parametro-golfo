"""Production Picaro v3 Trainer (GolfoV3LM, up to 2.000B tokens across shards 0..3, <= 3.0e17 FLOPs).

Supports:
- Pair-shared MoRE (64-96 experts top-2/3) with 3D NorMuon V4 NS-3 & cross-microbatch load balancing
- 2-Phase / 3-Phase Domain & Language Annealing with unbiased global_rw_norm + z_loss decay
- Preemption-proof atomic _resume/state.pt snapshots + Modal vol.commit() trigger + deadline guard
- Self-contained HF checkpoint export (modeling_golfo_v3.py + deterministic tokenizer buffers)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from model_v3 import GolfoV3Config, GolfoV3LM, build_tokenizer_tables  # noqa: E402
from optim_frontier import FrontierOptim  # noqa: E402
from train_frontier import (  # noqa: E402
    T,
    TRACK_CAPS,
    SharedMmapData,
    check_spark_thermal,
    compute_row_weights_mmap,
    ensure_tokenizer,
    load_state_snapshot,
    save_state_snapshot,
    slice_mmap_rows,
)


def compute_budget_v3(net: GolfoV3LM, opt: FrontierOptim, batch: int, steps: int, seq_len: int, device: str) -> dict:
    c = net.config
    n_tot = sum(p.numel() for p in net.parameters())
    stored_exp = sum(pool.w_up.numel() + pool.w_down.numel() for pool in net.pools)
    exec_exp = c.num_hidden_layers * c.moe_topk * 2 * c.moe_expert_dim * c.hidden_size
    sparse_lk = 0
    if net.lex_embs is not None:
        sparse_lk += sum((t.num_embeddings - 1) * t.embedding_dim for t in net.lex_embs)
    for eg in list(net.engrams.values()) + ([net.engram_post] if net.engram_post is not None else []):
        sparse_lk += sum((t.num_embeddings - 1) * t.embedding_dim for t in eg.embs)
    n_act = (n_tot - stored_exp - sparse_lk) + exec_exp
    tokens = batch * steps * seq_len
    flops_6nd = 6 * n_act * tokens

    ids = torch.randint(2, c.vocab_size, (1, seq_len), device=device, dtype=torch.long)
    y = torch.randint(2, c.vocab_size, (1, seq_len), device=device, dtype=torch.long)
    was_train = net.training
    net.eval()
    with torch.no_grad():
        ctx = torch.autocast("cuda", torch.bfloat16) if device.startswith("cuda") else torch.no_grad()
        with ctx, FlopCounterMode(display=False) as fc:
            net.objective(ids, y)
    if was_train:
        net.train()
    fwd_flops = fc.get_total_flops()
    full_attn = 4 * c.num_hidden_layers * c.num_attention_heads * c.head_dim * (seq_len ** 2)
    row_flops_causal = 3 * (fwd_flops - full_attn // 2)
    f_model = row_flops_causal * steps * batch
    f_muon = opt.total_flops(steps)
    f_ema = 3 * n_tot * steps
    f_idx = 64 * tokens
    f_tot = f_model + f_muon + f_ema + f_idx
    return {
        "parametros": int(n_tot),
        "activos": int(n_act),
        "tokens": int(tokens),
        "steps": int(steps),
        "batch": int(batch),
        "flops_6nd_active": int(flops_6nd),
        "flops_measured": int(f_tot),
        "breakdown": {
            "row_flops_causal": int(row_flops_causal),
            "model_and_attn": int(f_model),
            "muon": int(f_muon),
            "ema": int(f_ema),
            "indices": int(f_idx),
        },
    }


@torch.no_grad()
def eval_val_proxy_v3(net: GolfoV3LM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 32) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = val_bundle["tokens"], val_bundle["lids"], val_bundle["is_wiki"], val_bundle["row_bytes"]
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        if device.startswith("cuda"):
            with torch.autocast("cuda", torch.bfloat16):
                _, tok_nll = net.objective(ids_in, y_tg)
        else:
            _, tok_nll = net.objective(ids_in, y_tg)
        nll_sums[pos:end] = (tok_nll * (y_tg > 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)
    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, float(row_bytes[m].sum()))), 6)
        out["exam_mix"][lang] = round(0.824 * out["wiki"][lang] + 0.176 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def save_hf_checkpoint_v3(net: GolfoV3LM, state_dict: dict, tok_path: Path, dst: Path, bf16_lookups: bool = False):
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    save_sd = {}
    for k, v in state_dict.items():
        if bf16_lookups and v.is_floating_point() and (k.startswith("lex_embs.") or ".embs." in k):
            save_sd[k] = v.to(torch.bfloat16)
        else:
            save_sd[k] = v
    net.save_pretrained(tmp, state_dict=save_sd, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(SCRIPT_DIR / "model_v3.py", tmp / "modeling_golfo_v3.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_golfo_v3.GolfoV3Config",
        "AutoModelForCausalLM": "modeling_golfo_v3.GolfoV3LM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/pg_mmap_cache"))
    ap.add_argument("--track", choices=("minigolfo", "golfo"), default="minigolfo")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=64)
    ap.add_argument("--max-rows", type=int, default=500_000)
    ap.add_argument("--distinct-rows", type=int, default=0, help="Max distinct sequential prefix rows (PR #155: auto-capped at 500000 for minigolfo; wraps strictly from row 0 if max_rows > distinct_rows)")
    ap.add_argument("--stop", type=int, default=None)
    # Architecture
    ap.add_argument("--layers", type=int, default=14)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--moe-pools", type=int, default=7)
    ap.add_argument("--moe-experts", type=int, default=64)
    ap.add_argument("--moe-topk", type=int, default=3)
    ap.add_argument("--moe-expert-dim", type=int, default=256)
    ap.add_argument("--moe-shared-dim", type=int, default=448)
    ap.add_argument("--no-gated-shared", action="store_true")
    ap.add_argument("--no-wrouter", action="store_true", help="Disable language-weighted MoE router balancing (40/20/20/20 x byte^0.35)")
    ap.add_argument("--canon-kernel", type=int, default=4)
    ap.add_argument("--moe-aux-weight", type=float, default=0.005)
    ap.add_argument("--moe-router-gamma", type=float, default=0.005)
    ap.add_argument("--ffn-act", choices=("splinekan", "relu2"), default="splinekan")
    ap.add_argument("--no-morph-embed", action="store_true")
    ap.add_argument("--morph-dim", type=int, default=64)
    ap.add_argument("--no-mos-morph", action="store_true")
    ap.add_argument("--mos-rank", type=int, default=64)
    ap.add_argument("--head-bottleneck-dim", type=int, default=0)
    ap.add_argument("--lex-tables", type=int, default=8)
    ap.add_argument("--lex-buckets", type=int, default=262144)
    ap.add_argument("--lex-dim", type=int, default=96)
    ap.add_argument("--no-lex-mid", action="store_true")
    ap.add_argument("--ple-rank", type=int, default=32)
    ap.add_argument("--engram-layers", type=str, default="4,9")
    ap.add_argument("--no-engram-post", action="store_true")
    ap.add_argument("--engram-dim", type=int, default=32)
    ap.add_argument("--engram-buckets", type=int, default=65536)
    ap.add_argument("--no-rosa-l0", action="store_true")
    ap.add_argument("--no-rosa-mid", action="store_true")
    ap.add_argument("--no-delta-readout", action="store_true")
    ap.add_argument("--delta-dim", type=int, default=128)
    ap.add_argument("--delta-heads", type=int, default=2)
    ap.add_argument("--pointer-dim", type=int, default=128)
    ap.add_argument("--pointer-heads", type=int, default=4)
    ap.add_argument("--no-induction-ptr", action="store_true")
    ap.add_argument("--no-copy-abstain", action="store_true")
    ap.add_argument("--no-canon-suffix", action="store_true")
    ap.add_argument("--no-suffix-discount", action="store_true")
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--lex-dropout", type=float, default=0.0)
    ap.add_argument("--resid-dropout", type=float, default=0.0)
    # Optimizer & schedule
    ap.add_argument("--lr-muon", type=float, default=0.018)
    ap.add_argument("--lr-tokens", type=float, default=0.010)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0020)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.0)
    ap.add_argument("--wd-head", type=float, default=0.01)
    ap.add_argument("--ns-iters", type=int, default=5)
    ap.add_argument("--expert-ns-iters", type=int, default=3)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--decay-shape", choices=("linear", "sqrt", "cosine"), default="sqrt")
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.002)
    ap.add_argument("--use-ademamix", action="store_true")
    ap.add_argument("--ademamix-alpha", type=float, default=5.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.999)
    ap.add_argument("--ademamix-warmup-frac", type=float, default=0.25)
    # 2-Phase / 3-Phase Domain Annealing
    ap.add_argument("--phase1-frac", type=float, default=0.60)
    ap.add_argument("--lang-alpha-1", type=float, default=0.60)
    ap.add_argument("--byte-beta-1", type=float, default=0.50)
    ap.add_argument("--wiki-boost-1", type=float, default=1.60)
    ap.add_argument("--lang-alpha-2", type=float, default=0.85)
    ap.add_argument("--byte-beta-2", type=float, default=0.70)
    ap.add_argument("--wiki-boost-2", type=float, default=2.80)
    ap.add_argument("--phase2-frac", type=float, default=1.00)  # <1.0 enables 3rd cooldown phase (e.g. 0.80)
    ap.add_argument("--lang-alpha-3", type=float, default=0.95)
    ap.add_argument("--byte-beta-3", type=float, default=0.85)
    ap.add_argument("--wiki-boost-3", type=float, default=5.50)
    ap.add_argument("--z-loss-end-scale", type=float, default=0.5)
    # Runtime
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--save-bf16-lookups", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--resume-every-min", type=float, default=3.0)
    ap.add_argument("--commit-trigger", type=Path, default=None)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--thermal-guard", action="store_true")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.0)
    ap.add_argument("--allow-over-cap", action="store_true")
    return ap


def run_training_v3(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.gpu_mem_frac > 0.0:
            torch.cuda.set_per_process_memory_fraction(float(args.gpu_mem_frac), 0)
    args.out.mkdir(parents=True, exist_ok=True)
    cap_flops = TRACK_CAPS[args.track]

    batch = args.batch
    micro = min(args.micro, batch)
    while batch % micro != 0 and micro > 1:
        micro -= 1
    steps = args.max_rows // batch
    total_rows_read = steps * batch
    # PR #155 strict Shard-0 cap: Minigolfo NEVER reads more than 500,000 distinct rows!
    if args.distinct_rows > 0:
        distinct_rows = int(args.distinct_rows)
    else:
        distinct_rows = 500_000 if args.track == "minigolfo" else 2_000_000
    if args.track == "minigolfo" and distinct_rows > 500_000:
        raise ValueError(f"PR #155 violation: minigolfo distinct_rows={distinct_rows} > 500,000!")
    distinct_rows = min(distinct_rows, total_rows_read) if distinct_rows > total_rows_read else distinct_rows
    repeated_rows = max(0, total_rows_read - distinct_rows)

    tok_path = ensure_tokenizer(args.cache_dir)
    tbls = build_tokenizer_tables(tok_path)
    mmap_data = SharedMmapData(args.cache_dir)
    segs, lang_ids, is_wiki = mmap_data.open_prefix(distinct_rows)

    rw_p1 = compute_row_weights_mmap(segs, lang_ids, is_wiki, args.lang_alpha_1, args.byte_beta_1, args.wiki_boost_1, False, None)
    rw_p2 = compute_row_weights_mmap(segs, lang_ids, is_wiki, args.lang_alpha_2, args.byte_beta_2, args.wiki_boost_2, False, None)
    rw_p3 = (
        compute_row_weights_mmap(segs, lang_ids, is_wiki, args.lang_alpha_3, args.byte_beta_3, args.wiki_boost_3, False, None)
        if args.phase2_frac < 0.999
        else None
    )
    # Language-weighted MoE router balance from Step 0 (40/20/20/20 x byte^0.35, wiki_boost=1.0 -> fixes 70%-ES starvation!)
    router_w_all = (
        compute_row_weights_mmap(segs, lang_ids, is_wiki, 1.0, 0.35, 1.0, False, None)
        if not args.no_wrouter
        else None
    )
    val_bundle = mmap_data.load_val_proxy(tok_path) if args.eval_proxy else None

    def _slice_wrapped_rows(r0: int, n_b: int):
        s0 = r0 % distinct_rows
        if s0 + n_b <= distinct_rows:
            s1 = s0 + n_b
            return (
                slice_mmap_rows(segs, s0, s1),
                lang_ids[s0:s1],
                rw_p1[s0:s1],
                rw_p2[s0:s1],
                rw_p3[s0:s1] if rw_p3 is not None else None,
                router_w_all[s0:s1] if router_w_all is not None else None,
            )
        # Wrap cleanly back to row 0 in exact sequential order (PR #155)
        take1 = distinct_rows - s0
        take2 = n_b - take1
        rows_c = np.concatenate([slice_mmap_rows(segs, s0, distinct_rows), slice_mmap_rows(segs, 0, take2)], axis=0)
        lids_c = np.concatenate([lang_ids[s0:distinct_rows], lang_ids[0:take2]], axis=0)
        w1_c = np.concatenate([rw_p1[s0:distinct_rows], rw_p1[0:take2]], axis=0)
        w2_c = np.concatenate([rw_p2[s0:distinct_rows], rw_p2[0:take2]], axis=0)
        w3_c = np.concatenate([rw_p3[s0:distinct_rows], rw_p3[0:take2]], axis=0) if rw_p3 is not None else None
        rt_c = np.concatenate([router_w_all[s0:distinct_rows], router_w_all[0:take2]], axis=0) if router_w_all is not None else None
        return rows_c, lids_c, w1_c, w2_c, w3_c, rt_c

    engram_layers = tuple(int(x) for x in args.engram_layers.split(",") if x.strip())
    cfg = GolfoV3Config(
        vocab_size=16384,
        hidden_size=args.d,
        num_hidden_layers=args.layers,
        head_dim=args.head_dim,
        num_attention_heads=args.attn_heads,
        num_kv_heads=args.kv_heads,
        moe_pools=args.moe_pools,
        moe_experts=args.moe_experts,
        moe_topk=args.moe_topk,
        moe_expert_dim=args.moe_expert_dim,
        moe_shared_dim=args.moe_shared_dim,
        moe_gated_shared=not args.no_gated_shared,
        moe_bias_balance=True,
        moe_weighted_balance=not args.no_wrouter,
        moe_aux_weight=args.moe_aux_weight,
        canon_kernel=args.canon_kernel,
        ffn_act=args.ffn_act,
        use_morph_embed=not args.no_morph_embed,
        morph_count=int(tbls["morph_count"]),
        morph_flat_len=int(tbls["morph_flat_len"]),
        morph_dim=args.morph_dim,
        use_mos_morph=not args.no_mos_morph,
        mos_rank=args.mos_rank,
        head_bottleneck_dim=args.head_bottleneck_dim,
        lex_tables=args.lex_tables,
        lex_buckets=args.lex_buckets,
        lex_dim=args.lex_dim,
        lex_mid_inject=not args.no_lex_mid,
        ple_rank=args.ple_rank,
        engram_layers=engram_layers,
        engram_post_backbone=not args.no_engram_post,
        engram_dim=args.engram_dim,
        engram_buckets=args.engram_buckets,
        rosa_l0=not args.no_rosa_l0,
        rosa_mid=not args.no_rosa_mid,
        use_delta_readout=not args.no_delta_readout,
        delta_dim=args.delta_dim,
        delta_heads=args.delta_heads,
        pointer_dim=args.pointer_dim,
        pointer_heads=args.pointer_heads,
        use_induction_ptr=not args.no_induction_ptr,
        use_copy_abstain=not args.no_copy_abstain,
        use_canon_suffix=not args.no_canon_suffix,
        use_suffix_discount=not args.no_suffix_discount,
        z_loss_weight=args.z_loss,
        lex_dropout=args.lex_dropout,
        resid_dropout=args.resid_dropout,
        max_position_embeddings=T,
    )

    torch.manual_seed(args.seed)
    net = GolfoV3LM(cfg).to(device).train()
    net.load_tokenizer_tables(tok_path)
    ema = {k: v.clone() for k, v in net.state_dict().items()}

    warmup = max(1, round(30 * (25.0 / batch)))
    ramp = max(1, round(1000 * (25.0 / batch)))
    opt = FrontierOptim(
        net, batch=batch,
        lr_muon=args.lr_muon, lr_tokens=args.lr_tokens, lr_pairs=args.lr_pairs, lr_head=args.lr_head,
        wd_muon=args.wd_muon, wd_tokens=args.wd_tokens, wd_pairs=args.wd_pairs, wd_head=args.wd_head,
        ns_iters=args.ns_iters, expert_ns_iters=args.expert_ns_iters,
        normuon_v4=True, expert_opt="muon", cautious_wd=True,
        warmup=warmup, ramp=ramp, decay_frac=args.decay_frac, decay_shape=args.decay_shape, floor=args.lr_floor,
        use_ademamix=args.use_ademamix, ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3, ademamix_warmup_frac=args.ademamix_warmup_frac,
    )

    budget = compute_budget_v3(net, opt, batch, steps, T, device)
    budget["distinct_rows"] = int(distinct_rows)
    budget["total_rows_read"] = int(total_rows_read)
    budget["repeated_rows"] = int(repeated_rows)
    budget["epochs"] = round(float(total_rows_read) / max(1.0, float(distinct_rows)), 4)
    print("BUDGET_V3:", json.dumps(budget), flush=True)
    if not args.allow_over_cap and (budget["flops_measured"] > cap_flops or budget["flops_6nd_active"] > cap_flops):
        raise ValueError(f"Over {args.track} cap: MEAS={budget['flops_measured']} 6ND={budget['flops_6nd_active']} > {cap_flops}")

    start_step, elapsed_prev, swa_n = 0, 0.0, 0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev, swa_n = load_state_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED {args.out.name} from step {start_step}/{steps}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    stop = args.stop if args.stop is not None else steps

    obj_fn = torch.compile(net.objective, dynamic=False) if (not args.no_compile and device.startswith("cuda")) else net.objective

    meta = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, budget=budget)
    tmp_r = args.out / "receta.json.tmp"
    tmp_r.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_r, args.out / "receta.json")

    sd_now = net.state_dict()
    fp_keys = [k for k, v in sd_now.items() if v.is_floating_point()]
    params = [sd_now[k] for k in fp_keys]
    ema_t = [ema[k] for k in fp_keys]

    preempted = [False]
    def _on_sig(signum, _frame):
        preempted[0] = True
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    def _touch_commit():
        if args.commit_trigger is not None:
            try:
                args.commit_trigger.parent.mkdir(parents=True, exist_ok=True)
                args.commit_trigger.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            except OSError:
                pass

    t0 = time.monotonic()
    last_resume_t = t0
    n_micro = batch // micro
    log_path = args.out / "log.jsonl"
    lang_names = ("es", "ca", "gl", "eu")
    lang_acc = np.zeros(4, dtype=np.float64)
    lang_cnt = np.zeros(4, dtype=np.float64)
    z_sc_t = torch.ones((), device=device, dtype=torch.float32)

    for step in range(start_step + 1, stop + 1):
        if args.thermal_guard and step % 20 == 0:
            check_spark_thermal(95.0)
        frac = (step - 1) / max(1, steps - 1)
        row_start = (step - 1) * batch
        rows_np, lids_b, w1_b, w2_b, w3_b, rt_b = _slice_wrapped_rows(row_start, batch)

        # 2-Phase / 3-Phase Domain Annealing:
        # 0..phase1_frac: 1 -> rw_p1; phase1_frac..phase2_frac: rw_p1 -> rw_p2; phase2_frac..1: rw_p2 -> rw_p3
        if frac <= args.phase1_frac:
            g1 = frac / max(1e-6, args.phase1_frac)
            rw_np = (1.0 - g1) + g1 * w1_b
            z_sc = 1.0
        elif w3_b is None or frac <= args.phase2_frac:
            denom2 = max(1e-6, (args.phase2_frac if w3_b is not None else 1.0) - args.phase1_frac)
            g2 = (frac - args.phase1_frac) / denom2
            rw_np = (1.0 - g2) * w1_b + g2 * w2_b
            z_sc = 1.0 + ((frac - args.phase1_frac) / max(1e-6, 1.0 - args.phase1_frac)) * (args.z_loss_end_scale - 1.0)
        else:
            g3 = (frac - args.phase2_frac) / max(1e-6, 1.0 - args.phase2_frac)
            rw_np = (1.0 - g3) * w2_b + g3 * w3_b
            z_sc = 1.0 + ((frac - args.phase1_frac) / max(1e-6, 1.0 - args.phase1_frac)) * (args.z_loss_end_scale - 1.0)
        z_sc_t.fill_(z_sc)

        opt.adam.zero_grad(set_to_none=True)
        if getattr(opt, "sparse_adam", None) is not None:
            opt.sparse_adam.zero_grad(set_to_none=True)
        for p in net.parameters():
            if p.grad is not None:
                p.grad = None

        loss_val = 0.0
        unw_val = 0.0
        for mi in range(n_micro):
            a_i, b_i = mi * micro, (mi + 1) * micro
            mb = torch.from_numpy(rows_np[a_i:b_i].astype(np.int64, copy=False)).to(device, non_blocking=True)
            rw_mb = torch.from_numpy(rw_np[a_i:b_i].astype(np.float32, copy=False)).to(device, non_blocking=True)
            rtw_mb = torch.from_numpy(rt_b[a_i:b_i].astype(np.float32, copy=False)).to(device, non_blocking=True) if rt_b is not None else None
            ids_in, y_tg = mb[:, :-1], mb[:, 1:]
            with torch.autocast("cuda", torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                loss_mb, tok_nll = obj_fn(ids_in, y_tg, rw_mb, True, z_sc_t, rtw_mb)
            (loss_mb / n_micro).backward()
            loss_val += float(loss_mb.detach().item()) / n_micro
            row_nll = tok_nll.mean(dim=-1).cpu().numpy()
            unw_val += float(row_nll.mean()) / n_micro
            mb_lids = lids_b[a_i:b_i]
            for li in range(4):
                m_l = mb_lids == li
                if m_l.any():
                    lang_acc[li] += float(row_nll[m_l].sum())
                    lang_cnt[li] += float(m_l.sum())

        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item())
        lr_now = opt.step(step - 1, steps)
        # Update MoRE router biases once per full step using accumulated cross-microbatch load; freeze at 90%
        if frac < 0.90:
            net.update_router_biases(args.moe_router_gamma)
        else:
            for layer in net.layers:
                layer._load_acc.zero_()

        rate = max(args.ema_rate, 1.0 / step)
        torch._foreach_lerp_(ema_t, params, rate)

        elapsed = elapsed_prev + (time.monotonic() - t0)
        if step in (1, 2, 3) or step % 100 == 0 or step in cuts or step == stop:
            vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.startswith("cuda") else 0.0
            rec = {
                "step": step, "tokens": step * batch * T, "loss": round(loss_val, 5), "unw_nll": round(unw_val, 5),
                "lang_nll": {lang_names[li]: round(float(lang_acc[li] / max(1.0, lang_cnt[li])), 5) for li in range(4)},
                "grad": round(gnorm, 4), "lr": round(lr_now, 7), "sec": round(elapsed, 2), "vram_gib": round(vram, 2),
            }
            lang_acc[:] = 0.0; lang_cnt[:] = 0.0
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

        if step in cuts:
            pct = cuts[step]
            cname = f"ck_{pct:03d}"
            # Refresh persistent non-fp buffers (canon_table, router_bias, etc.) into ema dict before saving
            sd_cur = net.state_dict()
            for k, v in sd_cur.items():
                if not v.is_floating_point() or k.endswith("router_bias"):
                    ema[k].copy_(v)
            save_hf_checkpoint_v3(net, ema, tok_path, args.out / cname, bf16_lookups=args.save_bf16_lookups)
            print(f"Saved HF checkpoint {cname}", flush=True)
            if pct == 100 and args.save_raw_ck100:
                save_hf_checkpoint_v3(net, sd_cur, tok_path, args.out / "ck_100_raw", bf16_lookups=args.save_bf16_lookups)
                print("Saved HF checkpoint ck_100_raw", flush=True)
            _touch_commit()

        now_m = time.monotonic()
        need_exit = preempted[0] or (args.deadline_epoch > 0.0 and time.time() >= args.deadline_epoch)
        if need_exit or (args.resume_every_min > 0 and (now_m - last_resume_t) >= args.resume_every_min * 60.0):
            save_state_snapshot(resume_file, step, elapsed, net, ema, opt, swa_n)
            last_resume_t = now_m
            _touch_commit()
            if need_exit:
                print(f"GRACEFUL PREEMPT/DEADLINE SAVE {args.out.name} at step {step}/{steps}", flush=True)
                return {"status": "paused", "step": step, "steps": steps}

    elapsed_final = elapsed_prev + (time.monotonic() - t0)
    proxy_res = None
    if val_bundle is not None:
        sd_cur = net.state_dict()
        for k, v in sd_cur.items():
            if not v.is_floating_point() or k.endswith("router_bias"):
                ema[k].copy_(v)
        proxy_res = eval_val_proxy_v3(net, ema, val_bundle, device, batch_size=min(32, micro))
        (args.out / "proxy_eval.json").write_text(json.dumps(proxy_res, indent=2) + "\n", encoding="utf-8")
        print("PROXY_V3:", json.dumps(proxy_res), flush=True)

    resumen = {
        "args": meta["args"],
        "budget": budget,
        "elapsed_s": round(elapsed_final, 2),
        "tok_per_s": round((stop * batch * T) / max(1e-6, elapsed_final), 1),
        "proxy_eval": proxy_res,
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    _touch_commit()
    return resumen


if __name__ == "__main__":
    run_training_v3(build_parser().parse_args())
