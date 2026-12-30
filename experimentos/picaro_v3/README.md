# Pícaro v3 (`picaro-v3`) — Parámetro Golfo · Minigolfo

**`0.9597 BPB`** weighted (`ES 0.8764 | CA 0.9510 | GL 1.0100 | EU 1.0847`) on the official `evals/bpb_heldout` `v1.2-2026-12-28` exam (`lm_eval==0.4.13`, `dtype=float32`, `prefix_token_id=1`, `max_length=1000`, `trust_remote_code=True`), strictly respecting the Minigolfo 500,000-distinct-row rule (Shard 0 only, `filas_repetidas = 249,952`, `1.50` sequential epochs, `<= 3.0 × 10¹⁷` FLOPs) and passing PR #149 strict causality & cross-batch independence checks (`max_future_diff <= 1.91e-5`, `max_batch_diff <= 1.91e-5`, `logsumexp_err = 4.77e-7`).

## Key Innovations

1. **Data-Constrained IsoFLOP Optimum on Shard 0 (`1.50` Sequential Epochs + Anti-Overfit Regularization):**
   - Controlled `1/4`-scale IsoFLOP ablations (`~72 PF`, `250k` distinct rows, official `lm_eval` FP32) proved that `1.50` sequential epochs with mild multi-epoch regularization (`lex_dropout=0.10`, `resid_dropout=0.03`, `wd_pairs=0.03`) beats `1.00` epoch (`0` repeats) by **`−10.85 mBPB`** across all 4 languages (`1.0372` vs `1.0481`) and avoids the minority-language saturation seen at `2.0–3.0` epochs.
   - Strictly reads only the first `500,000` rows of `rubenfb23/parametro-golfo-train` (`afaac338583a34e7437504a26f2bfb12f7424285`) in exact sequential order, wrapping cleanly back to row `0` (`749,952` total rows read = `500,000` distinct + `249,952` repeated; Shards 1–3 are never opened).
2. **Deep Independent MoE Backbone (`18L × d=512`, `18/18` MoE-48 top-3 + Gated Shared):**
   - Decoupled GQA `8/2` (`Q=512 / KV=128`, `head_dim=64`), QK-Norm, RoPE, Soft-XSA, Head-Gated Attention, Value Residual `v0`, per-channel U-Net skips, widened **Canon-A/C (`k=8`)**, and **18 independent 48-expert MoE pools** (`864` total experts, `exp=320`, gated `shared=448`, 7-knot `C1` Spline-KAN, compiled BF16 `F.grouped_mm`).
   - **Language-Weighted MoE Router Balancing (`wRouter`) from Step 0:** weights both expert load accumulation and Switch aux-loss by target metric weights (`40/20/20/20 × byte^0.35`, `gamma=0.005` frozen at 90% + `aux=0.005`), eliminating 70%-ES Shard-0 expert starvation on CA/GL/EU.
3. **Multi-Depth Sparse & Morphological Memory:**
   - **10-table `lex_v6` (`10 × 262,144 × 96`)** UTF-8 ByteLevel hash tables (raw 2g/3g, canonical 2g/3g/4g/5g, skip-2g, 3-char & 4-char morphological suffix bigrams, prefix+suffix) + all-layer **`PLE rank=48`** + mid-layer re-gated injection.
   - **3-Depth DeepSeek Engram** (layers `5, 12` + `post_backbone` pre-readout) + **2-Depth Causal ROSA** (`L0` raw 6g + mid canonical `h_{j+1}`).
   - **MorphEmbed (`dim=48`)** (deterministic UTF-8 char 2..4-gram CSR composition) + **MoS-Morph (`rank=48`)** second generative head + full `512 → 16,384` LM head.
4. **Original Causal Error-Driven Fast-Weight Readout (`CausalDeltaReadout`) + 11-Branch `CopyAbstain`:**
   - Strictly causal intra-window (`j < t`, `j+1 <= t`) error-vector retrieval before the LM head (zero cross-call state, zero future/batch leakage).
   - 11-branch `CopyAbstain` verified output router (`[gen(MoS-Morph), 4-head multi-layer copy+induction pointer, 4 exact discounted suffix orders with U_k/C_k & H_k, 5-6g+1skip, ByteLevel canonical suffix]`) with exact `log p_gen(c_k)` verification and cross-branch corroboration.
5. **Optimization & 3-Phase Domain Annealing:**
   - **NorMuon V4 (`NS=5` trunk, `NS=3` batched 3D experts, Cautious WD `0.02`) + Fused AdamW** (`wd_head=0.01`, `wd_pairs=0.03`, `unet_scales wd=0`), `B=64` (`11,718` steps), WSD `1-sqrt` (`40%`, `floor=0.005`), EMA `0.0025`, `z_loss` decay, and **3-Phase Domain Annealing** (`1.60 → 3.00 → 5.50` Wiki boost at `0..60% / 60..80% / 80..100%`).
6. **Strict Shard-0 Frozen Corpus Transition Memory (`Pillar 5 v2.2`):**
   - 17 deterministic immortal open-addressed transition tables (`2..8`-gram + canonical `3..6`-gram, `764.4M` discrete cells = `1.83 GB`) built strictly from each checkpoint's sequential training prefix capped at `<= 500,000` Shard-0 rows (`ck_010: 74,944`, `ck_025: 187,456`, `ck_050: 374,976`, `ck_075: 500,000`, `ck_100: 500,000`).
   - Exact normalized sequential `PoE → Linear Kneser-Ney` blend (~105 scalar weights calibrated strictly inside Shard 0 using out-of-sample `ck_050` against `[497,500..500,000)` with decontamination-simulated span filtering — zero rows outside Shard 0 ever touched; `max|sum p - 1| = 4.77e-7`). Improves all 5 cuts cleanly (`0.9601 → 0.9597` at `ck_100`).

## Exact Results (`evals/bpb_heldout` v1.2, Seed 101, FP32, `max_length=1000`)

| Cut | Tokens (Distinct / Repeated) | ES | CA | GL | EU | Weighted BPB | Pure Neural |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 74.9M (74.9k / 0) | 1.0630 | 1.1858 | 1.2394 | 1.3522 | **1.1807** | 1.1837 |
| `ck_025` | 187.5M (187.5k / 0) | 0.9616 | 1.0634 | 1.1191 | 1.2155 | **1.0642** | 1.0658 |
| `ck_050` | 375.0M (375.0k / 0) | 0.9170 | 1.0061 | 1.0627 | 1.1495 | **1.0105** | 1.0117 |
| `ck_075` | 562.4M (500k / 62.4k) | 0.8918 | 0.9723 | 1.0297 | 1.1094 | **0.9790** | 0.9799 |
| **`ck_100`** | **750.0M (500k / 249.95k)** | **0.8764** | **0.9510** | **1.0100** | **1.0847** | **0.9597** | **0.9601** |

## Reproduction Commands

```bash
# 1. Train neural backbone strictly on Shard 0 (1.50 epochs, 11,718 steps, 1x B200, 1.165 GPU-hrs)
python3 -u train_v3.py \
  --out results/picaro-v3/s101 --cache-dir ./mmap_cache --track minigolfo --seed 101 \
  --batch 64 --micro 64 --distinct-rows 500000 --max-rows 750000 \
  --layers 18 --d 512 --head-dim 64 --attn-heads 8 --kv-heads 2 \
  --moe-pools 18 --moe-experts 48 --moe-topk 3 --moe-expert-dim 320 --moe-shared-dim 448 \
  --canon-kernel 8 --morph-dim 48 --mos-rank 48 --head-bottleneck-dim 0 \
  --lex-tables 10 --lex-buckets 262144 --lex-dim 96 --ple-rank 48 \
  --engram-layers 5,12 --engram-dim 32 --engram-buckets 65536 \
  --delta-dim 128 --delta-heads 2 --pointer-dim 128 --pointer-heads 4 \
  --lex-dropout 0.10 --resid-dropout 0.03 \
  --lr-muon 0.017 --lr-tokens 0.010 --lr-pairs 0.0085 --lr-head 0.0020 \
  --wd-muon 0.02 --wd-tokens 0.0 --wd-pairs 0.03 --wd-head 0.01 \
  --decay-frac 0.40 --decay-shape sqrt --lr-floor 0.005 --ema-rate 0.0025 \
  --phase1-frac 0.60 --lang-alpha-1 0.60 --byte-beta-1 0.50 --wiki-boost-1 1.60 \
  --lang-alpha-2 0.85 --byte-beta-2 0.70 --wiki-boost-2 3.00 \
  --phase2-frac 0.80 --lang-alpha-3 0.95 --byte-beta-3 0.85 --wiki-boost-3 5.50 \
  --cuts 10,25,50,75,100 --save-bf16-lookups --save-raw-ck100 --eval-proxy

# 2. Attach Strict Shard-0 frozen corpus transition tables (Pillar 5 v2.2) per cut
python3 -u attach_pillar5_v3.py \
  --run-dir results/picaro-v3/s101 --out-dir results/picaro-v3/s101_p5 \
  --cache-dir ./mmap_cache --max-rows 750000 --distinct-rows 500000 --batch 64 --cuts 10,25,50,75,100
```
