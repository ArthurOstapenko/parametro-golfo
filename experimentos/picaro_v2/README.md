# Pícaro v2 (`picaro-v2`) — Minigolfo 0.9665 BPB (`max_length=1000`)

Self-contained training and model code for **`picaro-v2`** (`GolfoFrontierLM`), the first legitimate `< 1.0000 BPB` model on the Parámetro Golfo Minigolfo track (`<= 3.0e17` FLOPs, strict `max_length=1000`, official 16k BPE tokenizer, `rubenfb23/parametro-golfo-train` @ `afaac338583a34e7437504a26f2bfb12f7424285`).

## Key Innovations

1. **Chinchilla IsoFLOP Data Scaling (`1.0B` tokens, shards `0+1` strict sequential prefix) + All-12-Layer Fine-Grained Sparse MoE-16 (`12L d=512`, `GQA 8/4`, `shared=576 + 16x576 top-2`, `48.07M` active / `197.49M` total):** Doubles token exposure on all four Iberian languages (`100M` EU/GL/CA tokens each) within `6*N_active*D = 2.884e17 <= 3.0e17` and full conservative causal `FlopCounterMode` + `NorMuon` + `EMA` = `2.930e17 <= 3.0e17`.
2. **Dual MoE Load Balancing (Zero Collapse):** Combines FP32 aux-loss-free router bias balancing (`gamma=0.005`, frozen at 90%) with microbatch Switch auxiliary loss (`0.005`, building on `@maarcoscuesta18` PR #108), keeping all 192 experts active via fused BF16 `F.grouped_mm`.
3. **4-Table Canonicalized Coprime Sparse Lexical Memory (`lex_v3`, `50.3M` lookup params):** Four coprime hash tables (`131071 / 131063 / 131059 / 131041 x 96`): raw bigram + NFKC/lowercased/space-stripped canonical bigram, trigram, and 4-gram (extending `@rubenfb23` PR #75/#77, `@EduardGilM` PR #48, and `@Jamarlli` PR #98), with deterministic `canon_table` persistent buffer (`0` matmul FLOPs).
4. **7-Knot Per-Channel C1 Quadratic Spline-KAN + Layer-0 Causal ROSA + Canon-A/C (`k=4`) + Value Residual + Per-Channel U-Net Skips + XSA + Gated Attention + Intra-Doc SDPA Mask:** Combines `@EduardGilM` PR #89/#100 and `@Iznardo` PR #105/#109 with `wd=0.0` on spline coefficients and shared per-layer expert splines to preserve fused `F.grouped_mm`.
5. **8-Branch Adaptive Output (`[gen, ptr0(64), ptr1(64), 1-gram, 2-gram, 3-gram, 4-gram, 5-6-gram+1-skip]`):** Routes two independent 64-dim neural copy heads (each with learned temperature, 32 logarithmic distance buckets, causal frequency bias, `1..3-gram` continuation lexical bonus, strict `<eos>` reset, and null-key escape) alongside five order-specific recency-decayed causal suffix branches plus six zero-FLOP match statistics fed into the 8-way contextual router.
6. **NorMuon V4 (`NS-5` trunk / `NS-3` all 16 experts) + Cautious WD + `1-sqrt` WSD + EMA (`0.0025`) + Unbiased Global Smooth Language/Domain Ramp (`global_rw_norm`).**

## Exact Reproducible Command

```bash
python3 experimentos/picaro_v2/train_frontier.py \
  --out results/picaro_v2 \
  --track minigolfo --seed 101 \
  --batch 64 --micro 64 --max-rows 1000000 \
  --layers 12 --d 512 --kv-heads 4 --ffn 1728 \
  --pairs 0 --lex-v3-tables 4 --lex-v3-buckets 131072 --lex-v3-dim 96 --lex-v3-canon \
  --lag2 --canon-conv --ffn-act splinekan \
  --pointer 128 --pointer-heads 2 --pointer-scale 1.65 --pointer-null-key \
  --suffix-branch --rosa-layer0 --adaptive-output-v4 --pointer-dist-buckets 32 \
  --unet-skips --unet-per-channel --intra-doc-mask --value-residual \
  --moe-layers 0,1,2,3,4,5,6,7,8,9,10,11 --moe-experts 16 --moe-topk 2 \
  --moe-bias-balance --moe-aux-weight 0.005 --moe-router-gamma 0.005 \
  --z-loss 0.0001 --logit-calib \
  --optim muon --normuon-v4 --expert-opt muon --cautious-wd \
  --ns-iters 5 --expert-ns-iters 3 \
  --lr-muon 0.016 --lr-tokens 0.009 --lr-pairs 0.008 --lr-head 0.0018 \
  --wd-muon 0.02 --wd-tokens 0.0 --wd-pairs 0.0 \
  --decay-frac 0.40 --decay-shape sqrt --lr-floor 0.03 --ema-rate 0.0025 \
  --lang-alpha 0.55 --byte-lang-beta 0.45 --lang-ramp-frac 0.55 \
  --wiki-boost 1.45 --global-rw-norm \
  --cuts 10,25,50,75,100 --save-raw-ck100
```

## Official `lm_eval==0.4.13` FP32 (`v1.2`, `max_length=1000`, `prefix_token_id=1`)

| Cut | Weighted BPB | ES (40%) | CA (20%) | GL (20%) | EU (20%) |
|---|---:|---:|---:|---:|---:|
| `ck_010` | `1.1628` | `1.0432` | `1.1659` | `1.2211` | `1.3407` |
| `ck_025` | `1.0673` | `0.9636` | `1.0645` | `1.1229` | `1.2219` |
| `ck_050` | `1.0226` | `0.9263` | `1.0180` | `1.0755` | `1.1671` |
| `ck_075` | `0.9900` | `0.8998` | `0.9824` | `1.0413` | `1.1266` |
| **`ck_100`** | **`0.9665`** | **`0.8806`** | **`0.9577`** | **`1.0166`** | **`1.0972`** |
