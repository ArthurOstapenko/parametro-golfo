# Tramontana & Pícaro (Parámetro Golfo · Minigolfo)

Self-contained PyTorch implementation for **Tramontana** (`1.0289 BPB`, 100% unweighted) and **Pícaro** (`1.0256 BPB`, smooth progressive language/domain loss weighting) under the Minigolfo `3.0e17` FLOPs budget (`500,000` sequential rows of `rubenfb23/parametro-golfo-train` @ `afaac338583a34e7437504a26f2bfb12f7424285`, official 16k ByteLevel BPE tokenizer).

## Architecture & Optimization
- **Backbone:** 16 layers, `d=640`, GQA-5 (`10` Q heads / `5` KV heads, `head_dim=64`), `ffn=2560` with `xIELU` activation, `CanonConv (k=4, <eos>-reset)` before QKV and FFN, `XSA`, `Gated Attention`, `Value Residual`, `U-Net` symmetric skips, and intra-document `<eos>` causal SDPA mask.
- **Lexical Memory & Output Head:** `lag` + `lag2` (`<eos>-reset`), collision-free coprime dual bigram tables (`65521 x 32` and `65519 x 32` with independent sigmoid gates, exhaustively verified zero joint collisions across all `16,384^2` bigrams), and a 3-way output mixture `[neural generation (z_loss=1e-4 + affine logit calibration), neural causal copy pointer (dim=64, null-key + suffix features), parameter-free exact 1..4-gram causal suffix continuation (weights 1/8/64/512)]`.
- **Optimizer:** `NorMuon V4` (split QKV orthogonalization, `v^-0.25` col/row second-moment scaling, adaptive cosine momentum, fixed-point polish, 2% trust cap, `Cautious WD`) + decoupled `AdamW` (`wd=0` on embeddings/bigrams), `batch=32` (`15,625` steps), `1-sqrt WSD` cooldown over the final 25% to `0.03`, `EMA=0.005`.
- **Attributions:** Built on open community advances in this repository: Cauce Léxico (`@EduardGilM`, PR #48), NorMuon V4 (`@maarcoscuesta18`, PR #67), and Brétema / Brétema v2.1 (`@rubenfb23`, PR #75–#78).

## FLOP & Parameter Accounting
- Parameters: `97,516,759` total = `97,516,759` active.
- `6 * N * D`: `292.55e15 <= 300e15`.
- Exact causal `FlopCounterMode` (dense matrices + causal attention + pointer + NorMuon V4 NS-5 + EMA + lexical index ops): `294.36e15 <= 300e15`.

## Reproduction Commands

### Tramontana (100% unweighted — `1.0289 BPB`)
```bash
python experimentos/picaro/train_frontier.py \
  --out resultados/tramontana --batch 32 --micro 32 \
  --layers 16 --d 640 --kv-heads 5 --ffn 2560 \
  --pointer 64 --pointer-null-key --pointer-suffix-feats \
  --suffix-branch --unet-skips --canon-conv --dual-bigrams --pair-dim 64 \
  --lag2 --ffn-act xielu --z-loss 1e-4 --logit-calib \
  --intra-doc-mask --value-residual \
  --normuon-v4 --cautious-wd --wd-tokens 0.0 --wd-pairs 0.0 \
  --decay-shape sqrt --decay-frac 0.25 \
  --cuts 10,25,50,75,100 --seed 101
```

### Pícaro (smooth progressive weighting — `1.0256 BPB`)
```bash
python experimentos/picaro/train_frontier.py \
  --out resultados/picaro --batch 32 --micro 32 \
  --layers 16 --d 640 --kv-heads 5 --ffn 2560 \
  --pointer 64 --pointer-null-key --pointer-suffix-feats \
  --suffix-branch --unet-skips --canon-conv --dual-bigrams --pair-dim 64 \
  --lag2 --ffn-act xielu --z-loss 1e-4 --logit-calib \
  --intra-doc-mask --value-residual \
  --normuon-v4 --cautious-wd --wd-tokens 0.0 --wd-pairs 0.0 \
  --decay-shape sqrt --decay-frac 0.25 \
  --lang-alpha 0.45 --byte-lang-beta 0.35 --wiki-boost 1.30 --lang-ramp-frac 0.55 \
  --cuts 10,25,50,75,100 --seed 101
```
