"""Frontier optimizer suite: Muon, Polar Express NS-k, NorMuon variance-normalized updates, Cautious WD, WSD."""
from __future__ import annotations

import math
import torch

# Polar Express optimal minimax polynomial coefficients for steps 1..5 (Amsel et al. 2025)
POLAR_EXPRESS_COEFFS = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
)


class FrontierOptim:
    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_muon: float = 0.010,
        lr_tokens: float = 0.007,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0014,
        lr_scalar: float = 0.008,
        wd_muon: float = 0.02,
        wd_tokens: float = 0.1,
        wd_pairs: float = 0.08,
        wd_head: float = 0.1,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        polar_express: bool = False,
        normuon: bool = False,
        normuon_v4: bool = False,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 1000,
        decay_frac: float = 0.45,
        decay_shape: str = "linear",  # "linear", "sqrt", "cosine"
        floor: float = 0.03,
        expert_opt: str = "muon",     # "muon" or "adamw"
        cautious_wd: bool = False,
        use_ademamix: bool = False,
        ademamix_alpha: float = 5.0,
        ademamix_beta3: float = 0.999,
        ademamix_warmup_frac: float = 0.25,
    ):
        self.lr_muon = lr_muon
        self.wd_muon = wd_muon
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.polar_express = polar_express
        self.normuon = normuon
        self.normuon_v4 = normuon_v4
        self.normuon_power = normuon_power
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd
        self.use_ademamix = use_ademamix
        self.ademamix_alpha = float(ademamix_alpha)
        self.ademamix_beta3 = float(ademamix_beta3)
        self.ademamix_warmup_frac = float(ademamix_warmup_frac)
        self.beta1 = 0.9
        self.beta2 = beta2_base ** (batch / beta2_ref_batch)
        self.eps = 1e-8

        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        self.groups_3d: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        sparse_adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        cfg = getattr(model, "config", None)
        self.d_model = getattr(cfg, "hidden_size", 768)
        self.q_dim = getattr(cfg, "num_attention_heads", self.d_model // 64) * getattr(cfg, "head_dim", 64)
        self.kv_dim = getattr(cfg, "num_kv_heads", 4) * getattr(cfg, "head_dim", 64)

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_pool_3d = p.ndim == 3 and name.startswith("pools.") and name.endswith((".w_up", ".w_down"))
            if is_pool_3d and expert_opt == "muon":
                role = "exp_up" if name.endswith(".w_up") else "exp_down"
                self.groups_3d.setdefault((p.shape[1], p.shape[2], role), []).append(p)
                continue
            is_expert_w = (".expand." in name or ".reduce." in name)
            is_small_2d = (
                p.ndim != 2
                or name.endswith(("router.weight", "gla_decay.weight"))
                or ".canon_" in name
                or ".mhc_" in name
                or ".dw_conv." in name
                or "spline_coeff" in name
                or min(p.shape) < 32
            )
            use_muon = (
                p.ndim == 2
                and not is_small_2d
                and (
                    name.startswith("layers.")
                    or name.startswith("delta_readout.")
                    or name in ("lex_proj.weight", "lex_mid_proj.weight")
                    or (name.startswith(("engrams.", "engram_post.")) and name.endswith((".w_k.weight", ".w_v.weight")))
                )
                and (expert_opt == "muon" or not is_expert_w)
            )
            if use_muon:
                if is_expert_w:
                    role = "exp_up" if ".expand." in name else "exp_down"
                else:
                    role = "qkv" if name.endswith("qkv.weight") else ("up" if ".up.weight" in name else "std")
                self.groups.setdefault((p.shape[0], p.shape[1], role), []).append(p)
            else:
                if (
                    p.ndim != 2
                    or ".canon_" in name
                    or ".mhc_" in name
                    or ".dw_conv." in name
                    or "spline_coeff" in name
                    or name in (
                        "unet_scales", "ptr_dist_bias", "ptr_lex_bias_h", "suf_v3_gate.weight",
                        "rosa_gate.weight", "rosa_mid_gate.weight",
                    )
                ):
                    lr, wd = lr_scalar, 0.0
                elif name == "tokens.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif (
                    name in ("pairs.weight", "pairs_a.weight", "pairs_b.weight", "trigrams.weight", "fourgrams.weight")
                    or (
                        name.startswith(("lex_v3_embs.", "lex_embs.", "engrams.", "engram_post."))
                        and name.endswith(".weight")
                        and (".embs." in name or "lex_" in name)
                    )
                ):
                    # Sparse large-bucket hash tables: ALWAYS pure AdamW (never AdEMAMix, which drifts idle buckets!)
                    lr, wd = lr_pairs, wd_pairs
                    if self.use_ademamix:
                        sparse_adam_buckets.setdefault((lr, wd), []).append(p)
                        continue
                elif name in ("morph_emb.weight", "mos_base.weight"):
                    lr, wd = lr_pairs, wd_pairs
                elif is_expert_w or is_pool_3d:
                    lr, wd = lr_head * 2.0, 0.05
                else:
                    lr, wd = lr_head, wd_head
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2 = self.beta2
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in adam_buckets.items()],
            betas=(self.beta1, beta2),
            fused=is_cuda,
        )
        self.sparse_adam = (
            torch.optim.AdamW(
                [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in sparse_adam_buckets.items()],
                betas=(self.beta1, beta2),
                fused=is_cuda,
            )
            if sparse_adam_buckets
            else None
        )
        # Dual-timescale AdEMAMix state (Pagliardini et al., ICLR 2025; PR #138 -3.9 mBPB / -5.2 EU)
        self._adema_m1: list[list[torch.Tensor]] = []
        self._adema_m2: list[list[torch.Tensor]] = []
        self._adema_v: list[list[torch.Tensor]] = []
        if self.use_ademamix:
            for grp in self.adam.param_groups:
                ps = grp["params"]
                self._adema_m1.append([torch.zeros_like(p, dtype=torch.float32) for p in ps])
                self._adema_m2.append([torch.zeros_like(p, dtype=torch.float32) for p in ps])
                self._adema_v.append([torch.zeros_like(p, dtype=torch.float32) for p in ps])
        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        self.buffers_3d = [ps[0].new_zeros(sum(p.shape[0] for p in ps), m, n) for (m, n, _), ps in self.groups_3d.items()]
        # Second-moment buffers: row-wise for std/qkv/exp_down, col-wise for MLP up / exp_up (PR #67 NorMuon V4!)
        self.row_v = []
        self.row_v_3d = []
        if normuon or normuon_v4:
            for (m, n, role), ps in self.groups.items():
                if normuon_v4 and role in ("up", "exp_up"):
                    self.row_v.append(ps[0].new_zeros(len(ps), 1, n))
                else:
                    self.row_v.append(ps[0].new_zeros(len(ps), m, 1))
            for (m, n, role), ps in self.groups_3d.items():
                tot_e = sum(p.shape[0] for p in ps)
                if normuon_v4 and role == "exp_up":
                    self.row_v_3d.append(ps[0].new_zeros(tot_e, 1, n))
                else:
                    self.row_v_3d.append(ps[0].new_zeros(tot_e, m, 1))

    def muon_flops_per_step(self) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        total = 0
        for (m, n, role), g in self.groups.items():
            iters = self.expert_ns_iters if role in ("exp_up", "exp_down") else self.ns_iters
            if self.normuon_v4 and role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_cost = 2 * ns_cost(self.q_dim // 2, n, iters) if self.q_dim % 2 == 0 else ns_cost(self.q_dim, n, iters)
                total += len(g) * (q_cost + 2 * ns_cost(self.kv_dim, n, iters))
            else:
                total += len(g) * ns_cost(m, n, iters)
        for (m, n, role), g in self.groups_3d.items():
            tot_e = sum(p.shape[0] for p in g)
            total += tot_e * ns_cost(m, n, self.expert_ns_iters)
        return total

    def total_flops(self, steps: int) -> int:
        return self.muon_flops_per_step() * steps

    def state_dict(self) -> dict:
        out = dict(
            kind="muon",
            adam=self.adam.state_dict(),
            muon_bufs=[b.detach().cpu() for b in self.buffers],
            row_v=[b.detach().cpu() for b in self.row_v],
            muon_bufs_3d=[b.detach().cpu() for b in self.buffers_3d],
            row_v_3d=[b.detach().cpu() for b in self.row_v_3d],
        )
        if self.use_ademamix:
            out["adema_m1"] = [[t.detach().cpu() for t in g] for g in self._adema_m1]
            out["adema_m2"] = [[t.detach().cpu() for t in g] for g in self._adema_m2]
            out["adema_v"] = [[t.detach().cpu() for t in g] for g in self._adema_v]
        if self.sparse_adam is not None:
            out["sparse_adam"] = self.sparse_adam.state_dict()
        return out

    def load_state_dict(self, state: dict, device: str | torch.device | None = None) -> None:
        self.adam.load_state_dict(state["adam"])
        if self.sparse_adam is not None and state.get("sparse_adam"):
            self.sparse_adam.load_state_dict(state["sparse_adam"])
        if self.use_ademamix and state.get("adema_m1"):
            for dst_l, src_l in zip(self._adema_m1, state["adema_m1"], strict=True):
                for d_t, s_t in zip(dst_l, src_l, strict=True):
                    d_t.copy_(s_t.to(d_t.device if device is None else device))
            for dst_l, src_l in zip(self._adema_m2, state["adema_m2"], strict=True):
                for d_t, s_t in zip(dst_l, src_l, strict=True):
                    d_t.copy_(s_t.to(d_t.device if device is None else device))
            for dst_l, src_l in zip(self._adema_v, state["adema_v"], strict=True):
                for d_t, s_t in zip(dst_l, src_l, strict=True):
                    d_t.copy_(s_t.to(d_t.device if device is None else device))
        for dst_b, src_b in zip(self.buffers, state["muon_bufs"], strict=True):
            dst_b.copy_(src_b.to(dst_b.device if device is None else device))
        if self.row_v and state.get("row_v"):
            for dst_b, src_b in zip(self.row_v, state["row_v"], strict=True):
                dst_b.copy_(src_b.to(dst_b.device if device is None else device))
        if self.buffers_3d and state.get("muon_bufs_3d"):
            for dst_b, src_b in zip(self.buffers_3d, state["muon_bufs_3d"], strict=True):
                dst_b.copy_(src_b.to(dst_b.device if device is None else device))
        if self.row_v_3d and state.get("row_v_3d"):
            for dst_b, src_b in zip(self.row_v_3d, state["row_v_3d"], strict=True):
                dst_b.copy_(src_b.to(dst_b.device if device is None else device))

    def _ortho(self, mat: torch.Tensor, refine: bool = False, iters: int | None = None) -> torch.Tensor:
        n_it = self.ns_iters if iters is None else iters
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        if self.polar_express:
            x = x * 0.99
            for k_it in range(n_it):
                a_c, b_c, c_c = POLAR_EXPRESS_COEFFS[min(k_it, len(POLAR_EXPRESS_COEFFS) - 1)]
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        else:
            for k_it in range(n_it):
                if refine and k_it == n_it - 1:
                    a_c, b_c, c_c = 1.875, -1.25, 0.375  # Exact fixed-point polish (PR #67)
                else:
                    a_c, b_c, c_c = 3.4445, -4.775, 2.0315
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def lr_scale(self, i: int, steps: int) -> float:
        u = i / max(1, steps - 1)
        warm = min((i + 1) / max(1, self.warmup), 1.0)
        start_d = 1.0 - self.decay_frac
        if u <= start_d:
            return warm
        prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, self.decay_frac)))
        if self.decay_shape == "sqrt":
            dec = self.floor + (1.0 - self.floor) * (1.0 - math.sqrt(prog))
        elif self.decay_shape == "cosine":
            dec = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = self.floor + (1.0 - self.floor) * (1.0 - prog)
        return min(warm, dec)

    @torch.no_grad()
    def _step_ademamix(self, i: int, steps: int, scale: float) -> None:
        t_step = i + 1
        warm_steps = max(1, int(self.ademamix_warmup_frac * steps))
        r = min(1.0, t_step / warm_steps)
        alpha_t = r * self.ademamix_alpha
        b1, b2 = self.beta1, self.beta2
        if r >= 1.0:
            b3_t = self.ademamix_beta3
        elif r <= 0.0:
            b3_t = b1
        else:
            lb1 = math.log(b1)
            lb3 = math.log(self.ademamix_beta3)
            b3_t = math.exp((lb1 * lb3) / ((1.0 - r) * lb3 + r * lb1))
        bc1 = 1.0 - (b1 ** t_step)
        bc2 = 1.0 - (b2 ** t_step)
        inv_bc1 = 1.0 / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for gi, grp in enumerate(self.adam.param_groups):
            lr = grp["peak"] * scale
            grp["lr"] = lr
            wd = grp["weight_decay"]
            ps_act, gs_act, m1_act, m2_act, v_act = [], [], [], [], []
            for p, m1, m2, v in zip(grp["params"], self._adema_m1[gi], self._adema_m2[gi], self._adema_v[gi]):
                if p.grad is None:
                    continue
                ps_act.append(p)
                gs_act.append(p.grad.float())
                m1_act.append(m1)
                m2_act.append(m2)
                v_act.append(v)
            if not ps_act:
                continue
            torch._foreach_mul_(m1_act, b1)
            torch._foreach_add_(m1_act, gs_act, alpha=1.0 - b1)
            torch._foreach_mul_(m2_act, b3_t)
            torch._foreach_add_(m2_act, gs_act, alpha=1.0 - b3_t)
            torch._foreach_mul_(v_act, b2)
            torch._foreach_addcmul_(v_act, gs_act, gs_act, value=1.0 - b2)
            if wd > 0.0:
                torch._foreach_mul_(ps_act, 1.0 - lr * wd)
            num = torch._foreach_add(torch._foreach_mul(m1_act, inv_bc1), m2_act, alpha=alpha_t)
            denom = torch._foreach_add(torch._foreach_mul(torch._foreach_sqrt(v_act), inv_sqrt_bc2), self.eps)
            upd = torch._foreach_div(num, denom)
            for p, u in zip(ps_act, upd):
                p.add_(u.to(p.dtype), alpha=-lr)

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = self.lr_scale(i, steps)
        if self.use_ademamix:
            self._step_ademamix(i, steps, scale)
            if self.sparse_adam is not None:
                for group in self.sparse_adam.param_groups:
                    group["lr"] = group["peak"] * scale
                self.sparse_adam.step()
        else:
            for group in self.adam.param_groups:
                group["lr"] = group["peak"] * scale
            self.adam.step()

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_muon * scale
        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers, self.groups.items(), strict=True)):
            grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
            is_exp = role in ("exp_up", "exp_down")
            active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None
            if self.normuon_v4:
                # Adaptive cosine-opposition momentum (PR #67): reduce beta when grad opposes history
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
                mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
                new_buf = buf.lerp(grad, 1.0 - mom)
                if active is not None:
                    buf.copy_(torch.where(active, new_buf, buf))
                else:
                    buf.copy_(new_buf)
                upd_in = grad.lerp(buf, mom)
            else:
                new_buf = buf.lerp(grad, 1.0 - beta)
                if active is not None:
                    buf.copy_(torch.where(active, new_buf, buf))
                else:
                    buf.copy_(new_buf)
                upd_in = grad.lerp(buf, beta)

            iters_g = self.expert_ns_iters if is_exp else self.ns_iters
            if self.normuon_v4 and role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                # Split Q (2 head groups), K, V separately (PR #67, supports decoupled Q/KV!)
                q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
                if self.q_dim % 2 == 0:
                    q1, q2 = q_g.chunk(2, dim=-2)
                    q_o = torch.cat((self._ortho(q1, refine=True, iters=iters_g), self._ortho(q2, refine=True, iters=iters_g)), dim=-2)
                else:
                    q_o = self._ortho(q_g, refine=True, iters=iters_g)
                k_o = self._ortho(k_g, refine=True, iters=iters_g)
                v_o = self._ortho(v_g, refine=True, iters=iters_g)
                update = torch.cat((q_o, k_o, v_o), dim=-2)
            else:
                update = self._ortho(upd_in, refine=self.normuon_v4, iters=iters_g)

            step_scale = lr * max(1.0, math.sqrt(m / n))
            if self.normuon_v4:
                # Inverse power second-moment scaling (v^-p, p=0.25 V4 or p=0.125 V5 soft), col-wise on up/exp_up & row-wise elsewhere + 2% trust cap
                rv = self.row_v[gi]
                if role in ("up", "exp_up"):
                    stat = grad.square().mean(dim=-2, keepdim=True)
                    floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
                else:
                    stat = grad.square().mean(dim=-1, keepdim=True)
                    floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
                new_rv = rv.lerp(stat, 0.05)
                if active is not None:
                    rv.copy_(torch.where(active, new_rv, rv))
                else:
                    rv.copy_(new_rv)
                target = update.norm(dim=(-2, -1), keepdim=True)
                if step_scale > 0.0:
                    w_norm = torch.stack([p.detach() for p in ps]).norm(dim=(-2, -1), keepdim=True)
                    limit = w_norm * (0.02 / step_scale)
                    target = torch.where(limit > 0, target.minimum(limit), target)
                denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
                update = update / denom
                update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
            elif self.normuon:
                rv = self.row_v[gi]
                row_sq = update.square().mean(dim=-1, keepdim=True)
                new_rv = rv.lerp(row_sq, 0.05)
                if active is not None:
                    rv.copy_(torch.where(active, new_rv, rv))
                else:
                    rv.copy_(new_rv)
                denom = rv.sqrt().clamp_min(1e-6)
                raw_norm = update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
                update = update / denom
                update = update * (raw_norm / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7))

            if active is not None:
                update = torch.where(active, update, torch.zeros_like(update))

            if self.cautious_wd and self.wd_muon > 0.0:
                u_list = update.unbind()
                w_stack = torch.stack([p.detach() for p in ps])
                wd_mask = (update * w_stack) > 0
                if active is not None:
                    wd_mask = wd_mask & active
                wd_delta = (w_stack * wd_mask.to(w_stack.dtype)).unbind()
                torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                torch._foreach_add_(ps, u_list, alpha=-step_scale)
            else:
                if self.wd_muon > 0.0:
                    if active is not None:
                        w_stack = torch.stack([p.detach() for p in ps])
                        wd_delta = (w_stack * active.to(w_stack.dtype)).unbind()
                        torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                    else:
                        torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)

        # Batched 3D ExpertPoolV3 MoRE updates (NS-3 across all pools x experts in 1 batched bmm!)
        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers_3d, self.groups_3d.items(), strict=True)):
            sizes = [p.shape[0] for p in ps]
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            active = grad.ne(0).any(dim=(-2, -1), keepdim=True)
            if self.normuon_v4:
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
                mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
                buf.copy_(torch.where(active, buf.lerp(grad, 1.0 - mom), buf))
                upd_in = grad.lerp(buf, mom)
            else:
                buf.copy_(torch.where(active, buf.lerp(grad, 1.0 - beta), buf))
                upd_in = grad.lerp(buf, beta)
            update = self._ortho(upd_in, refine=self.normuon_v4, iters=self.expert_ns_iters)
            step_scale = lr * max(1.0, math.sqrt(m / n))
            w_cat = torch.cat([p.detach() for p in ps], dim=0)
            if self.normuon_v4:
                rv = self.row_v_3d[gi]
                if role == "exp_up":
                    stat = grad.square().mean(dim=-2, keepdim=True)
                    floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
                else:
                    stat = grad.square().mean(dim=-1, keepdim=True)
                    floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
                rv.copy_(torch.where(active, rv.lerp(stat, 0.05), rv))
                target = update.norm(dim=(-2, -1), keepdim=True)
                if step_scale > 0.0:
                    w_norm = w_cat.norm(dim=(-2, -1), keepdim=True)
                    limit = w_norm * (0.02 / step_scale)
                    target = torch.where(limit > 0, target.minimum(limit), target)
                denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
                update = update / denom
                update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
            update = torch.where(active, update, torch.zeros_like(update))
            if self.cautious_wd and self.wd_muon > 0.0:
                wd_mask = ((update * w_cat) > 0) & active
                for p, u_sl, m_sl in zip(ps, update.split(sizes, dim=0), wd_mask.split(sizes, dim=0)):
                    p.add_(p * m_sl.to(p.dtype), alpha=-self.wd_muon * lr)
                    p.add_(u_sl.to(p.dtype), alpha=-step_scale)
            else:
                for p, u_sl, a_sl in zip(ps, update.split(sizes, dim=0), active.split(sizes, dim=0)):
                    if self.wd_muon > 0.0:
                        p.add_(p * a_sl.to(p.dtype), alpha=-self.wd_muon * lr)
                    p.add_(u_sl.to(p.dtype), alpha=-step_scale)
        return lr


class FrontierSoapOptim:
    """Batched 3D shape-grouped SOAP (Vyas et al., ICLR 2025, arXiv:2409.11321) + decoupled AdamW.

    Adapted for Frontier GQA + MoE architectures (inspired by @maurovidal23 PR #83/#85):
    - Exact GQA QKV slicing: Q (d, d), K (kv_dim, d), V (kv_dim, d) grouped into 3D batches.
    - Two-Sided SOAP when both dims <= max_precond_dim (attn, read, MoE experts); One-Sided on wide FFN.
    - Subspace-iteration QR eigenbasis refresh every `precondition_frequency` steps.
    - Supports 1-sqrt / cosine / linear WSD schedule, Cautious WD, and zero-grad freeze masking for unrouted MoE experts.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_soap: float = 0.0025,
        lr_tokens: float = 0.007,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0014,
        lr_scalar: float = 0.008,
        wd_soap: float = 0.05,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.0,
        wd_head: float = 0.1,
        betas: tuple[float, float] | None = None,
        shampoo_beta: float | None = None,
        eps: float = 1e-8,
        precondition_frequency: int = 25,
        max_precond_dim: int = 1024,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 60,
        decay_frac: float = 0.25,
        decay_shape: str = "sqrt",
        floor: float = 0.03,
        expert_opt: str = "soap",  # "soap" or "adamw"
        cautious_wd: bool = True,
    ):
        self.batch = batch
        self.lr_soap = lr_soap
        self.wd_soap = wd_soap
        b2_default = round(0.95 ** (batch / 128.0), 6)
        self.betas = betas if betas is not None else (0.95, b2_default)
        self.shampoo_beta = shampoo_beta if shampoo_beta is not None else b2_default
        self.eps = eps
        self.precondition_frequency = max(1, int(precondition_frequency))
        self.max_precond_dim = int(max_precond_dim)
        self.warmup = max(1, int(warmup))
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd
        self.use_ademamix = use_ademamix
        self.ademamix_alpha = float(ademamix_alpha)
        self.ademamix_beta3 = float(ademamix_beta3)
        self.ademamix_warmup_frac = float(ademamix_warmup_frac)
        self.beta1 = 0.9
        self.beta2 = beta2_base ** (batch / beta2_ref_batch)
        self.eps = 1e-8
        self.d_model = getattr(getattr(model, "config", None), "hidden_size", 640)
        self.kv_dim = getattr(getattr(model, "config", None), "num_kv_heads", 5) * getattr(getattr(model, "config", None), "head_dim", 64)

        # Group key: (m_eff, n_eff, is_exp) -> list[(param, row_start, row_end)]
        self.groups: dict[tuple[int, int, bool], list[tuple[torch.nn.Parameter, int, int]]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_expert_w = (".expand." in name or ".reduce." in name)
            is_small_2d = (
                p.ndim != 2
                or name.endswith(("router.weight", "gla_decay.weight"))
                or ".canon_" in name
                or ".mhc_" in name
                or min(p.shape) < 32
            )
            use_soap = (
                p.ndim == 2
                and not is_small_2d
                and (name.startswith("layers.") or name == "read.weight")
                and (expert_opt != "adamw" or not is_expert_w)
            )
            if use_soap:
                if name.endswith("qkv.weight") and p.shape[0] == self.d_model + 2 * self.kv_dim:
                    d, kv = self.d_model, self.kv_dim
                    self.groups.setdefault((d, p.shape[1], False), []).append((p, 0, d))
                    self.groups.setdefault((kv, p.shape[1], False), []).append((p, d, d + kv))
                    self.groups.setdefault((kv, p.shape[1], False), []).append((p, d + kv, d + 2 * kv))
                else:
                    self.groups.setdefault((p.shape[0], p.shape[1], is_expert_w), []).append((p, 0, p.shape[0]))
            else:
                if (
                    p.ndim != 2
                    or ".canon_" in name
                    or ".mhc_" in name
                    or "spline_coeff" in name
                    or name in ("ptr_dist_bias", "ptr_lex_bias_h", "suf_v3_gate.weight", "rosa_gate.weight")
                ):
                    lr, wd = lr_scalar, 0.0
                elif name == "tokens.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif name in ("pairs.weight", "pairs_a.weight", "pairs_b.weight", "trigrams.weight", "fourgrams.weight") or name.startswith("lex_v3_embs."):
                    lr, wd = lr_pairs, wd_pairs
                elif is_expert_w:
                    lr, wd = lr_head * 2.0, 0.05
                else:
                    lr, wd = lr_head, wd_head
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2_adam = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in adam_buckets.items()],
            betas=(0.9, beta2_adam),
            fused=is_cuda,
        )
        self.step_count = 0
        self.states: dict[tuple[int, int, bool], dict] = {}

    def _init_group_state(self, key: tuple[int, int, bool], items: list) -> dict:
        m, n, is_exp = key
        cnt = len(items)
        device = items[0][0].device
        use_l = m <= self.max_precond_dim
        use_r = n <= self.max_precond_dim
        eye_l = torch.eye(m, device=device, dtype=torch.float32).unsqueeze(0).expand(cnt, m, m).clone() if use_l else None
        eye_r = torch.eye(n, device=device, dtype=torch.float32).unsqueeze(0).expand(cnt, n, n).clone() if use_r else None
        return {
            "use_l": use_l,
            "use_r": use_r,
            "is_exp": is_exp,
            "exp_avg": torch.zeros((cnt, m, n), device=device, dtype=torch.float32),
            "exp_avg_sq": torch.zeros((cnt, m, n), device=device, dtype=torch.float32),
            "L": torch.zeros((cnt, m, m), device=device, dtype=torch.float32) if use_l else None,
            "R": torch.zeros((cnt, n, n), device=device, dtype=torch.float32) if use_r else None,
            "Q_L": eye_l,
            "Q_R": eye_r,
            "active_steps": torch.zeros((cnt, 1, 1), device=device, dtype=torch.float32) if is_exp else None,
        }

    @staticmethod
    def _project(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        _, q = torch.linalg.eigh(sym)
        return q.flip(-1).contiguous()

    @staticmethod
    def _update_eigenbasis_qr(mat: torch.Tensor, q_prev: torch.Tensor, exp_avg_sq: torch.Tensor, dim_axis: int):
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        sq = sym @ q_prev
        rayleigh = (q_prev * sq).sum(dim=-2)
        order = torch.argsort(rayleigh, dim=-1, descending=True)

        idx_q = order.unsqueeze(-2).expand_as(sq)
        y = torch.gather(sq, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq_new = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq_new = torch.gather(exp_avg_sq, -1, idx_v)

        q_new, r = torch.linalg.qr(y)
        signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        q_new = q_new * signs.unsqueeze(-2)
        return q_new.contiguous(), exp_avg_sq_new.contiguous()

    def total_flops(self, steps: int) -> int:
        """Exact conservative SOAP FLOPs over `steps` steps (matches PR #85 accounting)."""
        n_qr = steps // self.precondition_frequency
        per_step = 0
        per_qr = 0
        init_eigh = 0
        for (m, n, _), items in self.groups.items():
            cnt = len(items)
            if m <= self.max_precond_dim:
                per_step += cnt * 8 * (m * m * n)
                per_qr += cnt * 6 * (m ** 3)
                init_eigh += cnt * 10 * (m ** 3)
            if n <= self.max_precond_dim:
                per_step += cnt * 8 * (m * n * n)
                per_qr += cnt * 6 * (n ** 3)
                init_eigh += cnt * 10 * (n ** 3)
        return per_step * steps + per_qr * n_qr + init_eigh

    def muon_flops_per_step(self) -> int:
        return self.total_flops(1)

    def lr_scale(self, i: int, steps: int) -> float:
        u = i / max(1, steps - 1)
        warm = min((i + 1) / max(1, self.warmup), 1.0)
        start_d = 1.0 - self.decay_frac
        if u <= start_d:
            return warm
        prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, self.decay_frac)))
        if self.decay_shape == "sqrt":
            dec = self.floor + (1.0 - self.floor) * (1.0 - math.sqrt(prog))
        elif self.decay_shape == "cosine":
            dec = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = self.floor + (1.0 - self.floor) * (1.0 - prog)
        return min(warm, dec)

    def state_dict(self) -> dict:
        ser_states = {}
        for k, st in self.states.items():
            ser_states[k] = {
                sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in st.items()
            }
        return dict(
            kind="soap",
            adam=self.adam.state_dict(),
            step_count=self.step_count,
            states=ser_states,
        )

    def load_state_dict(self, state: dict, device: str | torch.device | None = None) -> None:
        self.adam.load_state_dict(state["adam"])
        self.step_count = int(state["step_count"])
        self.states = {}
        for key, saved_st in state["states"].items():
            dev = self.groups[key][0][0].device if device is None else device
            self.states[key] = {
                sk: (sv.to(dev) if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in saved_st.items()
            }

    @torch.no_grad()
    def _step_ademamix(self, i: int, steps: int, scale: float) -> None:
        t_step = i + 1
        warm_steps = max(1, int(self.ademamix_warmup_frac * steps))
        r = min(1.0, t_step / warm_steps)
        alpha_t = r * self.ademamix_alpha
        b1, b2 = self.beta1, self.beta2
        if r >= 1.0:
            b3_t = self.ademamix_beta3
        elif r <= 0.0:
            b3_t = b1
        else:
            lb1 = math.log(b1)
            lb3 = math.log(self.ademamix_beta3)
            b3_t = math.exp((lb1 * lb3) / ((1.0 - r) * lb3 + r * lb1))
        bc1 = 1.0 - (b1 ** t_step)
        bc2 = 1.0 - (b2 ** t_step)
        inv_bc1 = 1.0 / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for gi, grp in enumerate(self.adam.param_groups):
            lr = grp["peak"] * scale
            grp["lr"] = lr
            wd = grp["weight_decay"]
            ps_act, gs_act, m1_act, m2_act, v_act = [], [], [], [], []
            for p, m1, m2, v in zip(grp["params"], self._adema_m1[gi], self._adema_m2[gi], self._adema_v[gi]):
                if p.grad is None:
                    continue
                ps_act.append(p)
                gs_act.append(p.grad.float())
                m1_act.append(m1)
                m2_act.append(m2)
                v_act.append(v)
            if not ps_act:
                continue
            torch._foreach_mul_(m1_act, b1)
            torch._foreach_add_(m1_act, gs_act, alpha=1.0 - b1)
            torch._foreach_mul_(m2_act, b3_t)
            torch._foreach_add_(m2_act, gs_act, alpha=1.0 - b3_t)
            torch._foreach_mul_(v_act, b2)
            torch._foreach_addcmul_(v_act, gs_act, gs_act, value=1.0 - b2)
            if wd > 0.0:
                torch._foreach_mul_(ps_act, 1.0 - lr * wd)
            num = torch._foreach_add(torch._foreach_mul(m1_act, inv_bc1), m2_act, alpha=alpha_t)
            denom = torch._foreach_add(torch._foreach_mul(torch._foreach_sqrt(v_act), inv_sqrt_bc2), self.eps)
            upd = torch._foreach_div(num, denom)
            for p, u in zip(ps_act, upd):
                p.add_(u.to(p.dtype), alpha=-lr)

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = self.lr_scale(i, steps)
        if self.use_ademamix:
            self._step_ademamix(i, steps, scale)
            if getattr(self, "sparse_adam", None) is not None:
                for group in self.sparse_adam.param_groups:
                    group["lr"] = group["peak"] * scale
                self.sparse_adam.step()
        else:
            for group in self.adam.param_groups:
                group["lr"] = group["peak"] * scale
            self.adam.step()

        lr = self.lr_soap * scale
        b1, b2 = self.betas
        self.step_count += 1
        step_t = self.step_count
        b_sh_scalar = min(self.shampoo_beta, 1.0 - 1.0 / step_t)
        bc1_scalar = 1.0 - b1 ** step_t
        bc2_scalar = 1.0 - b2 ** step_t
        do_qr = step_t > 1 and (step_t % self.precondition_frequency == 0)

        for key, items in self.groups.items():
            m, n, is_exp = key
            st = self.states.get(key)
            if st is None:
                st = self._init_group_state(key, items)
                self.states[key] = st

            g_list = [
                torch.zeros((m, n), device=p.device, dtype=torch.float32) if p.grad is None else p.grad[r0:r1].float()
                for p, r0, r1 in items
            ]
            g_3d = torch.stack(g_list, dim=0)

            if is_exp:
                active = g_3d.ne(0).any(dim=(-2, -1), keepdim=True)
                st["active_steps"].add_(active.float())
                t_eff = st["active_steps"].clamp_min(1.0)
                b_sh_eff = torch.clamp(1.0 - 1.0 / t_eff, max=self.shampoo_beta)
                bc1 = 1.0 - (b1 ** t_eff)
                bc2 = 1.0 - (b2 ** t_eff)
            else:
                active = None
                b_sh_eff = b_sh_scalar
                bc1 = bc1_scalar
                bc2 = bc2_scalar

            if st["use_l"]:
                gg_l = g_3d @ g_3d.mT
                if active is not None:
                    new_l = st["L"].lerp(gg_l, 1.0 - b_sh_eff)
                    st["L"].copy_(torch.where(active, new_l, st["L"]))
                else:
                    st["L"].lerp_(gg_l, 1.0 - b_sh_eff)
            if st["use_r"]:
                gg_r = g_3d.mT @ g_3d
                if active is not None:
                    new_r = st["R"].lerp(gg_r, 1.0 - b_sh_eff)
                    st["R"].copy_(torch.where(active, new_r, st["R"]))
                else:
                    st["R"].lerp_(gg_r, 1.0 - b_sh_eff)

            if step_t == 1:
                if st["use_l"]:
                    q_init = self._init_eigenbasis(st["L"])
                    st["Q_L"] = torch.where(active, q_init, st["Q_L"]) if active is not None else q_init
                if st["use_r"]:
                    q_init = self._init_eigenbasis(st["R"])
                    st["Q_R"] = torch.where(active, q_init, st["Q_R"]) if active is not None else q_init
            elif do_qr:
                has_data = (st["active_steps"] > 0) if active is not None else None
                if st["use_l"]:
                    q_new, v_new = self._update_eigenbasis_qr(st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2)
                    if has_data is not None:
                        st["Q_L"] = torch.where(has_data, q_new, st["Q_L"])
                        st["exp_avg_sq"] = torch.where(has_data, v_new, st["exp_avg_sq"])
                    else:
                        st["Q_L"], st["exp_avg_sq"] = q_new, v_new
                if st["use_r"]:
                    q_new, v_new = self._update_eigenbasis_qr(st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1)
                    if has_data is not None:
                        st["Q_R"] = torch.where(has_data, q_new, st["Q_R"])
                        st["exp_avg_sq"] = torch.where(has_data, v_new, st["exp_avg_sq"])
                    else:
                        st["Q_R"], st["exp_avg_sq"] = q_new, v_new

            q_l, q_r = st["Q_L"], st["Q_R"]
            g_rot = self._project(g_3d, q_l, q_r)
            if active is not None:
                st["exp_avg"].copy_(torch.where(active, st["exp_avg"].lerp(g_3d, 1.0 - b1), st["exp_avg"]))
                st["exp_avg_sq"].copy_(torch.where(active, st["exp_avg_sq"].lerp(g_rot.square(), 1.0 - b2), st["exp_avg_sq"]))
            else:
                st["exp_avg"].lerp_(g_3d, 1.0 - b1)
                st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

            m_rot = self._project(st["exp_avg"], q_l, q_r)
            u_rot = (m_rot / bc1) / ((st["exp_avg_sq"] / bc2).sqrt() + self.eps)
            upd = self._project_back(u_rot, q_l, q_r)
            if active is not None:
                upd = torch.where(active, upd, torch.zeros_like(upd))

            views = [p[r0:r1] for p, r0, r1 in items]
            upds = [u.to(dtype=v.dtype) for v, u in zip(views, upd.unbind(0), strict=True)]
            if self.wd_soap > 0.0:
                if self.cautious_wd:
                    w_stack = torch.stack([v.detach() for v in views], dim=0)
                    wd_mask = (upd * w_stack) > 0
                    if active is not None:
                        wd_mask = wd_mask & active
                    wd_delta = [(w_i * m_i.to(v_i.dtype)) for v_i, w_i, m_i in zip(views, w_stack.unbind(0), wd_mask.unbind(0), strict=True)]
                    torch._foreach_add_(views, wd_delta, alpha=-lr * self.wd_soap)
                elif active is not None:
                    w_stack = torch.stack([v.detach() for v in views], dim=0)
                    wd_delta = [(w_i * a_i.to(v_i.dtype)) for v_i, w_i, a_i in zip(views, w_stack.unbind(0), active.unbind(0), strict=True)]
                    torch._foreach_add_(views, wd_delta, alpha=-lr * self.wd_soap)
                else:
                    torch._foreach_mul_(views, 1.0 - lr * self.wd_soap)
            torch._foreach_add_(views, upds, alpha=-lr)
        return lr
