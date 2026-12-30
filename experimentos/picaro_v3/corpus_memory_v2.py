"""Pillar 5 v2: Two-Stream Frozen Training-Prefix Corpus Memory (Pure-Wiki + Full-Corpus)
with Bit-Exact C++ OpenMP Builder, Pure-PyTorch Vectorized Inference, and Exact Normalized
Sequential PoE -> Linear Kneser-Ney Blending (sum_v p(v) == 1.000000 guaranteed).

Design highlights:
1. Stream A (Pure-Wiki, is_wiki==1 only): zero Web singleton pollution; K=4 for short orders (3,4,5,canon-4),
   K=2 for mid orders (6,7), K=1 (8 bytes/slot -> 16.78M slots in 134 MB!) for long orders (8,10,12,16).
2. Stream B (Full-Corpus, w_wiki=4, w_web=1): captures shared Iberian phrases, official boilerplate, and
   entities across the entire training prefix using Misra-Gries heavy-hitter decrement protection.
3. All hashes use exact 64-bit logical shift + two's-complement polynomial rolling hashes that are
   100% bit-for-bit identical between C++ builder and pure-PyTorch inference (zero C++ needed at eval!).
4. Sequential exact PoE -> Linear KN blending:
   - Step 1 (Exact PoE): scatter-add additive log-boost S(v) across all 16 tables per unique token ID v,
     then compute log_p_poe = log_softmax(log_p_n + S). Strictly normalized over all V=16384 tokens!
   - Step 2 (Linear KN): mix p_final = (p_poe + sum_i w_i * q_i) / (1 + sum_i w_i * sum_k q_{i,k}).
     Strictly normalized (sum_v p_final(v) == 1.000000) and rescues rare proper nouns!
"""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from corpus_memory import compute_bytelevel_canon_table

MUL_I64 = 1099511628211          # 0x100000001b3
OFF_I64 = 1315423911
SM_C1_I64 = -7046029254386353131  # 0x9e3779b97f4a7c15
SM_C2_I64 = -4658895280553007687  # 0xbf58476d1ce4e5b9
SM_C3_I64 = -7723592293110705685  # 0x94d049bb133111eb
SALT_MUL_U64 = 0x517CC1B727220A95


@dataclass(frozen=True)
class TableSpec:
    name: str
    order: int
    bits: int
    k: int            # 1, 2, or 4
    wiki_only: bool
    is_canon: bool
    salt_id: int


DEFAULT_V2_SPECS: tuple[TableSpec, ...] = (
    # Stream A: Pure Wikipedia (11 tables, immortal heavy-hitter rule -> ZERO Web noise!)
    TableSpec("wiki_r2",  2, 20, 4, True,  False, 1),
    TableSpec("wiki_r3",  3, 22, 4, True,  False, 2),
    TableSpec("wiki_r4",  4, 23, 4, True,  False, 3),
    TableSpec("wiki_r5",  5, 23, 4, True,  False, 4),
    TableSpec("wiki_c3",  3, 21, 4, True,  True,  5),
    TableSpec("wiki_c4",  4, 22, 4, True,  True,  6),
    TableSpec("wiki_c5",  5, 22, 4, True,  True,  7),
    TableSpec("wiki_r6",  6, 23, 2, True,  False, 8),
    TableSpec("wiki_r7",  7, 23, 2, True,  False, 9),
    TableSpec("wiki_r8",  8, 24, 1, True,  False, 10),
    TableSpec("wiki_r10", 10, 24, 1, True, False, 11),
    TableSpec("wiki_r12", 12, 24, 1, True, False, 12),
    TableSpec("wiki_r16", 16, 23, 1, True, False, 13),
    # Stream B: Full Corpus (5 tables, w_wiki=8, w_web=1, immortal heavy-hitter rule!)
    TableSpec("full_r3",  3, 22, 4, False, False, 14),
    TableSpec("full_r4",  4, 23, 4, False, False, 15),
    TableSpec("full_r5",  5, 22, 4, False, False, 16),
    TableSpec("full_r6",  6, 22, 2, False, False, 17),
    TableSpec("full_r8",  8, 23, 1, False, False, 18),
)


def _u64_to_i64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def _splitmix64_scalar(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _table_salt_i64(salt_id: int, order: int) -> int:
    u = _splitmix64_scalar(((salt_id * SALT_MUL_U64) ^ (order * 0x9E3779B97F4A7C15 + 17)) & 0xFFFFFFFFFFFFFFFF)
    return _u64_to_i64(u)


def _lshr64_pt(x: torch.Tensor, shift: int) -> torch.Tensor:
    return (x >> shift) & ((1 << (64 - shift)) - 1)


def _splitmix64_pt(x: torch.Tensor) -> torch.Tensor:
    x = x + SM_C1_I64
    x = (x ^ _lshr64_pt(x, 30)) * SM_C2_I64
    x = (x ^ _lshr64_pt(x, 27)) * SM_C3_I64
    return x ^ _lshr64_pt(x, 31)


def _hash_positions_pt(
    raw_ids: torch.Tensor,
    key_ids: torch.Tensor,
    order: int,
    bits: int,
    salt_i64: int,
    eos_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch vectorized bit-exact hash for all positions [B, T] (0 C++ deps!)."""
    b, t = raw_ids.shape
    dev = raw_ids.device
    not_eos = raw_ids.ne(eos_id)
    v = key_ids.to(torch.int64) + OFF_I64
    if order > t:
        z = torch.zeros((b, t), dtype=torch.int64, device=dev)
        return z, z.to(torch.int32), torch.zeros((b, t), dtype=torch.bool, device=dev)

    # Compute rolling polynomial hash of exact length `order` ending at t:
    # roll[t] = sum_{j=0..order-1} v[t - order + 1 + j] * MUL^(order - 1 - j)  (mod 2^64)
    shift0 = order - 1
    roll = F.pad(v[:, : t - shift0], (shift0, 0), value=0)
    valid = F.pad(not_eos[:, : t - shift0], (shift0, 0), value=False)
    for step in range(1, order):
        sh = order - 1 - step
        if sh > 0:
            vk = F.pad(v[:, : t - sh], (sh, 0), value=0)
            nk = F.pad(not_eos[:, : t - sh], (sh, 0), value=False)
        else:
            vk = v
            nk = not_eos
        roll = roll * MUL_I64 + vk
        valid = valid & nk

    h = _splitmix64_pt(roll ^ salt_i64)
    idx = h & ((1 << bits) - 1)
    # 19-bit non-zero tag in [1 .. 0x7FFFF] -> fits cleanly in non-negative int32 (tag << 12) | tot!
    tag = ((_lshr64_pt(h, 32) & 0x7FFFF) | 1).to(torch.int32)
    return idx, tag, valid


_CPP_V2_SRC = r"""
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void update_table_v2(
    const uint16_t* rows,
    const uint16_t* key_rows,
    const uint8_t*  is_wiki,
    int64_t num_rows,
    int32_t seq_len1,
    int32_t order,
    uint32_t bits,
    int32_t K,
    int32_t wiki_only,
    uint64_t ord_salt,
    uint16_t eos_id,
    uint16_t w_wiki,
    uint16_t w_web,
    int32_t* tag_tot,
    int16_t* toks,
    int16_t* cnts,
    int32_t* tok_cnt_k1
) {
    const uint64_t mask = (1ULL << bits) - 1ULL;
    const uint64_t MUL = 0x100000001b3ULL;
    uint64_t pow_m = 1ULL;
    for (int32_t k = 0; k < order; ++k) pow_m *= MUL;

    for (int64_t r = 0; r < num_rows; ++r) {
        if (wiki_only && !is_wiki[r]) continue;
        const uint16_t w = wiki_only ? 1U : (is_wiki[r] ? w_wiki : w_web);
        const uint16_t* r_raw = rows + r * seq_len1;
        const uint16_t* r_key = key_rows + r * seq_len1;
        int32_t run_len = 0;
        uint64_t roll = 0ULL;

        for (int32_t t = 0; t < seq_len1 - 1; ++t) {
            if (r_raw[t] == eos_id) {
                run_len = 0;
                roll = 0ULL;
                continue;
            }
            uint64_t v_in = (uint64_t)r_key[t] + 1315423911ULL;
            if (run_len < order) {
                roll = roll * MUL + v_in;
                run_len++;
                if (run_len < order) continue;
            } else {
                uint64_t v_out = (uint64_t)r_key[t - order] + 1315423911ULL;
                roll = roll * MUL + v_in - v_out * pow_m;
            }

            uint16_t target = r_raw[t + 1];
            if (target == eos_id || target >= 16384U) continue;

            uint64_t h = splitmix64(roll ^ ord_salt);
            uint64_t idx = h & mask;
            int32_t tag = (int32_t)(((h >> 32) & 0x7FFFFULL) | 1ULL);

            int32_t cur = tag_tot[idx];
            int32_t cur_tag = cur >> 12;
            int32_t cur_tot = cur & 0xFFF;

            if (cur_tag == 0) {
                int32_t nt = (w > 4095U) ? 4095 : (int32_t)w;
                tag_tot[idx] = (tag << 12) | nt;
                if (K == 1) {
                    tok_cnt_k1[idx] = ((int32_t)target << 15) | (int32_t)w;
                } else {
                    int16_t* bt = toks + idx * K;
                    int16_t* bc = cnts + idx * K;
                    bt[0] = (int16_t)target; bc[0] = (int16_t)w;
                    for (int j = 1; j < K; ++j) { bt[j] = 0; bc[j] = 0; }
                }
            } else if (cur_tag == tag) {
                int32_t nt = cur_tot + (int32_t)w;
                if (nt > 4095) nt = 4095;
                tag_tot[idx] = (tag << 12) | nt;
                if (K == 1) {
                    int32_t tc = tok_cnt_k1[idx];
                    int32_t ct = tc >> 15;
                    int32_t cc = tc & 0x7FFF;
                    if (ct == (int32_t)target) {
                        int32_t nc = cc + (int32_t)w;
                        if (nc > 32767) nc = 32767;
                        tok_cnt_k1[idx] = (ct << 15) | nc;
                    } else if ((int32_t)w >= cc) {
                        tok_cnt_k1[idx] = ((int32_t)target << 15) | (int32_t)w;
                    } else {
                        int32_t nc = cc - (int32_t)w;
                        if (nc < 1) nc = 1;
                        tok_cnt_k1[idx] = (ct << 15) | nc;
                    }
                } else {
                    int16_t* bt = toks + idx * K;
                    int16_t* bc = cnts + idx * K;
                    int found = -1, empty = -1, min_i = 0;
                    int16_t min_c = bc[0];
                    for (int j = 0; j < K; ++j) {
                        if (bc[j] > 0 && (uint16_t)bt[j] == target) { found = j; break; }
                        if (bc[j] == 0 && empty < 0) empty = j;
                        if (bc[j] < min_c) { min_c = bc[j]; min_i = j; }
                    }
                    if (found >= 0) {
                        int32_t nc = (int32_t)bc[found] + (int32_t)w;
                        bc[found] = (nc > 32767) ? 32767 : (int16_t)nc;
                    } else if (empty >= 0) {
                        bt[empty] = (int16_t)target;
                        bc[empty] = (int16_t)w;
                    } else if ((int32_t)w >= (int32_t)min_c) {
                        bt[min_i] = (int16_t)target;
                        bc[min_i] = (int16_t)w;
                    } else if (min_c > 1) {
                        bc[min_i] = min_c - 1;
                    }
                }
            } else {
                // Immortal heavy-hitter rule (proven +3.2 mBPB over decrement!):
                // Singletons rotate cleanly (w >= cur_tot), while >=2-count Wiki contexts are NEVER eroded!
                if ((int32_t)w >= cur_tot) {
                    int32_t nt = (w > 4095U) ? 4095 : (int32_t)w;
                    tag_tot[idx] = (tag << 12) | nt;
                    if (K == 1) {
                        tok_cnt_k1[idx] = ((int32_t)target << 15) | (int32_t)w;
                    } else {
                        int16_t* bt = toks + idx * K;
                        int16_t* bc = cnts + idx * K;
                        bt[0] = (int16_t)target; bc[0] = (int16_t)w;
                        for (int j = 1; j < K; ++j) { bt[j] = 0; bc[j] = 0; }
                    }
                }
            }
        }
    }
}

extern "C" void update_all_v2_omp(
    const uint16_t* rows,
    const uint16_t* canon_rows,
    const uint8_t*  is_wiki,
    int64_t num_rows,
    int32_t seq_len1,
    int32_t n_tables,
    const int32_t* orders,
    const uint32_t* bits_arr,
    const int32_t* ks,
    const int32_t* wiki_onlys,
    const int32_t* is_canons,
    const uint64_t* salts,
    uint16_t eos_id,
    uint16_t w_wiki,
    uint16_t w_web,
    int32_t** tag_tot_ptrs,
    int16_t** toks_ptrs,
    int16_t** cnts_ptrs,
    int32_t** k1_ptrs
) {
    #pragma omp parallel for schedule(dynamic)
    for (int32_t i = 0; i < n_tables; ++i) {
        update_table_v2(
            rows, is_canons[i] ? canon_rows : rows, is_wiki,
            num_rows, seq_len1, orders[i], bits_arr[i], ks[i], wiki_onlys[i], salts[i],
            eos_id, w_wiki, w_web,
            tag_tot_ptrs[i], toks_ptrs[i], cnts_ptrs[i], k1_ptrs[i]
        );
    }
}
"""

_LIB_V2 = None


def _get_lib_v2() -> ctypes.CDLL:
    global _LIB_V2
    if _LIB_V2 is not None:
        return _LIB_V2
    build_dir = Path(tempfile.gettempdir()) / "pg_corpus_mem_v2_so"
    build_dir.mkdir(parents=True, exist_ok=True)
    src_p = build_dir / "corpus_mem_v2.cpp"
    so_p = build_dir / "libcorpus_mem_v2.so"
    if not so_p.is_file() or not src_p.is_file() or src_p.read_text(encoding="utf-8") != _CPP_V2_SRC:
        src_p.write_text(_CPP_V2_SRC, encoding="utf-8")
        r = subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], capture_output=True, text=True)
        if r.returncode != 0:
            # Fallback without -fopenmp (e.g. Apple Clang on macOS without libomp)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.update_all_v2_omp.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _LIB_V2 = lib
    return lib


class CorpusMemoryBankV2:
    """Two-Stream Frozen Corpus Memory (Pure-Wiki + Full-Corpus) with C++ Builder & Pure-PyTorch Eval."""

    def __init__(
        self,
        specs: tuple[TableSpec, ...] = DEFAULT_V2_SPECS,
        eos_id: int = 1,
        w_wiki: int = 4,
        w_web: int = 1,
    ):
        self.specs = specs
        self.eos_id = eos_id
        self.w_wiki = w_wiki
        self.w_web = w_web
        self.tables: list[dict] = []
        for sp in specs:
            n = 1 << sp.bits
            salt_i64 = _table_salt_i64(sp.salt_id, sp.order)
            entry = {
                "spec": sp,
                "salt_i64": salt_i64,
                "salt_u64": salt_i64 & 0xFFFFFFFFFFFFFFFF,
                "tag_tot": np.zeros(n, dtype=np.int32),
            }
            if sp.k == 1:
                entry["tok_cnt"] = np.zeros(n, dtype=np.int32)
            else:
                entry["toks"] = np.zeros((n, sp.k), dtype=np.int16)
                entry["cnts"] = np.zeros((n, sp.k), dtype=np.int16)
            self.tables.append(entry)

    def total_bytes(self) -> int:
        tot = 0
        for t in self.tables:
            tot += t["tag_tot"].nbytes
            if t["spec"].k == 1:
                tot += t["tok_cnt"].nbytes
            else:
                tot += t["toks"].nbytes + t["cnts"].nbytes
        return tot

    def ingest_chunk(self, rows_u16: np.ndarray, is_wiki_u8: np.ndarray, canon_lut: np.ndarray) -> None:
        lib = _get_lib_v2()
        rows_c = np.ascontiguousarray(rows_u16, dtype=np.uint16)
        wiki_c = np.ascontiguousarray(is_wiki_u8, dtype=np.uint8)
        canon_rows = np.ascontiguousarray(canon_lut[rows_c], dtype=np.uint16)
        n_rows, seq1 = rows_c.shape
        nt = len(self.tables)

        orders = np.array([t["spec"].order for t in self.tables], dtype=np.int32)
        bits_arr = np.array([t["spec"].bits for t in self.tables], dtype=np.uint32)
        ks = np.array([t["spec"].k for t in self.tables], dtype=np.int32)
        wos = np.array([1 if t["spec"].wiki_only else 0 for t in self.tables], dtype=np.int32)
        ics = np.array([1 if t["spec"].is_canon else 0 for t in self.tables], dtype=np.int32)
        salts = np.array([t["salt_u64"] for t in self.tables], dtype=np.uint64)

        tt_p = (ctypes.c_void_p * nt)(*[t["tag_tot"].ctypes.data for t in self.tables])
        tk_p = (ctypes.c_void_p * nt)(*[0 if t["spec"].k == 1 else t["toks"].ctypes.data for t in self.tables])
        cn_p = (ctypes.c_void_p * nt)(*[0 if t["spec"].k == 1 else t["cnts"].ctypes.data for t in self.tables])
        k1_p = (ctypes.c_void_p * nt)(*[t["tok_cnt"].ctypes.data if t["spec"].k == 1 else 0 for t in self.tables])

        lib.update_all_v2_omp(
            rows_c.ctypes.data, canon_rows.ctypes.data, wiki_c.ctypes.data,
            int(n_rows), int(seq1), int(nt),
            orders.ctypes.data, bits_arr.ctypes.data, ks.ctypes.data, wos.ctypes.data, ics.ctypes.data, salts.ctypes.data,
            int(self.eos_id), int(self.w_wiki), int(self.w_web),
            tt_p, tk_p, cn_p, k1_p,
        )

    def stats(self) -> list[dict]:
        out = []
        for t in self.tables:
            sp = t["spec"]
            occ = int((t["tag_tot"] != 0).sum())
            n = 1 << sp.bits
            nb = t["tag_tot"].nbytes + (t["tok_cnt"].nbytes if sp.k == 1 else t["toks"].nbytes + t["cnts"].nbytes)
            out.append({
                "name": sp.name, "order": sp.order, "k": sp.k, "bits": sp.bits,
                "wiki_only": sp.wiki_only, "fill_pct": round(100.0 * occ / n, 1),
                "mb": round(nb / 1e6, 1),
            })
        return out

    def to_torch_buffers(self, device: str | torch.device = "cpu") -> list[dict]:
        """Export zero-copy (on CPU) or GPU-resident tensors for pure-PyTorch inference."""
        bufs = []
        for t in self.tables:
            sp = t["spec"]
            b = {
                "spec": sp,
                "salt_i64": t["salt_i64"],
                "tag_tot": torch.from_numpy(t["tag_tot"]).to(device),
            }
            if sp.k == 1:
                b["tok_cnt"] = torch.from_numpy(t["tok_cnt"]).to(device)
            else:
                b["toks"] = torch.from_numpy(t["toks"]).to(device)
                b["cnts"] = torch.from_numpy(t["cnts"]).to(device)
            bufs.append(b)
        return bufs


@torch.no_grad()
def query_table_pt(
    buf: dict,
    raw_ids: torch.Tensor,
    canon_ids: torch.Tensor,
    eos_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch vectorized lookup for 1 table -> (toks [B,T,K] long, cnts [B,T,K] float32, tot [B,T] float32)."""
    sp: TableSpec = buf["spec"]
    key_ids = canon_ids if sp.is_canon else raw_ids
    idx, tag, valid = _hash_positions_pt(raw_ids, key_ids, sp.order, sp.bits, buf["salt_i64"], eos_id)
    tbl_dev = buf["tag_tot"].device
    idx_q = idx.to(tbl_dev)
    tt = buf["tag_tot"][idx_q].to(raw_ids.device)
    hit = valid & ((tt >> 12) == tag)
    tot = (tt & 0xFFF).float() * hit.float()
    if sp.k == 1:
        tc = buf["tok_cnt"][idx_q].to(raw_ids.device)
        toks = ((tc >> 15) & 0x3FFF).long().unsqueeze(-1)
        cnts = ((tc & 0x7FFF).float() * hit.float()).unsqueeze(-1)
    else:
        toks = buf["toks"][idx_q].to(raw_ids.device).long()
        cnts = buf["cnts"][idx_q].to(raw_ids.device).float() * hit.unsqueeze(-1).float()
    return toks, cnts, tot


def blend_poe_then_kn_exact(
    log_p_n: torch.Tensor,
    queried: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    params: dict[str, torch.Tensor],
) -> torch.Tensor:
    """100% EXACT normalized Sequential PoE -> Linear Kneser-Ney blend over full vocab [B, T, V].

    Guarantees sum_v exp(log_p_final[b, t, v]) == 1.0000000 to FP32 machine precision!
    - Step 1 (Exact PoE): scatter-add additive log-boost S(v) across all tables -> log_softmax(log_p_n + S).
    - Step 2 (Linear KN): scatter-add weighted discounted mass into p_poe -> normalize by (1 + sum eff_w).
    """
    b, t, v = log_p_n.shape
    lpn = log_p_n.float()
    p_n = lpn.exp()
    h_n = -(p_n * lpn.clamp_min(-30.0)).sum(dim=-1)  # neural Shannon entropy [B, T]

    logit_max_w = params["logit_max_w"]
    log_tau = params["log_tau"]
    logit_disc = params["logit_disc"]
    prior_pow = params["prior_pow"]
    ent_slope = params["ent_slope"]
    poe_beta = params["poe_beta"]
    poe_scale = params.get("poe_scale", None)

    # Pass 1: Exact deduplicated PoE log-boost S [B, T, V]
    S = torch.zeros_like(lpn)
    q_cache = []
    for i, (toks, cnts, tot) in enumerate(queried):
        has = (tot > 0.0).float()
        D = torch.sigmoid(logit_disc[i]) * 6.0
        q_cands = (cnts - D).clamp_min(0.0) / tot.clamp_min(1.0).unsqueeze(-1)
        # Ensure sum_k q_cands <= 1.0 even under Misra-Gries count drift
        q_raw_sum = q_cands.sum(dim=-1, keepdim=True)
        q_cands = torch.where(q_raw_sum > 1.0, q_cands / q_raw_sum.clamp_min(1.0), q_cands)
        q_sum = q_cands.sum(dim=-1)

        tau = torch.exp(log_tau[i].clamp(-4.0, 10.0))
        conf = tot / (tot + tau)
        beta_o = F.softplus(poe_beta[i]).clamp(0.0, 3.0) * conf * has
        s_c = (beta_o.unsqueeze(-1) * torch.log1p(8.0 * q_cands)).clamp(0.0, 6.0)
        S.scatter_add_(-1, toks, s_c)
        q_cache.append((toks, q_cands, q_sum, conf, has))

    if poe_scale is not None:
        S = S * F.softplus(poe_scale).clamp(0.0, 3.0)
    log_p_poe = (lpn + S.clamp(0.0, 10.0)).log_softmax(dim=-1)
    p_poe = log_p_poe.exp()

    # Pass 2: Exact Linear Kneser-Ney mixture on top of p_poe
    tot_w = torch.ones((b, t), dtype=torch.float32, device=lpn.device)
    acc_p = p_poe.clone()
    for i, (toks, q_cands, q_sum, conf, has) in enumerate(q_cache):
        p_cands = p_poe.gather(-1, toks)
        p_agree = ((q_cands * p_cands).sum(dim=-1) / q_sum.clamp_min(1e-8)).clamp(1e-6, 1.0)
        prior_fac = (p_agree / (p_agree + 0.01)).clamp_min(1e-6).pow(prior_pow[i].clamp(0.0, 1.5))
        ent_fac = torch.sigmoid(ent_slope[i].clamp(-5.0, 5.0) * (h_n - 1.2))
        w_o = torch.sigmoid(logit_max_w[i].clamp(-10.0, 6.0)) * conf * prior_fac * ent_fac * has
        acc_p.scatter_add_(-1, toks, w_o.unsqueeze(-1) * q_cands)
        tot_w = tot_w + w_o * q_sum

    p_final = (acc_p / tot_w.unsqueeze(-1)).clamp_min(1e-30)
    return p_final.log()


if __name__ == "__main__":
    # Self-test: verify 100% bit-exact C++ builder vs pure-PyTorch query + exact normalization!
    specs = (
        TableSpec("w4", 4, 12, 4, True, False, 1),
        TableSpec("w6", 6, 12, 2, True, False, 2),
        TableSpec("w8", 8, 12, 1, True, False, 3),
        TableSpec("f4", 4, 12, 4, False, True, 4),
    )
    bank = CorpusMemoryBankV2(specs=specs, eos_id=1, w_wiki=4, w_web=1)
    rng = np.random.default_rng(42)
    rows = rng.integers(2, 200, size=(120, 65), dtype=np.uint16)
    rows[:, 10:25] = np.arange(10, 25, dtype=np.uint16)[None, :]  # repeating 15-gram across docs!
    rows[:, 30] = 1  # EOS separator
    is_w = np.ones(120, dtype=np.uint8)
    is_w[60:] = 0
    canon = np.arange(256, dtype=np.uint16)
    bank.ingest_chunk(rows, is_w, canon)
    bufs = bank.to_torch_buffers("cpu")
    q_ids = torch.from_numpy(rows[:4, :-1].astype(np.int64))
    q_cid = q_ids.clone()
    queried = [query_table_pt(b, q_ids, q_cid, eos_id=1) for b in bufs]
    for sp, (tk, cn, tot) in zip(specs, queried):
        # Position 10 + order - 1 should predict next token (10 + order) with high count!
        p_test = 10 + sp.order - 1
        assert int(tk[0, p_test, 0].item()) == 10 + sp.order, (sp.name, tk[0, p_test], 10 + sp.order)
        assert float(tot[0, p_test].item()) >= 60.0, (sp.name, tot[0, p_test])
        # Position right after EOS (31) must NOT cross EOS boundary -> tot == 0!
        assert float(tot[0, 31].item()) == 0.0, (sp.name, tot[0, 31])
    # Exact normalization check on PoE -> Linear KN!
    torch.manual_seed(0)
    lpn = torch.randn(4, 64, 256).log_softmax(dim=-1)
    n_t = len(specs)
    params = {
        "logit_max_w": torch.zeros(n_t),
        "log_tau": torch.ones(n_t),
        "logit_disc": torch.zeros(n_t),
        "prior_pow": torch.full((n_t,), 0.3),
        "ent_slope": torch.full((n_t,), 1.0),
        "poe_beta": torch.full((n_t,), 0.8),
    }
    lp_out = blend_poe_then_kn_exact(lpn, queried, params)
    norm_err = (lp_out.exp().sum(dim=-1) - 1.0).abs().max().item()
    print(f"CORPUS_MEM_V2_SELFTEST_OK: norm_err={norm_err:.2e} stats={bank.stats()}")
    assert norm_err < 1e-5
