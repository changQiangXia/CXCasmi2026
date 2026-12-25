#!/usr/bin/env python3
"""Complete Zero-Leakage 4-Gate (G1..G4) & 0.531-Embedded 5-Panel Evaluator for `S31-NativeSlateRerank-256`.

Evaluates a trained S31 checkpoint (default `experiments/s31_native/train_tierS_s42/best.pt`)
in STRICT FP32 deterministic mode (`torch.use_deterministic_algorithms(True, warn_only=False)`) across:
  - G3: Exact fp32 permutation equivariance (<1e-6, expect 0.000e+00), repeat (<1e-6),
        and 5-permutation full-dataset shuffled-spectrum null collapse on CV5.0 (<= -0.003).
  - G1 & G2: 5-fold Murcko-scaffold GroupKFold + 10,000-draw Murcko-clustered paired bootstrap
             (seed 20261206) on frozen triple-zero-leakage `CV5.0` (`n=1,097`) comparing:
               (a) Ultra-Lean 4-param PoE (`[-log(rank_f0+2), 1[r1], z_D2, z_DNX]`),
               (b) Unconstrained Monotonic Logistic Fusion (`[z_f0, z_D2, z_DNX]`),
               (c) Parameter-Free Morgan-2 Tanimoto Centrality Control (`+ z_tan_cent`),
               (d) `+ z_S31` (exact 1 extra scalar parameter!).
             Plus Strict Same-Formula-Only (`n=763`) & polarity (`pos_only / dual / neg_only`) slices!
  - G4: 100.0% ZERO-LEAKAGE scoring on ALL 5 external panels (`cb`, `hard`, `np1500`, `tof2k`, `np246`),
        caching raw S31 slate scores to `experiments/s31_native/eval_scores/` and checking:
          * Standalone S31 MRR@25 + shuffled-spectrum null per panel,
          * 0.531-embedded fusion on top of each panel's production `base_score` (KEEP1 R2-25 AND
            Guarded R1 with `lib<0.825` & ICE-blind protection),
          * ALL 4 `cb` VETO gates (`r1_flips_hilib==0`, `d_hilib>=-0.0010`, `r1_harm_icecov==0`, `d_cb>=-0.0015`),
          * `np246` real Enveda plant timsTOF NP direction (`base_fp25` AND `f7a_d2_05dnx`).

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.cv42_eval_ruler import _build_arm_25_df
from scripts.eval_cv50_ultra_lean_poe import cluster_boot_ci, make_murcko_folds, znorm
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore, evaluate_equivariance_on_dev, set_strict_fp32
from src.s20_xphys_model import pack_multi_spec_batch_item, select_diverse_spec_indices
from src.s20_xphys_physics import MAX_ATOMS, MAX_FRAGS, smiles_to_graph_and_cleavage, unpack_frag_masks
from src.s20_xphys_scores import _parse_spec_row
from src.s31_native_slate_model import S31NativeSlateRerank

CV50_DIR = ROOT / "experiments/cv50_ruler"
OUT_ROOT = ROOT / "experiments/s31_native"


def _parse_smiles_chunk(smis: list[str]) -> list[dict]:
    out = []
    for s in smis:
        r = smiles_to_graph_and_cleavage(str(s), max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        if r is None:
            r = smiles_to_graph_and_cleavage("C", max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        out.append(r)
    return out


def featurize_unique_smiles(smis: list[str], n_workers: int = 10) -> dict[str, dict]:
    uniq = sorted(set(smis))
    if not uniq:
        return {}
    chunk = max(1, (len(uniq) + n_workers - 1) // n_workers)
    chunks = [uniq[i : i + chunk] for i in range(0, len(uniq), chunk)]
    recs: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_parse_smiles_chunk, chunks):
            recs.extend(res)
    return dict(zip(uniq, recs))


def pack_raw_spec_rows(rows: list, max_specs: int = 4, peaks_per_spec: int = 48) -> dict[str, np.ndarray] | None:
    parsed = []
    for r in rows:
        p = _parse_spec_row(r)
        if p is not None:
            parsed.append(p)
    if not parsed:
        return None
    aids = [p[3] for p in parsed]
    pols = [p[5] for p in parsed]
    ces = [p[6] for p in parsed]
    bpis = [p[9] for p in parsed]
    sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=max_specs, rng=None)
    spec_list = [
        (parsed[j][0], parsed[j][1].astype(np.float32), parsed[j][2], parsed[j][3],
         parsed[j][5], parsed[j][6], parsed[j][7], parsed[j][8], parsed[j][9])
        for j in sel
    ]
    return pack_multi_spec_batch_item(spec_list, max_specs=max_specs, peaks_per_spec=peaks_per_spec)


def collate_parsed_graphs_bk(recs_bk: list[list[dict | None]], device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    B = len(recs_bk)
    K = max(len(x) for x in recs_bk)
    valid_recs = [r for row in recs_bk for r in row if r is not None]
    max_a = max(max(r["n_atoms"] for r in valid_recs), 1)
    max_e = max(max(r["n_edges"] for r in valid_recs), 1)
    max_f = max(max(r["n_frags"] for r in valid_recs), 1)

    atom_cat = np.zeros((B, K, max_a, 8), dtype=np.int64)
    atom_num = np.zeros((B, K, max_a, 2), dtype=np.float32)
    a_valid = np.zeros((B, K, max_a), dtype=bool)
    edge_src = np.zeros((B, K, max_e), dtype=np.int64)
    edge_dst = np.zeros((B, K, max_e), dtype=np.int64)
    edge_cat = np.zeros((B, K, max_e, 3), dtype=np.int64)
    edge_cost = np.zeros((B, K, max_e), dtype=np.float32)
    edge_valid = np.zeros((B, K, max_e), dtype=bool)
    m_ret = np.zeros((B, K, max_f, max_a), dtype=np.float32)
    f_mass = np.zeros((B, K, max_f), dtype=np.float64)
    f_cost = np.zeros((B, K, max_f), dtype=np.float32)
    f_depth = np.zeros((B, K, max_f), dtype=np.int64)
    f_valid = np.zeros((B, K, max_f), dtype=bool)
    cand_valid = np.zeros((B, K), dtype=bool)

    for b, row in enumerate(recs_bk):
        for c, r in enumerate(row):
            if r is None:
                continue
            na, ne, nf = r["n_atoms"], r["n_edges"], r["n_frags"]
            cand_valid[b, c] = True
            atom_cat[b, c, :na] = r["atom_cat"]
            atom_num[b, c, :na] = r["atom_num"]
            a_valid[b, c, :na] = True
            if ne > 0:
                edge_src[b, c, :ne] = r["edge_src"]
                edge_dst[b, c, :ne] = r["edge_dst"]
                edge_cat[b, c, :ne] = r["edge_cat"]
                edge_cost[b, c, :ne] = r["edge_cost"]
                edge_valid[b, c, :ne] = True
            m_ret[b, c, :nf, :na] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], na)
            f_mass[b, c, :nf] = r["frag_mass"]
            f_cost[b, c, :nf] = r["frag_cost"]
            f_depth[b, c, :nf] = r["frag_depth"]
            f_valid[b, c, :nf] = True

    gb = {
        "atom_cat": torch.from_numpy(atom_cat).to(device),
        "atom_num": torch.from_numpy(atom_num).to(device),
        "a_valid": torch.from_numpy(a_valid).to(device),
        "edge_src": torch.from_numpy(edge_src).to(device),
        "edge_dst": torch.from_numpy(edge_dst).to(device),
        "edge_cat": torch.from_numpy(edge_cat).to(device),
        "edge_cost": torch.from_numpy(edge_cost).to(device),
        "edge_valid": torch.from_numpy(edge_valid).to(device),
        "m_ret": torch.from_numpy(m_ret).to(device),
        "f_mass": torch.from_numpy(f_mass).to(device),
        "f_cost": torch.from_numpy(f_cost).to(device),
        "f_depth": torch.from_numpy(f_depth).to(device),
        "f_valid": torch.from_numpy(f_valid).to(device),
    }
    return gb, torch.from_numpy(cand_valid).to(device)


@torch.inference_mode()
def score_panel_df_s31(
    df: pd.DataFrame,
    spec_map: dict[str, list],
    model: S31NativeSlateRerank,
    device: torch.device,
    bs: int = 8,
    shuffle_spectra: bool = False,
) -> dict[str, np.ndarray]:
    """Score every molecule's candidate slate in `df` with S31 in strict fp32."""
    mids = []
    smis_by_mid: dict[str, list[str]] = {}
    pks_by_mid: dict[str, dict[str, np.ndarray]] = {}
    all_smis: list[str] = []

    for mid, g in df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        rows = spec_map.get(mid_s)
        if not rows:
            continue
        pk = pack_raw_spec_rows(rows, max_specs=4, peaks_per_spec=48)
        if pk is None or int(pk["n_peaks"]) == 0:
            continue
        c_smis = g["smiles"].astype(str).tolist()
        if len(c_smis) < 2:
            continue
        mids.append(mid_s)
        smis_by_mid[mid_s] = c_smis
        pks_by_mid[mid_s] = pk
        all_smis.extend(c_smis)

    graph_lut = featurize_unique_smiles(all_smis, n_workers=10)
    n = len(mids)
    if shuffle_spectra and n > 1:
        rng = np.random.default_rng(20261208)
        perm = rng.permutation(n)
        for i in range(n):
            if perm[i] == i:
                perm[i] = (i + 1) % n
        spec_mids = [mids[int(perm[i])] for i in range(n)]
    else:
        spec_mids = mids

    out: dict[str, np.ndarray] = {}
    model.eval()
    for s in range(0, n, bs):
        sub_m = mids[s : s + bs]
        sub_sp = spec_mids[s : s + bs]
        pk_items = [pks_by_mid[m] for m in sub_sp]
        P_lim = max(max(int(x["n_peaks"]) for x in pk_items), 1)
        sb = {
            k: torch.from_numpy(np.stack([x[k][:P_lim] for x in pk_items], axis=0)).to(device)
            for k in ("pk_mz", "pk_it", "pk_prec", "pk_aid", "pk_pol", "pk_spec_id", "pk_meta", "pk_feat", "pk_valid")
        }
        recs_bk = [[graph_lut[sm] for sm in smis_by_mid[m]] for m in sub_m]
        gb, cv_t = collate_parsed_graphs_bk(recs_bk, device)
        lg = model(sb, gb, cv_t)["logits"].cpu().numpy()
        for bi, m in enumerate(sub_m):
            out[m] = lg[bi, : len(smis_by_mid[m])].astype(np.float64)
    return out


def fit_listnet_ridge(X_list: list[np.ndarray], t_list: list[int], lam: np.ndarray, anchor: np.ndarray, nonneg: bool = False) -> np.ndarray:
    valid = [(X, t) for X, t in zip(X_list, t_list) if t >= 0]
    w0 = anchor.copy()

    def obj_grad(w: np.ndarray):
        loss = 0.0
        grad = np.zeros_like(w)
        for X, t in valid:
            sc = X @ w
            sc -= sc.max()
            ex = np.exp(sc)
            p = ex / ex.sum()
            loss += -np.log(max(p[t], 1e-15))
            diff = p
            diff[t] -= 1.0
            grad += X.T @ diff
        n = max(len(valid), 1)
        loss /= n
        grad /= n
        loss += 0.5 * float(np.sum(lam * ((w - anchor) ** 2)))
        grad += lam * (w - anchor)
        return loss, grad

    bounds = [(0.0, None)] * len(w0) if nonneg else None
    res = minimize(obj_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x


def eval_panel_0531_embed(
    df: pd.DataFrame,
    s31_map: dict[str, np.ndarray],
    panel_name: str,
    s31_shuf_map: dict[str, np.ndarray] | None = None,
) -> dict:
    """Evaluate S31 standalone + 0.531 production base_score embedding + cb VETO gates."""
    if "public_0521_icegl_score" in df.columns:
        base_col = "public_0521_icegl_score"
    elif "strong_incumbent" in df.columns:
        base_col = "strong_incumbent"
    elif "base_score" in df.columns:
        base_col = "base_score"
    elif "score" in df.columns:
        base_col = "score"
    else:
        base_col = None
    has_lib = "library_max" in df.columns
    has_ice = "ice" in df.columns
    has_gl = "gl" in df.columns

    rr_base, rr_s31, rr_shuf = [], [], []
    # Sweep clean, low-DOF embedded policies:
    #   KEEP1_R225(w): pin rank 1, add w * z(S31) to base z-score on ranks 2..25
    #   GUARD_R1(w):   add w * z(S31) on ALL ranks ONLY when lib_max < 0.825 AND (not ice_covered if ice present), else KEEP1!
    pol_rrs: dict[str, list[float]] = {f"keep1_w{w:.2f}": [] for w in (0.10, 0.20, 0.30, 0.45)}
    pol_rrs.update({f"guard_r1_w{w:.2f}": [] for w in (0.10, 0.20, 0.30, 0.45)})

    # cb VETO tracking per policy
    veto_stats: dict[str, dict] = {
        k: {"r1_flips_hilib": 0, "hilib_base": [], "hilib_new": [], "r1_harm_icecov": 0}
        for k in pol_rrs
    }

    for mid, g in df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        lbl = g["label"].to_numpy(dtype=np.int64)
        if base_col is not None:
            base = g[base_col].to_numpy(dtype=np.float64)
        else:
            base = -g["baseline_rank"].to_numpy(dtype=np.float64) if "baseline_rank" in g.columns else -np.arange(len(g), dtype=np.float64)
        ord_b = np.argsort(-base, kind="mergesort")
        r_b = (1.0 / (int(np.flatnonzero(lbl[ord_b] == 1)[0]) + 1)) if lbl.any() else 0.0
        rr_base.append(r_b)

        s31 = s31_map.get(mid_s)
        if s31 is None or len(s31) != len(g):
            rr_s31.append(0.0)
            if s31_shuf_map is not None:
                rr_shuf.append(0.0)
            for k in pol_rrs:
                pol_rrs[k].append(r_b)
            continue

        ord_s = np.argsort(-s31, kind="mergesort")
        rr_s31.append((1.0 / (int(np.flatnonzero(lbl[ord_s] == 1)[0]) + 1)) if lbl.any() else 0.0)
        if s31_shuf_map is not None and mid_s in s31_shuf_map:
            sh = s31_shuf_map[mid_s]
            rr_shuf.append((1.0 / (int(np.flatnonzero(lbl[np.argsort(-sh, kind="mergesort")] == 1)[0]) + 1)) if lbl.any() else 0.0)

        zb = znorm(base)
        zs = znorm(s31)
        lib_v = float(g["library_max"].iloc[0]) if has_lib and np.isfinite(g["library_max"].iloc[0]) else 0.0
        is_hilib = lib_v >= 0.825
        ice_ok = bool(has_ice and np.any(np.isfinite(g["ice"].to_numpy(dtype=np.float64))))
        gl_ok = bool(has_gl and np.any(np.isfinite(g["gl"].to_numpy(dtype=np.float64))))
        is_ice_cov = ice_ok or gl_ok
        r1_idx = int(ord_b[0])

        for w in (0.10, 0.20, 0.30, 0.45):
            # 1. KEEP1_R225
            sc_k1 = zb + w * zs
            sc_k1[r1_idx] = float(sc_k1.max()) + 10.0
            ord_k1 = np.argsort(-sc_k1, kind="mergesort")
            r_k1 = (1.0 / (int(np.flatnonzero(lbl[ord_k1] == 1)[0]) + 1)) if lbl.any() else 0.0
            key_k1 = f"keep1_w{w:.2f}"
            pol_rrs[key_k1].append(r_k1)
            if is_hilib:
                veto_stats[key_k1]["hilib_base"].append(r_b)
                veto_stats[key_k1]["hilib_new"].append(r_k1)

            # 2. GUARD_R1 (allow R1 move ONLY if not hilib AND not ice_covered!)
            sc_g = zb + w * zs
            if is_hilib or is_ice_cov:
                sc_g[r1_idx] = float(sc_g.max()) + 10.0
            ord_g = np.argsort(-sc_g, kind="mergesort")
            r_g = (1.0 / (int(np.flatnonzero(lbl[ord_g] == 1)[0]) + 1)) if lbl.any() else 0.0
            key_g = f"guard_r1_w{w:.2f}"
            pol_rrs[key_g].append(r_g)
            if is_hilib:
                veto_stats[key_g]["hilib_base"].append(r_b)
                veto_stats[key_g]["hilib_new"].append(r_g)
                if int(ord_g[0]) != r1_idx:
                    veto_stats[key_g]["r1_flips_hilib"] += 1
            if is_ice_cov and int(ord_g[0]) != r1_idx and r_g < r_b:
                veto_stats[key_g]["r1_harm_icecov"] += 1

    m_base = float(np.mean(rr_base))
    out = {
        "panel": panel_name,
        "n_mols": len(rr_base),
        "n_scored_s31": len(s31_map),
        "base_mrr25": round(m_base, 5),
        "s31_standalone_mrr25": round(float(np.mean(rr_s31)), 5),
        "s31_shuf_mrr25": round(float(np.mean(rr_shuf)), 5) if rr_shuf else None,
        "policies": {},
    }
    for k, arr in pol_rrs.items():
        m_new = float(np.mean(arr))
        vs = veto_stats[k]
        d_hilib = (float(np.mean(vs["hilib_new"])) - float(np.mean(vs["hilib_base"]))) if vs["hilib_base"] else 0.0
        veto_ok = (vs["r1_flips_hilib"] == 0) and (d_hilib >= -0.0010) and (vs["r1_harm_icecov"] == 0) and ((m_new - m_base) >= -0.0015)
        out["policies"][k] = {
            "mrr25": round(m_new, 5),
            "delta": round(m_new - m_base, 5),
            "r1_flips_hilib": vs["r1_flips_hilib"],
            "d_hilib": round(d_hilib, 5),
            "r1_harm_icecov": vs["r1_harm_icecov"],
            "cb_veto_clean": bool(veto_ok),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(OUT_ROOT / "train_tierS_s42/best.pt"))
    ap.add_argument("--tier", choices=["T", "H", "S"], default="S")
    ap.add_argument("--skip_tof2k", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    set_strict_fp32(20261208, warn_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = S31NativeSlateRerank(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"[S31 4-Gate Eval] Loaded {ckpt_path} (step={ck.get('step')}, dev_mrr={ck.get('dev_real_mrr'):.5f})", flush=True)

    store = S31SlateStore(tier=args.tier)
    score_dir = OUT_ROOT / "eval_scores"
    score_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # PART A: G3 Equivariance + Shuffled-Spectrum Null + G1/G2 on CV5.0 (n=1,097)
    # ==========================================================================
    # 1. Hard bitwise fp32 equivariance on 25 real dev slates (B=1 production mode: ZERO cross-slate padding!)
    rng_ev = np.random.default_rng(20261208)
    dev25 = rng_ev.choice(store.dev_idx, size=25, replace=False)
    perm_err, rep_err = 0.0, 0.0
    for sl_id in dev25.tolist():
        sb1, gb1, cv1, _, _ = store.collate_slates(np.array([sl_id], dtype=np.int32), rng=None, device=device, need_aux_spec=False)
        K1 = cv1.shape[1]
        with torch.inference_mode():
            o1 = model(sb1, gb1, cv1, chunk_size=K1)["logits"]
            o2 = model(sb1, gb1, cv1, chunk_size=K1)["logits"]
            rep_err = max(rep_err, float((o1[cv1] - o2[cv1]).abs().max().item()))
            for _ in range(3):
                perm = torch.tensor(rng_ev.permutation(K1), device=device, dtype=torch.long)
                gb1_p = {k: v[:, perm] for k, v in gb1.items()}
                cv1_p = cv1[:, perm]
                op = model(sb1, gb1_p, cv1_p, chunk_size=K1)["logits"]
                perm_err = max(perm_err, float((op[cv1_p] - o1[:, perm][cv1_p]).abs().max().item()))
    print(f"[G3 Equivariance B=1] perm_equiv_fp32={perm_err:.3e} | repeat_err_fp32={rep_err:.3e}", flush=True)

    # 2. Score CV5.0 real + 5 random full-dataset spectrum permutations
    @torch.inference_mode()
    def _score_cv50_items(perm_idx: np.ndarray | None = None) -> list[np.ndarray]:
        items = store.cv50_items
        n = len(items)
        spec_src = [items[int(perm_idx[i])] for i in range(n)] if perm_idx is not None else items
        res: list[np.ndarray] = []
        for s in range(0, n, 8):
            sub = items[s : s + 8]
            sub_sp = spec_src[s : s + 8]
            B = len(sub)
            Km = max(len(x["cand_pis"]) for x in sub)
            pis_bk = np.zeros((B, Km), dtype=np.int32)
            cv_np = np.zeros((B, Km), dtype=bool)
            pk_items = []
            for bi, (it_c, it_s) in enumerate(zip(sub, sub_sp)):
                k = len(it_c["cand_pis"])
                pis_bk[bi, :k] = it_c["cand_pis"]
                cv_np[bi, :k] = True
                pk_items.append(store.pack_specs_by_sids(it_s["sids"], max_specs=4, peaks_per_spec=48))
            P_lim = max(max(int(x["n_peaks"]) for x in pk_items), 1)
            sb = {
                k: torch.from_numpy(np.stack([x[k][:P_lim] for x in pk_items], axis=0)).to(device)
                for k in ("pk_mz", "pk_it", "pk_prec", "pk_aid", "pk_pol", "pk_spec_id", "pk_meta", "pk_feat", "pk_valid")
            }
            gb = store.collate_pool_graphs_bk(pis_bk, cv_np, device, need_frag_feat=False)
            lg = model(sb, gb, torch.from_numpy(cv_np).to(device))["logits"].cpu().numpy()
            for bi, it_c in enumerate(sub):
                res.append(lg[bi, : len(it_c["cand_pis"])].astype(np.float64))
        return res

    cv50_s31 = _score_cv50_items(None)
    # 5 independent full-dataset derangements for G3 shuffled-spectrum null
    shuf_mrrs = []
    n_cv = len(store.cv50_items)
    for seed_sh in range(5):
        r_sh = np.random.default_rng(7000 + seed_sh)
        p_sh = r_sh.permutation(n_cv)
        for i in range(n_cv):
            if p_sh[i] == i:
                p_sh[i] = (i + 1) % n_cv
        sh_sc = _score_cv50_items(p_sh)
        rrs = []
        for it, sc in zip(store.cv50_items, sh_sc):
            lbl = it["labels"]
            rrs.append((1.0 / (int(np.flatnonzero(lbl[np.argsort(-sc, kind="mergesort")] == 1)[0]) + 1)) if lbl.any() else 0.0)
        shuf_mrrs.append(float(np.mean(rrs)))

    # 3. Compute Morgan-2 Tanimoto centrality control (G2) & 5-fold Murcko-scaffold GroupKFold OOF on CV5.0!
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    cv_records = []
    for it, s31 in zip(store.cv50_items, cv50_s31):
        pis = it["cand_pis"]
        k = len(pis)
        # Parameter-free Tanimoto centrality (G2 control)
        fp_u64 = store._fp256_u64[pis]
        bits = store._fp256_bits[pis]
        inter = store._pop_lut[np.bitwise_and(fp_u64[:, None, :], fp_u64[None, :, :]).view(np.uint8)].sum(axis=-1).astype(np.float32)
        union = bits[:, None] + bits[None, :] - inter
        tan = inter / np.maximum(union, 1.0)
        np.fill_diagonal(tan, 0.0)
        tan_cent = tan.sum(axis=1) / max(k - 1, 1)

        rks = np.arange(1, k + 1, dtype=np.float64)
        lbl = it["labels"]
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        t_fm = store.pool_formula[pis[t_idx]] if t_idx >= 0 else ""
        sf_mask = (store.pool_formula[pis] == t_fm) if t_idx >= 0 else np.zeros(k, dtype=bool)
        cv_records.append(
            dict(
                mid=it["molecule_id"],
                fold=mid_to_fold[it["molecule_id"]],
                scaf=mid_to_scaf[it["molecule_id"]],
                polarity=it["polarity"],
                t_idx=t_idx,
                sf_mask=sf_mask,
                f_rk=-np.log(rks + 2.0),
                f_r1=(rks == 1.0).astype(np.float64),
                z_f0=znorm(it["fpnet_ll"]),
                z_d2=znorm(it["d2_ll"]),
                z_dnx=znorm(it["dnx_ll"]),
                z_tan=znorm(tan_cent),
                z_s31=znorm(s31),
                raw_s31=s31,
                raw_tan=tan_cent,
                raw_f0=it["fpnet_ll"],
                raw_d2=it["d2_ll"],
                raw_dnx=it["dnx_ll"],
            )
        )

    def _run_5fold_oof(feat_fn, lam: np.ndarray, anchor: np.ndarray, nonneg: bool = False) -> tuple[np.ndarray, np.ndarray, list[float]]:
        oof_rr = np.zeros(len(cv_records), dtype=np.float64)
        oof_sf_rr = []
        ws = []
        for f in range(5):
            tr_X = [feat_fn(r) for r in cv_records if r["fold"] != f]
            tr_t = [r["t_idx"] for r in cv_records if r["fold"] != f]
            w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anchor, nonneg=nonneg)
            ws.append(w.tolist())
            for i, r in enumerate(cv_records):
                if r["fold"] != f:
                    continue
                sc = feat_fn(r) @ w
                t = r["t_idx"]
                if t >= 0:
                    oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == t)[0]) + 1)
                    if int(r["sf_mask"].sum()) >= 2:
                        sf_m = r["sf_mask"]
                        l_sf = np.zeros(len(sc), dtype=np.int64)
                        l_sf[t] = 1
                        l_sf = l_sf[sf_m]
                        sc_sf = sc[sf_m]
                        oof_sf_rr.append(1.0 / (int(np.flatnonzero(l_sf[np.argsort(-sc_sf, kind="mergesort")] == 1)[0]) + 1))
        return oof_rr, np.asarray(oof_sf_rr, dtype=np.float64), np.mean(ws, axis=0).tolist()

    # Models compared via identical 5-fold Murcko GroupKFold OOF:
    # M1: Monotonic Logistic Fusion [z_f0, z_d2, z_dnx]
    rr_mono, sf_mono, w_mono = _run_5fold_oof(
        lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"]], axis=1),
        lam=np.array([0.05, 0.05, 0.05]), anchor=np.array([0.5, 1.0, 1.0]), nonneg=True,
    )
    # M2: Monotonic + TanCentrality (G2 Control!)
    rr_mono_tan, sf_mono_tan, w_mono_tan = _run_5fold_oof(
        lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_tan"]], axis=1),
        lam=np.array([0.05, 0.05, 0.05, 0.05]), anchor=np.array([0.5, 1.0, 1.0, 0.0]), nonneg=True,
    )
    # M3: Monotonic + S31 (G1 & G2 Test!)
    rr_mono_s31, sf_mono_s31, w_mono_s31 = _run_5fold_oof(
        lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_s31"]], axis=1),
        lam=np.array([0.05, 0.05, 0.05, 0.05]), anchor=np.array([0.5, 1.0, 1.0, 0.0]), nonneg=True,
    )
    # M4: Ultra-Lean 4-param PoE vs +S31
    rr_poe4, _, w_poe4 = _run_5fold_oof(
        lambda r: np.stack([r["f_rk"], r["f_r1"], r["z_d2"], r["z_dnx"]], axis=1),
        lam=np.array([0.1, 2.0, 1.0, 1.0]), anchor=np.array([1.0, 0.5, 0.0, 0.0]), nonneg=False,
    )
    rr_poe5_s31, _, w_poe5_s31 = _run_5fold_oof(
        lambda r: np.stack([r["f_rk"], r["f_r1"], r["z_d2"], r["z_dnx"], r["z_s31"]], axis=1),
        lam=np.array([0.1, 2.0, 1.0, 1.0, 1.0]), anchor=np.array([1.0, 0.5, 0.0, 0.0, 0.0]), nonneg=False,
    )
    # M5: FPNet_f0 + TanCentrality vs FPNet_f0 + S31
    rr_f0_tan, _, _ = _run_5fold_oof(
        lambda r: np.stack([r["z_f0"], r["z_tan"]], axis=1),
        lam=np.array([0.05, 0.05]), anchor=np.array([1.0, 0.0]), nonneg=True,
    )
    rr_f0_s31, _, _ = _run_5fold_oof(
        lambda r: np.stack([r["z_f0"], r["z_s31"]], axis=1),
        lam=np.array([0.05, 0.05]), anchor=np.array([1.0, 0.0]), nonneg=True,
    )

    rr_s31_only = np.array([
        (1.0 / (int(np.flatnonzero(np.argsort(-r["raw_s31"], kind="mergesort") == r["t_idx"])[0]) + 1)) if r["t_idx"] >= 0 else 0.0
        for r in cv_records
    ])
    rr_tan_only = np.array([
        (1.0 / (int(np.flatnonzero(np.argsort(-r["raw_tan"], kind="mergesort") == r["t_idx"])[0]) + 1)) if r["t_idx"] >= 0 else 0.0
        for r in cv_records
    ])
    clusters = [r["scaf"] for r in cv_records]

    boot_g1_mono = cluster_boot_ci(rr_mono_s31 - rr_mono, clusters)
    boot_g2_mono = cluster_boot_ci(rr_mono_s31 - rr_mono_tan, clusters)
    boot_g1_poe = cluster_boot_ci(rr_poe5_s31 - rr_poe4, clusters)
    boot_g2_f0 = cluster_boot_ci(rr_f0_s31 - rr_f0_tan, clusters)

    # Polarity breakdown of OOF Mono+S31 vs Mono
    pol_breakdown = {}
    for p_name in ("pos_only", "dual", "neg_only"):
        ix = [i for i, r in enumerate(cv_records) if r["polarity"] == p_name]
        if ix:
            pol_breakdown[p_name] = {
                "n": len(ix),
                "mono_mrr25": round(float(rr_mono[ix].mean()), 5),
                "mono_s31_mrr25": round(float(rr_mono_s31[ix].mean()), 5),
                "delta": round(float((rr_mono_s31[ix] - rr_mono[ix]).mean()), 5),
                "s31_standalone": round(float(rr_s31_only[ix].mean()), 5),
            }

    cv50_summary = {
        "n_cv50": len(cv_records),
        "standalone": {
            "s31": round(float(rr_s31_only.mean()), 5),
            "s31_shuf_5perm_mean": round(float(np.mean(shuf_mrrs)), 5),
            "s31_null_delta": round(float(np.mean(shuf_mrrs) - rr_s31_only.mean()), 5),
            "tan_centrality": round(float(rr_tan_only.mean()), 5),
        },
        "oof_5fold_murcko": {
            "mono_f0_d2_dnx": round(float(rr_mono.mean()), 5),
            "mono_plus_tan": round(float(rr_mono_tan.mean()), 5),
            "mono_plus_s31": round(float(rr_mono_s31.mean()), 5),
            "w_mono_plus_s31": [round(x, 4) for x in w_mono_s31],
            "poe4": round(float(rr_poe4.mean()), 5),
            "poe4_plus_s31": round(float(rr_poe5_s31.mean()), 5),
            "w_poe4_plus_s31": [round(x, 4) for x in w_poe5_s31],
            "f0_plus_tan": round(float(rr_f0_tan.mean()), 5),
            "f0_plus_s31": round(float(rr_f0_s31.mean()), 5),
        },
        "strict_same_formula_oof": {
            "n_sf": len(sf_mono),
            "mono_sf": round(float(sf_mono.mean()), 5),
            "mono_tan_sf": round(float(sf_mono_tan.mean()), 5),
            "mono_s31_sf": round(float(sf_mono_s31.mean()), 5),
            "delta_vs_mono": round(float(sf_mono_s31.mean() - sf_mono.mean()), 5),
            "delta_vs_tan": round(float(sf_mono_s31.mean() - sf_mono_tan.mean()), 5),
        },
        "boot_10k_murcko": {
            "G1_mono_s31_vs_mono": boot_g1_mono,
            "G2_mono_s31_vs_mono_tan": boot_g2_mono,
            "G1_poe_s31_vs_poe4": boot_g1_poe,
            "G2_f0_s31_vs_f0_tan": boot_g2_f0,
        },
        "polarity_oof": pol_breakdown,
    }
    print("[CV5.0 5-Fold OOF + 10k Murcko Bootstrap]", json.dumps(cv50_summary, indent=2), flush=True)

    # ==========================================================================
    # PART B: G4 100%-Zero-Leakage 5-Panel (cb/hard/np1500/tof2k/np246) Audit!
    # ==========================================================================
    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()
    panel_reports = {}

    panel_list = ["cb", "hard", "np1500"] if args.skip_tof2k else ["cb", "hard", "np1500", "tof2k"]
    for pn in panel_list:
        tp = time.time()
        df_p = panels[pn]
        smap = map_panel_mid_to_spec_rows(df_p, rows_by_key)
        s31_m = score_panel_df_s31(df_p, smap, model, device, bs=8, shuffle_spectra=False)
        s31_sh = score_panel_df_s31(df_p, smap, model, device, bs=8, shuffle_spectra=True) if pn in ("cb", "hard") else None

        # Cache per-candidate S31 scores cleanly to parquet
        rows_sv = []
        for mid, g in df_p.groupby("molecule_id", sort=False):
            ms = str(mid)
            sc = s31_m.get(ms)
            if sc is None or len(sc) != len(g):
                continue
            for smi, val in zip(g["smiles"].astype(str).tolist(), sc.tolist()):
                rows_sv.append((ms, smi, float(val)))
        pd.DataFrame(rows_sv, columns=["molecule_id", "smiles", "s31_logit"]).to_parquet(
            score_dir / f"{pn}_s31_scores.parquet", index=False
        )

        rep = eval_panel_0531_embed(df_p, s31_m, pn, s31_shuf_map=s31_sh)
        rep["elapsed_s"] = round(time.time() - tp, 1)
        panel_reports[pn] = rep
        print(f"[Panel {pn} (0% leak)] base={rep['base_mrr25']:.5f} | s31_alone={rep['s31_standalone_mrr25']:.5f} | "
              f"keep1_w0.20={rep['policies']['keep1_w0.20']['delta']:+.5f} | "
              f"guard_r1_w0.20={rep['policies']['guard_r1_w0.20']['delta']:+.5f} "
              f"(veto_clean={rep['policies']['guard_r1_w0.20']['cb_veto_clean']}) in {rep['elapsed_s']}s", flush=True)

    # Score np246 (100% zero-leakage real Enveda plant timsTOF NPs!) on BOTH base_fp25 AND f7a_d2_05dnx!
    tp = time.time()
    np246_smap = load_np246_specs()
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    for arm_name, col_opt in [("np246_base_fp25", None), ("np246_d2_05dnx", "blend_d2_05dnx")]:
        df_np = _build_arm_25_df(top100, col_opt)
        s31_m = score_panel_df_s31(df_np, np246_smap, model, device, bs=8, shuffle_spectra=False)
        s31_sh = score_panel_df_s31(df_np, np246_smap, model, device, bs=8, shuffle_spectra=True)
        rows_sv = []
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            sc = s31_m.get(ms)
            if sc is None or len(sc) != len(g):
                continue
            for smi, val in zip(g["smiles"].astype(str).tolist(), sc.tolist()):
                rows_sv.append((ms, smi, float(val)))
        pd.DataFrame(rows_sv, columns=["molecule_id", "smiles", "s31_logit"]).to_parquet(
            score_dir / f"{arm_name}_s31_scores.parquet", index=False
        )
        rep = eval_panel_0531_embed(df_np, s31_m, arm_name, s31_shuf_map=s31_sh)
        panel_reports[arm_name] = rep
        print(f"[Panel {arm_name} (0% leak)] base={rep['base_mrr25']:.5f} | s31_alone={rep['s31_standalone_mrr25']:.5f} "
              f"(shuf={rep['s31_shuf_mrr25']:.5f}) | keep1_w0.20={rep['policies']['keep1_w0.20']['delta']:+.5f} | "
              f"guard_r1_w0.20={rep['policies']['guard_r1_w0.20']['delta']:+.5f}", flush=True)

    # Compute final 4-Gate PASS/FAIL verdict
    g1_pass = (boot_g1_mono["mean"] >= 0.003) and (boot_g1_mono["ci_lo_95"] > 0.0)
    g2_pass = (boot_g2_mono["mean"] >= 0.003) and (boot_g2_mono["ci_lo_95"] > 0.0)
    g3_pass = (
        (perm_err < 1e-6)
        and (rep_err < 1e-6)
        and (cv50_summary["standalone"]["s31_null_delta"] <= -0.003)
    )
    cb_k1_clean = panel_reports["cb"]["policies"]["keep1_w0.20"]["cb_veto_clean"]
    cb_g1_clean = panel_reports["cb"]["policies"]["guard_r1_w0.20"]["cb_veto_clean"]
    np246_dir_ok = (
        panel_reports["np246_base_fp25"]["policies"]["keep1_w0.20"]["delta"] >= 0.0
        or panel_reports["np246_d2_05dnx"]["policies"]["keep1_w0.20"]["delta"] >= 0.0
    )
    g4_pass = bool(cb_k1_clean and cb_g1_clean and np246_dir_ok)

    full_report = {
        "ckpt": str(ckpt_path),
        "ckpt_step": ck.get("step"),
        "tier": args.tier,
        "equivariance": {"perm_equiv_fp32": perm_err, "repeat_err_fp32": rep_err},
        "cv50_summary": cv50_summary,
        "panel_reports": panel_reports,
        "binding_4gates": {
            "G1_cv50_beat_mono_ge_0003_ci_gt_0": g1_pass,
            "G2_cv50_beat_tan_ge_0003_ci_gt_0": g2_pass,
            "G3_equiv_lt_1e6_and_shuf_null": g3_pass,
            "G4_zero_leak_cb_veto_and_np246_dir": g4_pass,
            "ALL_4_GATES_PASS": bool(g1_pass and g2_pass and g3_pass and g4_pass),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    p_out = OUT_ROOT / "s31_4gate_eval_report.json"
    p_out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("\n=== BINDING 4-GATE VERDICT ===", json.dumps(full_report["binding_4gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
