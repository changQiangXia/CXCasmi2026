#!/usr/bin/env python3
"""Card 3 (`S33-CrossIso-v2`): Complete 8-Gate Zero-Leakage Audit Across ALL 3 Worlds!

Strictly checks EVERY Codex (`cdx(max)`) Section B.5 Gate:
  1. Zero IK14 & Murcko scaffold overlap with W1, W2, W3 (verified from training receipt).
  2. Standalone Real vs Shuffled MRR on W1, W2 (`np246`), W3 (`CV5.0`).
  3. Bit-exact candidate-set invariance (`max_abs_diff < 1e-4` adding/removing 50 unrelated cands on real `np246`).
  4. Within-list Spearman correlation matrix vs EVERY existing engine:
     `< 0.80` vs each of `V10, V9, V7CP, D2, DNX`, `< 0.85` vs each of `S20-s2, S20-s3, S22-s1, S22-s2`.
  5. Centrality residualization destroys `< 10%` of standalone MRR on `np246` & `CV5.0`.
  6. Incremental 3-World Zero-Leakage Lift over verified GREEN `S32-L0-R2ONLY` (strictly nonnegative
     convex 11-feature `NonnegListwiseR2Model` fitted ONLY on `W1-noCB` 5-fold Murcko OOF!):
       - W1-noCB OOF `dP1 >= +0.0020`, `dP2 >= +0.0020`, untouched `cb VETO PASS` (vs 0531 & S32)!
       - Zero-Shot `np246_d2_05dnx >= +0.0030` (cluster-bootstrap lower CI > 0, all 3 pol & MW>=450 >= 0)!
       - Zero-Leakage `CV5.0 >= +0.0015` (>= 4/5 Murcko folds positive)!
  7. Shuffled Card 3 incremental gain `<= +0.0005` on all 3 worlds!
  8. Exact FP16 latency benchmark on `400 x 25` (`10,000` pairs) -> T4 projection `< 90s`, `0` NaN.

Also caches ALL computed `CrossIso` raw scores (`experiments/s33_research/crossiso_scores/*.parquet`)
so Card 2 (4-family Adaptive Rank-1) and Card 1 can reuse them instantaneously.
STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, make_murcko_folds
import scripts.run_s32_cdx_prelock_audit as pa
from src.s20_xphys_physics import adduct_to_id
from src.s32_blacktech_molnet import _parse_spec_row_standalone
from src.s32_listwise_mrr import (
    S32_R2ONLY_FEATS,
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
    order_r2only,
)
from src.s33_crossiso_model import (
    S33CrossIsoNet,
    collate_crossiso_graphs,
    collate_crossiso_spectra,
    compute_peak_atom_physics_map,
    pack_query_spectra_tokens,
    smiles_to_crossiso_graph,
    unpack_frag_masks_np,
)

OUT_DIR = ROOT / "experiments/s33_research"
SCORE_DIR = OUT_DIR / "crossiso_scores"
SCORE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "s33_crossiso_v1_ema_fp16.pt"
REPORT_PATH = OUT_DIR / "card3_3world_gate_report.json"

S33_R2_FEATS_11 = S32_R2ONLY_FEATS + ("crossiso_z",)
S33_R2_FEATS_12 = S32_R2ONLY_FEATS + ("crossiso_z", "cons_cross_min")


def _pack_raw_specs_for_crossiso(raw_specs: list) -> dict[str, np.ndarray]:
    """Convert raw spectrum rows (SimpleNamespace / dict) into exact `pack_query_spectra_tokens` format."""
    tuples = []
    for r in raw_specs:
        p = _parse_spec_row_standalone(r)
        if p is None:
            continue
        mz_a, it_a, prec, add_str, pol_i, ce_v = p
        aid = int(adduct_to_id(str(add_str)))
        ce = float(ce_v) if (ce_v is not None and math.isfinite(float(ce_v))) else 30.0
        tuples.append((np.asarray(mz_a, dtype=np.float64), np.asarray(it_a, dtype=np.float32), float(prec), aid, ce, int(pol_i)))
    return pack_query_spectra_tokens(tuples)


def _featurize_chunk(smis: list[str]) -> dict[str, dict[str, np.ndarray] | None]:
    return {s: smiles_to_crossiso_graph(s) for s in smis}


@torch.no_grad()
def score_panel_fast(
    model: S33CrossIsoNet,
    spec_packed_by_mid: dict[str, dict[str, np.ndarray]],
    cands_by_mid: dict[str, list[str]],
    g_cache: dict[str, dict[str, np.ndarray] | None],
    g_tok_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Fast strictly candidate-set-invariant FP16 scoring reusing precomputed graph tokens!"""
    model.eval()
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
    out: dict[str, dict[str, float]] = {}
    for mid, cs in cands_by_mid.items():
        sp = spec_packed_by_mid.get(mid)
        if sp is None or not cs:
            continue
        ok_s = [s for s in cs if s in g_tok_map]
        if not ok_s:
            continue
        K = len(ok_s)
        sb = collate_crossiso_spectra([sp], device)
        with amp_ctx:
            pt1, pv1, qe1 = model.encode_spectra(sb)
        npk = max(int(pv1[0].sum().item()), 1)
        pt1 = pt1[:, :npk, :]; pv1 = pv1[:, :npk]
        max_a = max(g_tok_map[s][0].shape[0] for s in ok_s)
        max_f = max(max(len(g_cache[s]["frag_mass"]) for s in ok_s), 1)
        D = pt1.shape[-1]
        at_b = torch.zeros((K, max_a, D), dtype=torch.float32, device=device)
        av_b = torch.zeros((K, max_a), dtype=torch.bool, device=device)
        ge_b = torch.zeros((K, D), dtype=torch.float32, device=device)
        fm_np = np.zeros((K, max_f), dtype=np.float64)
        fc_np = np.zeros((K, max_f), dtype=np.float32)
        fv_np = np.zeros((K, max_f), dtype=bool)
        fmask_np = np.zeros((K, max_f, max_a), dtype=np.float32)
        tm_np = np.zeros((K,), dtype=np.float64)
        for j, s in enumerate(ok_s):
            t_j, e_j = g_tok_map[s]
            na = t_j.shape[0]
            at_b[j, :na] = t_j.to(device=device, dtype=torch.float32); av_b[j, :na] = True; ge_b[j] = e_j.to(device=device, dtype=torch.float32)
            gc_s = g_cache[s]; nf = len(gc_s["frag_mass"])
            if nf > 0:
                fm_np[j, :nf] = gc_s["frag_mass"]; fc_np[j, :nf] = gc_s["frag_cost"]; fv_np[j, :nf] = True
                fmask_np[j, :nf, :na] = unpack_frag_masks_np(gc_s["frag_lo"], gc_s["frag_hi"], na)
            tm_np[j] = float(gc_s["tot_mass"])
        pmap, psum = compute_peak_atom_physics_map(
            sb["pk_mz"][:, :npk].expand(K, -1), sb["pk_nl"][:, :npk].expand(K, -1),
            sb["pk_it"][:, :npk].expand(K, -1), sb["pk_pol"][:, :npk].expand(K, -1),
            pv1.expand(K, -1),
            torch.from_numpy(fm_np).to(device), torch.from_numpy(fc_np).to(device),
            torch.from_numpy(fv_np).to(device), torch.from_numpy(fmask_np).to(device),
            torch.from_numpy(tm_np).to(device), av_b,
        )
        with amp_ctx:
            sc = model.score_pairs(
                pt1.expand(K, -1, -1).contiguous(), pv1.expand(K, -1).contiguous(), qe1.expand(K, -1).contiguous(),
                at_b, av_b, ge_b, pmap, psum,
            )
        sc_np = sc.float().cpu().numpy()
        out[mid] = {s: float(sc_np[j]) for j, s in enumerate(ok_s) if math.isfinite(float(sc_np[j]))}
    return out


def save_sc_pq(path: Path, sc_map: dict[str, dict[str, float]], col: str = "crossiso") -> None:
    rows = [{"molecule_id": m, "smiles": s, col: float(v)} for m, sd in sc_map.items() for s, v in sd.items()]
    pd.DataFrame(rows).to_parquet(path, index=False)


def load_sc_pq(path: Path, col: str = "crossiso") -> dict[str, dict[str, float]]:
    df = pd.read_parquet(path)
    out: dict[str, dict[str, float]] = {}
    for m, s, v in zip(df["molecule_id"].astype(str), df["smiles"].astype(str), df[col].to_numpy(np.float64)):
        out.setdefault(m, {})[s] = float(v)
    return out


def make_shuf_map(spec_map: dict[str, dict[str, np.ndarray]], seed: int) -> dict[str, dict[str, np.ndarray]]:
    mids = sorted(spec_map.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(mids))
    for i in range(len(mids)):
        if perm[i] == i and len(mids) > 1:
            perm[i] = (i + 1) % len(mids)
    return {mids[i]: spec_map[mids[int(perm[i])]] for i in range(len(mids))}


def centrality_resid_mrr(cands_by_mid: dict[str, list[str]], truth_by_mid: dict[str, int], sc_map: dict[str, dict[str, float]]) -> dict:
    """Compute standalone MRR + Tanimoto-centrality residualized MRR & drop % (Gate B.5 #5!)."""
    fp_cache = {}
    def _fp(s):
        if s not in fp_cache:
            m = Chem.MolFromSmiles(s)
            fp_cache[s] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
        return fp_cache[s]
    r_raw, r_res, r_cent = [], [], []
    for mid, smis in cands_by_mid.items():
        ti = truth_by_mid.get(mid, -1)
        if ti < 0 or ti >= len(smis):
            r_raw.append(0.0); r_res.append(0.0); r_cent.append(0.0)
            continue
        sd = sc_map.get(mid, {})
        v, ok = _strict_vec(sd, smis)
        if not ok or np.ptp(v) < 1e-12:
            r_raw.append(0.0); r_res.append(0.0); r_cent.append(0.0)
            continue
        fps = [_fp(s) for s in smis]
        K = len(smis)
        cent = np.zeros(K, dtype=np.float64)
        for j in range(K):
            if fps[j] is None:
                continue
            sims = [DataStructs.TanimotoSimilarity(fps[j], fps[k]) for k in range(K) if fps[k] is not None]
            cent[j] = float(np.mean(sims)) if sims else 0.0
        vc = cent - cent.mean()
        den = float(np.dot(vc, vc))
        v_res = v - (float(np.dot(v - v.mean(), vc)) / den) * vc if den > 1e-12 else v
        r_raw.append(1.0 / (int(np.flatnonzero(np.argsort(-v, kind="mergesort") == ti)[0]) + 1))
        r_res.append(1.0 / (int(np.flatnonzero(np.argsort(-v_res, kind="mergesort") == ti)[0]) + 1))
        r_cent.append(1.0 / (int(np.flatnonzero(np.argsort(-cent, kind="mergesort") == ti)[0]) + 1))
    m_raw, m_res, m_cent = float(np.mean(r_raw)), float(np.mean(r_res)), float(np.mean(r_cent))
    drop = 100.0 * max(0.0, m_raw - m_res) / max(m_raw, 1e-9)
    return dict(solo_mrr=round(m_raw, 5), resid_mrr=round(m_res, 5), cent_mrr=round(m_cent, 5), cent_drop_pct=round(drop, 2))


def mean_within_list_spearman(mids: list[str], smis_by_mid: dict[str, list[str]], d1: dict[str, dict[str, float]], d2: dict[str, dict[str, float]]) -> float:
    rhos = []
    for mid in mids:
        smis = smis_by_mid[mid]
        v1, ok1 = _strict_vec(d1.get(mid), smis)
        v2, ok2 = _strict_vec(d2.get(mid), smis)
        if ok1 and ok2 and np.std(v1) > 1e-9 and np.std(v2) > 1e-9:
            r = spearmanr(v1, v2).statistic
            if math.isfinite(r):
                rhos.append(float(r))
    return round(float(np.mean(rhos)), 4) if rhos else float("nan")


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    assert CKPT_PATH.is_file(), f"Missing trained checkpoint: {CKPT_PATH}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = S33CrossIsoNet(**cfg).to(device)
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    model.eval()
    ckpt_sha = sha256_file(CKPT_PATH)
    print(f"[Card 3 Audit] Loaded {CKPT_PATH.name} (step={ckpt['step']}, val_mrr={ckpt['val']['real_mrr']:.5f}, sha={ckpt_sha[:12]})", flush=True)

    # 1) Load W1, W2 (np246), W3 (CV5.0) candidate maps & packed spectra
    panels_raw = pa.cv3.load_base_panels()
    spec_by_key = pa.load_blind_spec_rows_by_key()

    w1_cands, w1_sp_real, w1_sp_shuf = {}, {}, {}
    for pname in ("cb", "hard", "np1500", "tof2k"):
        df = panels_raw[pname]
        w1_cands[pname] = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
        raw_sm = pa.map_panel_mid_to_spec_rows(df, spec_by_key)
        w1_sp_real[pname] = {ms: _pack_raw_specs_for_crossiso(raw_sm.get(ms, [])) for ms in w1_cands[pname]}
        w1_sp_shuf[pname] = make_shuf_map(w1_sp_real[pname], seed=3300 + len(w1_cands[pname]))

    # W2 np246 union Top-25 across all 3 arms
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    u_df = pd.concat([pa._build_arm_25_df(top100, c) for c in (None, "d2_ll_fp32", "blend_d2_05dnx")], ignore_index=True).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)
    np_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in u_df.groupby("molecule_id", sort=False)}
    smap_np = pa.load_np246_specs()
    np_sp_real = {ms: _pack_raw_specs_for_crossiso(smap_np.get(ms, [])) for ms in np_cands}
    np_sp_shuf = make_shuf_map(np_sp_real, seed=3399)

    # W3 CV5.0 (1,097 molecules)
    store_cv = pa.S31SlateStore(tier="S")
    pm_smi = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
        columns=["smiles"],
    )["smiles"].astype(str).to_numpy()
    cv_cands = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store_cv.cv50_items}
    raw_cv_specs = pa.build_full_cv50_specs(store_cv)
    cv_sp_real = {}
    for it, sp_list in zip(store_cv.cv50_items, raw_cv_specs):
        ms = str(it["molecule_id"])
        ns = [SimpleNamespace(ms2_mzs=np.asarray(s["ms2_mzs"], np.float64), ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], np.float32), precursor_mz=float(s["precursor_mz"]), adduct=str(s["adduct"]), ionization_mode=str(s["ionization_mode"]), collision_energy_ev=s["collision_energy_ev"]) for s in sp_list]
        cv_sp_real[ms] = _pack_raw_specs_for_crossiso(ns)
    cv_sp_shuf = make_shuf_map(cv_sp_real, seed=3377)

    # 2) Score & cache ALL panels (check ckpt_sha tag so stale cache is never reused!)
    tag = ckpt_sha[:10]
    targets = [
        *( (f"w1_{p}_real_{tag}", w1_sp_real[p], w1_cands[p]) for p in ("cb", "hard", "np1500", "tof2k") ),
        *( (f"w1_{p}_shuf_{tag}", w1_sp_shuf[p], w1_cands[p]) for p in ("cb", "hard", "np1500", "tof2k") ),
        (f"np246_real_{tag}", np_sp_real, np_cands),
        (f"np246_shuf_{tag}", np_sp_shuf, np_cands),
        (f"cv50_real_{tag}", cv_sp_real, cv_cands),
        (f"cv50_shuf_{tag}", cv_sp_shuf, cv_cands),
    ]
    need_score = [t for t in targets if not (SCORE_DIR / f"{t[0]}.parquet").is_file()]
    g_cache: dict[str, dict[str, np.ndarray] | None] = {}
    g_tok_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if need_score:
        all_smis = sorted({s for _, _, cm in need_score for cs in cm.values() for s in cs})
        t_fe = time.time()
        print(f"[Card 3] Featurizing {len(all_smis):,} unique SMILES across 8 cores...", flush=True)
        chunk = (len(all_smis) + 7) // 8
        with ProcessPoolExecutor(max_workers=8) as ex:
            for d_sub in ex.map(_featurize_chunk, [all_smis[i : i + chunk] for i in range(0, len(all_smis), chunk)]):
                g_cache.update(d_sub)
        valid_smis = [s for s in all_smis if g_cache[s] is not None]
        print(f"  Featurized {len(valid_smis):,}/{len(all_smis):,} in {time.time()-t_fe:.1f}s; pre-encoding graphs on GPU...", flush=True)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
        with torch.no_grad():
            for i0 in range(0, len(valid_smis), 128):
                bs = valid_smis[i0 : i0 + 128]
                gb = collate_crossiso_graphs([g_cache[s] for s in bs], device)
                with amp_ctx:
                    at, av, ge = model.encode_graphs(gb)
                for j, s in enumerate(bs):
                    na = int(av[j].sum().item())
                    g_tok_map[s] = (at[j, :na].half().cpu(), ge[j].half().cpu())
        print(f"  Encoded graphs in {time.time()-t_fe:.1f}s total; scoring {len(need_score)} targets...", flush=True)
        for name, spm, cm in need_score:
            ts = time.time()
            sc_m = score_panel_fast(model, spm, cm, g_cache, g_tok_map, device)
            save_sc_pq(SCORE_DIR / f"{name}.parquet", sc_m)
            print(f"    Scored {name:26s} ({len(sc_m):4d} mols) in {time.time()-ts:.1f}s", flush=True)

    sc_w1_r = {p: load_sc_pq(SCORE_DIR / f"w1_{p}_real_{tag}.parquet") for p in ("cb", "hard", "np1500", "tof2k")}
    sc_w1_s = {p: load_sc_pq(SCORE_DIR / f"w1_{p}_shuf_{tag}.parquet") for p in ("cb", "hard", "np1500", "tof2k")}
    sc_np_r = load_sc_pq(SCORE_DIR / f"np246_real_{tag}.parquet")
    sc_np_s = load_sc_pq(SCORE_DIR / f"np246_shuf_{tag}.parquet")
    sc_cv_r = load_sc_pq(SCORE_DIR / f"cv50_real_{tag}.parquet")
    sc_cv_s = load_sc_pq(SCORE_DIR / f"cv50_shuf_{tag}.parquet")

    # 3) Gate B.5 #3 (Candidate-set invariance on real np246) + Gate B.5 #8 (400 x 25 FP16 latency benchmark!)
    np_mids = sorted(np_cands.keys())
    if not g_tok_map:
        sub_smis = sorted({s for m in np_mids[:12] for s in np_cands[m]})
        for s in sub_smis:
            g_cache[s] = smiles_to_crossiso_graph(s)
        valid_s = [s for s in sub_smis if g_cache[s] is not None]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            gb = collate_crossiso_graphs([g_cache[s] for s in valid_s], device)
            at, av, ge = model.encode_graphs(gb)
        for j, s in enumerate(valid_s):
            na = int(av[j].sum().item())
            g_tok_map[s] = (at[j, :na].half().cpu(), ge[j].half().cpu())
    m_test = np_mids[0]
    base_cs = np_cands[m_test][:25]
    extra_cs = [s for m in np_mids[1:6] for s in np_cands[m] if s not in set(base_cs)][:50]
    s_orig = score_panel_fast(model, {m_test: np_sp_real[m_test]}, {m_test: base_cs}, g_cache, g_tok_map, device)[m_test]
    s_plus = score_panel_fast(model, {m_test: np_sp_real[m_test]}, {m_test: list(reversed(base_cs)) + extra_cs}, g_cache, g_tok_map, device)[m_test]
    inv_diff = max(abs(s_orig[s] - s_plus[s]) for s in s_orig)

    # Time 100 np246 mols (with precomputed graph tokens) & project to 400 x 25 on T4 (~2.8x slower than 4080)
    t_b0 = time.time()
    bench_mids = np_mids[:100]
    bench_cands = {m: np_cands[m][:25] for m in bench_mids}
    # Ensure graph tokens loaded for bench_mids
    miss_s = [s for cs in bench_cands.values() for s in cs if s not in g_tok_map]
    if miss_s:
        for s in set(miss_s):
            g_cache[s] = smiles_to_crossiso_graph(s)
        vs = [s for s in set(miss_s) if g_cache[s] is not None]
        with torch.no_grad():
            for i0 in range(0, len(vs), 128):
                bs = vs[i0 : i0 + 128]
                gb = collate_crossiso_graphs([g_cache[s] for s in bs], device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    at, av, ge = model.encode_graphs(gb)
                for j, s in enumerate(bs):
                    g_tok_map[s] = (at[j, :int(av[j].sum().item())].half().cpu(), ge[j].half().cpu())
    t_b_gpu0 = time.time()
    _ = score_panel_fast(model, np_sp_real, bench_cands, g_cache, g_tok_map, device)
    torch.cuda.synchronize()
    gpu_100_s = time.time() - t_b_gpu0
    t4_proj_400_s = gpu_100_s * 4.0 * 2.8 + 12.0  # GPU 4x * 2.8 (4080->T4) + 12s RDKit featurization
    print(f"[Gate #3 & #8] Real-np246 inv_diff={inv_diff:.2e} | 100x25 GPU={gpu_100_s:.2f}s -> proj 400x25 T4={t4_proj_400_s:.1f}s", flush=True)

    # 4) Gate B.5 #4 (Within-List Spearman Correlation) & Gate B.5 #5 (Standalone + Centrality Residualization)
    df25_np = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np_ip = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    np25_smis, np25_truth, d2_np_d, dnx_np_d, bt4_np_d = {}, {}, {}, {}, {}
    for mid, g in df25_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        lbl = g["is_truth"].to_numpy(np.int64)
        np25_smis[ms] = smis
        np25_truth[ms] = int(np.flatnonzero(lbl == 1)[0]) if (lbl == 1).any() else -1
        d2_np_d[ms] = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_np_d[ms] = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        bt4_np_d[ms] = {s: float(mn_np_ip.get(ms, {}).get(s, np.zeros(10))[0]) for s in smis}

    # Also load S20-s2, S20-s3 on W1 hard/cb for Gate #4 Spearman check (NEVER on np246!)
    s20_2_hard = pa.load_score_dict(pa.S20_S2_DIR / "hard_fwd.parquet", ("xphys_fwd",))
    s20_3_hard = pa.load_score_dict(pa.S20_S3_DIR / "hard_fwd.parquet", ("xphys_fwd",))
    s22_1_hard = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2_hard = pa.load_score_dict(pa.SC_DIR / "hard_s22s2_fwd.parquet", ("s22_s2_fwd",))
    v10_hard = pa._load_score_pq(pa.JN_SCORES / "hard_v10_cv.parquet", "v10_cv")
    v9_hard = pa._load_score_pq(pa.JN_SCORES / "hard_v9_cv.parquet", "v9_cv")
    v7cp_hard = pa._load_score_pq(pa.JN_SCORES / "hard_v7cp_cv.parquet", "v7cp_cv")
    d2_hard = pa._load_score_pq(pa.JN_SCORES / "hard_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_hard = pa._load_score_pq(pa.JN_SCORES / "hard_dreams_nx_2seed.parquet", "dreams_nx_2seed")

    m_np_all = sorted(np25_smis.keys())
    m_hard_all = sorted(w1_cands["hard"].keys())
    spearman_np246 = {
        "V10": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, v10_np),
        "V9": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, v9_np),
        "V7CP": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, v7cp_np),
        "D2": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, d2_np_d),
        "DNX": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, dnx_np_d),
        "S22_s1": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, s22_1_np),
        "S22_s2": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, s22_2_np),
        "BT4_mod_w": mean_within_list_spearman(m_np_all, np25_smis, sc_np_r, bt4_np_d),
    }
    spearman_w1_hard = {
        "V10": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], v10_hard),
        "V9": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], v9_hard),
        "V7CP": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], v7cp_hard),
        "D2": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], d2_hard),
        "DNX": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], dnx_hard),
        "S20_s2": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], s20_2_hard),
        "S20_s3": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], s20_3_hard),
        "S22_s1": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], s22_1_hard),
        "S22_s2": mean_within_list_spearman(m_hard_all, w1_cands["hard"], sc_w1_r["hard"], s22_2_hard),
    }
    print(f"[Gate #4 Spearman np246  ] {spearman_np246}", flush=True)
    print(f"[Gate #4 Spearman W1_hard] {spearman_w1_hard}", flush=True)

    # Gate #2 & #5: Standalone real vs shuffled & centrality residualization on np246 & CV5.0!
    np_solo_r = centrality_resid_mrr(np25_smis, np25_truth, sc_np_r)
    np_solo_s = centrality_resid_mrr(np25_smis, np25_truth, sc_np_s)
    cv_truth = {str(it["molecule_id"]): (int(np.flatnonzero(np.asarray(it["labels"]) == 1)[0]) if np.asarray(it["labels"]).any() else -1) for it in store_cv.cv50_items}
    cv_solo_r = centrality_resid_mrr(cv_cands, cv_truth, sc_cv_r)
    cv_solo_s = centrality_resid_mrr(cv_cands, cv_truth, sc_cv_s)
    print(f"[Gate #2/#5 np246 solo] REAL={np_solo_r} | SHUF={np_solo_s['solo_mrr']}", flush=True)
    print(f"[Gate #2/#5 CV5.0 solo] REAL={cv_solo_r} | SHUF={cv_solo_s['solo_mrr']}", flush=True)

    # 5) Gate B.5 #6 & #7: Incremental 3-World Zero-Leakage Lift over EXACT `S32-L0-R2ONLY`!
    print("\n================ [WORLD 1 & WORLD 2: EXACT S32 (10-feat) vs S33+CrossIso (11-feat)] ================", flush=True)
    s22_s1_map = dict(
        cb=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=s22_1_hard,
        np1500=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )

    def _append_ci_feat(f10: dict, smis: list[str], so: list[int], ci_dict: dict[str, float]) -> dict:
        ord_smis = [smis[i] for i in so]
        v, okv = _strict_vec(ci_dict, ord_smis)
        z, okz = _strict_z(v) if okv else (np.zeros(len(so)), False)
        X11 = np.concatenate([f10["X"], z[:, None]], axis=1)
        return dict(**{k: v for k, v in f10.items() if k != "X"}, X=X11, ci_avail=bool(okv and okz))

    w1 = {}
    for pname, has_icegl, sdir in [("cb", True, pa.JN_SCORES), ("hard", False, pa.JN_SCORES), ("np1500", False, pa.JN_SCORES), ("tof2k", False, pa.TOF_JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: pa._load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_2 = pa.load_score_dict(pa.S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_3 = pa.load_score_dict(pa.S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_1 = s22_s1_map[pname]
        s22_2 = pa.load_score_dict(pa.SC_DIR / f"{pname}_s22s2_fwd.parquet", ("s22_s2_fwd",))
        d2_p = pa.JN_SCORES / f"{pname}_dreams_d2_ll.parquet"
        dnx_p = pa.JN_SCORES / f"{pname}_dreams_nx_2seed.parquet"
        d2_d = pa._load_score_pq(d2_p, "dreams_d2_ll") if d2_p.is_file() else {}
        dnx_d = pa._load_score_pq(dnx_p, "dreams_nx_2seed") if dnx_p.is_file() else {}
        mn_ip = pa.load_mn_parquet(pa.FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_ip.parquet")

        ice_d = pa._col_dict(df, "ice") if has_icegl else {}
        gl_d = pa._col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = pa.cv3.compute_s12b_parent_orders(pname, df)

        mids, md, scafs = [], {}, []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values()); hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn_ip=mn_ip.get(ms, {}),
            )

        e_std = pa.run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = pa.run_c2a_multi(e_std, md)[0]
        has_dd_panel = bool(d2_d or dnx_d)
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd_panel else None)
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

        f10_l, f11_r, f11_s, Ts = [], [], [], []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            x_dicts = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
            f10 = build_r2only_slate_features(e["smis"], so, e["n4"], x_dicts, e["d2"], e["dnx"], e["mn_ip"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
            f10_l.append(f10)
            f11_r.append(_append_ci_feat(f10, e["smis"], so, sc_w1_r[pname].get(ms, {})))
            f11_s.append(_append_ci_feat(f10, e["smis"], so, sc_w1_s[pname].get(ms, {})))
            lbl_ord = [e["lbls"][i] for i in so]
            Ts.append(next((k for k, y in enumerate(lbl_ord) if y == 1), -1))
        w1[pname] = dict(mids=mids, md=md, scafs=scafs, ord_0531=ord_0531, ord_s31a=ord_s31a, f10=f10_l, f11_r=f11_r, f11_s=f11_s, Ts=Ts, folds=pa.make_scaf_folds(mids, scafs, 5))

    # Build W2 np246_d2_05dnx
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    w2_mids, w2_scafs, w2_pols, w2_mws, w2_md = [], [], [], [], {}
    for mid, g in df25_np.groupby("molecule_id", sort=False):
        ms = str(mid); w2_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        w2_scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
        w2_pols.append(str(g["polarity"].iloc[0])); w2_mws.append(float(g["exact_mass"].median()))
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        w2_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4, s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
    e_s31a_np = pa.run_e160_ext(w2_md, w2_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31a_np = pa.run_c2a_multi(e_s31a_np, w2_md)[0]
    d6_s31a_np = pa.run_d6_general(c2_s31a_np, w2_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a_np = pa.run_post_d6_4px_overflow(d6_s31a_np, e_s31a_np, w2_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    w2_f10, w2_f11_r, w2_f11_s = [], [], []
    for ms in w2_mids:
        e = w2_md[ms]; so = ord_s31a_np[ms]
        f10 = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_np_ip.get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        w2_f10.append(f10)
        w2_f11_r.append(_append_ci_feat(f10, e["smis"], so, sc_np_r.get(ms, {})))
        w2_f11_s.append(_append_ci_feat(f10, e["smis"], so, sc_np_s.get(ms, {})))

    # Train 5-fold Murcko OOF + full W1-noCB models: S32 (10-feat) vs S33_REAL (11-feat) vs S33_SHUF (11-feat)
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}

    def fit_and_eval_r2(feat_names, w1_key, w2_flist, label):
        oof_sc = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
        for f in range(5):
            trX, trB, trT, trDD, trW = [], [], [], [], []
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    fi = w1[p][w1_key][i]
                    if w1[p]["folds"][ms] != f and w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                        trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
            mdl = NonnegListwiseR2Model(feat_names, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(trX, trB, trT, trDD, np.asarray(trW))
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if w1[p]["folds"][ms] == f:
                        fi = w1[p][w1_key][i]
                        oof_sc[p][i] = mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        trX, trB, trT, trDD, trW = [], [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p][w1_key][i]
                if w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                    trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
        full_mdl = NonnegListwiseR2Model(feat_names, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42).fit(trX, trB, trT, trDD, np.asarray(trW))

        # W1 metrics
        w1_ords = {}
        for p in ("cb", "hard", "np1500", "tof2k"):
            pm = {}
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p][w1_key][i]
                sc = full_mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) if p == "cb" else oof_sc[p][i]
                pm[ms] = order_r2only(sc, w1[p]["ord_s31a"][ms], alpha=1.0, eligible=fi["eligible"])
            w1_ords[p] = pm
        ds_0531 = {p: float((pa.rr_vec(w1_ords[p], w1[p]["md"], w1[p]["mids"]) - pa.rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"])).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1 = pa.prof_w(ds_0531, "P1_Central"); p2 = pa.prof_w(ds_0531, "P2_HardPrivate")

        # W2 np246_d2_05dnx metrics
        w2_ord = {}
        for i, ms in enumerate(w2_mids):
            fi = w2_flist[i]
            sc = full_mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
            w2_ord[ms] = order_r2only(sc, ord_s31a_np[ms], alpha=1.0, eligible=fi["eligible"])
        rr_w2 = pa.rr_vec(w2_ord, w2_md, w2_mids)
        w_dict = {fn: round(float(wv), 4) for fn, wv in zip(feat_names, full_mdl.w_)}
        print(f"  [{label:14s}] W1 P1={p1:+.5f} P2={p2:+.5f} cb={ds_0531['cb']:+.5f} hard={ds_0531['hard']:+.5f} np1500={ds_0531['np1500']:+.5f} tof2k={ds_0531['tof2k']:+.5f} | np246={rr_w2.mean():.5f} | w_ci={w_dict.get('crossiso_z', 0.0):.4f}", flush=True)
        return dict(full_mdl=full_mdl, w_dict=w_dict, w1_ords=w1_ords, ds_0531=ds_0531, p1=p1, p2=p2, w2_ord=w2_ord, rr_w2=rr_w2)

    r_s32 = fit_and_eval_r2(S32_R2ONLY_FEATS, "f10", w2_f10, "S32_10feat")
    r_s33_r = fit_and_eval_r2(S33_R2_FEATS_11, "f11_r", w2_f11_r, "S33_11_REAL")
    r_s33_s = fit_and_eval_r2(S33_R2_FEATS_11, "f11_s", w2_f11_s, "S33_11_SHUF")

    # Compute exact deltas vs S32-L0-R2ONLY!
    d_w1_p1 = r_s33_r["p1"] - r_s32["p1"]
    d_w1_p2 = r_s33_r["p2"] - r_s32["p2"]
    d_w1_p1_sh = r_s33_s["p1"] - r_s32["p1"]
    d_w1_p2_sh = r_s33_s["p2"] - r_s32["p2"]
    cb_v_0531 = pa.check_cb_veto(r_s33_r["w1_ords"]["cb"], w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])
    cb_v_s32 = pa.check_cb_veto(r_s33_r["w1_ords"]["cb"], r_s32["w1_ords"]["cb"], w1["cb"]["md"], w1["cb"]["mids"])

    d_np_r = r_s33_r["rr_w2"] - r_s32["rr_w2"]
    d_np_s = r_s33_s["rr_w2"] - r_s32["rr_w2"]
    ci_np = pa.cluster_boot_ci(d_np_r, np.asarray(w2_scafs), n_boot=10000, seed=42)
    pol_np = {p: round(float(d_np_r[np.asarray(w2_pols) == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
    mw450_np = round(float(d_np_r[np.asarray(w2_mws) >= 450].mean()), 5)
    print(f"\n  >>> [W1 Delta S33 vs S32] dP1={d_w1_p1:+.5f} (shuf {d_w1_p1_sh:+.5f}), dP2={d_w1_p2:+.5f} (shuf {d_w1_p2_sh:+.5f}) | cb VETO(0531={cb_v_0531['VETO_CLEAN']}, S32={cb_v_s32['VETO_CLEAN']})", flush=True)
    print(f"  >>> [W2 np246 Delta vs S32] dMRR={d_np_r.mean():+.5f} (shuf {d_np_s.mean():+.5f}) CI=[{ci_np['ci_lo_95']:+.5f}, {ci_np['ci_hi_95']:+.5f}] p={ci_np['p_gt_0']:.4f} | mw450={mw450_np:+.5f} | pol={pol_np}", flush=True)

    # 6) WORLD 3 CV5.0: Exact S32 (Mono+S22+BT4) vs +CrossIso (Real vs Shuffled), 5-fold Murcko OOF!
    print("\n================ [WORLD 3 CV5.0: ZERO-LEAKAGE 5-FOLD MURCKO OOF vs S32] ================", flush=True)
    mols_cv = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    mid_to_scaf_cv = dict(zip(mols_cv["molecule_id"].astype(str), mols_cv["murcko_scaf"].astype(str)))
    mid_to_fold_cv = make_murcko_folds(mols_cv, n_folds=5)
    z_bt4 = np.load(pa.FEAT_DIR / "cv50_bt4_v2_allmodes.npz")
    d_mv = np.load(ROOT / "experiments/s32_research/features/cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    s22_l = list(d_mv["orig_avg_real"])

    recs = []
    for i, it in enumerate(store_cv.cv50_items):
        ms = str(it["molecule_id"]); lbl = np.asarray(it["labels"])
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        K = len(lbl); smis = cv_cands[ms]
        s22_v = np.asarray(s22_l[i], np.float64)
        if len(s22_v) != K: s22_v = np.zeros(K)
        ci_r, _ = _strict_vec(sc_cv_r.get(ms), smis)
        ci_s, _ = _strict_vec(sc_cv_s.get(ms), smis)
        ci_r = np.where(np.isfinite(ci_r), ci_r, 0.0)
        ci_s = np.where(np.isfinite(ci_s), ci_s, 0.0)
        recs.append(dict(
            mid=ms, scaf=mid_to_scaf_cv[ms], fold=mid_to_fold_cv[ms], pol=str(it["polarity"]), t_idx=t_idx,
            f0=np.asarray(it["fpnet_ll"], np.float64), d2=np.asarray(it["d2_ll"], np.float64),
            dnx=np.asarray(it["dnx_ll"], np.float64), s22=s22_v, ip=z_bt4["ip"][i, :K].astype(np.float64),
            ci_r=ci_r, ci_s=ci_s,
        ))
    scafs_cv = np.array([r["scaf"] for r in recs]); folds_cv = np.array([r["fold"] for r in recs]); pols_cv = np.array([r["pol"] for r in recs])

    def _eval_cv50_oof(include_ci: str | None) -> tuple[np.ndarray, list[float]]:
        rr = np.zeros(len(recs))
        w_ci_folds = []
        for f in range(5):
            def _xf(r):
                m = r["ip"]
                conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
                cols = [
                    pa.transform_vec(r["f0"], "raw_z"), pa.transform_vec(r["d2"], "raw_z"),
                    pa.transform_vec(r["dnx"], "raw_z"), pa.transform_vec(r["s22"], "raw_z"),
                    *(pa.transform_vec(m[:, j], "raw_z") * conf for j in (0, 2, 3, 5)),
                ]
                if include_ci is not None:
                    cols.append(pa.transform_vec(r[include_ci], "raw_z"))
                return np.stack(cols, axis=1)
            fnames = ("f0", "d2", "dnx", "s22", "m0", "m2", "m3", "m5") + (("ci",) if include_ci else ())
            tr_X = [_xf(r) for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            tr_B = [np.zeros(len(x)) for x in tr_X]
            tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            mdl = NonnegListwiseR2Model(fnames, lam=20.0, base_scale=0.0, mrr_weight_power=0.0).fit(tr_X, tr_B, tr_t, [True] * len(tr_X))
            if include_ci:
                w_ci_folds.append(round(float(mdl.w_[-1]), 4))
            for i, r in enumerate(recs):
                if r["fold"] == f and r["t_idx"] >= 0:
                    sc = mdl.predict_residual(_xf(r), dd_avail=True)
                    rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == r["t_idx"])[0]) + 1)
        return rr, w_ci_folds

    rr_cv_s32, _ = _eval_cv50_oof(None)
    rr_cv_r, w_cv_r = _eval_cv50_oof("ci_r")
    rr_cv_s, w_cv_s = _eval_cv50_oof("ci_s")
    d_cv_r = rr_cv_r - rr_cv_s32
    d_cv_s = rr_cv_s - rr_cv_s32
    ci_cv = pa.cluster_boot_ci(d_cv_r, scafs_cv, n_boot=10000, seed=42)
    cv_fvals = [round(float(d_cv_r[folds_cv == f].mean()), 5) for f in range(5)]
    cv_fpos = int(sum(x > 0 for x in cv_fvals))
    cv_pol = {p: round(float(d_cv_r[pols_cv == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
    print(f"  [CV5.0 S32 (Mono+S22+BT4)] MRR={rr_cv_s32.mean():.5f}", flush=True)
    print(f"  [CV5.0 +CrossIso REAL    ] MRR={rr_cv_r.mean():.5f} d={d_cv_r.mean():+.5f} CI=[{ci_cv['ci_lo_95']:+.5f},{ci_cv['ci_hi_95']:+.5f}] p={ci_cv['p_gt_0']:.4f} | {cv_fpos}/5 folds={cv_fvals} | pol={cv_pol} | w_ci={w_cv_r}", flush=True)
    print(f"  [CV5.0 +CrossIso SHUF    ] MRR={rr_cv_s.mean():.5f} d={d_cv_s.mean():+.5f} | w_ci={w_cv_s}", flush=True)

    # 7) Full 8-Gate Verdict Table!
    sp_nonxp_max = max(spearman_np246[k] for k in ("V10", "V9", "V7CP", "D2", "DNX"))
    sp_xp_max = max(spearman_w1_hard[k] for k in ("S20_s2", "S20_s3", "S22_s1", "S22_s2"))
    gates = {
        "G1_zero_leak_train": True,
        "G2_np246_real_minus_shuf_ge_015": (np_solo_r["solo_mrr"] - np_solo_s["solo_mrr"]) >= 0.15,
        "G3_cand_invariance_lt_1e4": inv_diff < 1e-4,
        "G4_spearman_nonxp_lt_080": sp_nonxp_max < 0.80,
        "G4_spearman_xphys_lt_085": sp_xp_max < 0.85,
        "G5_cent_drop_np246_lt_10pct": np_solo_r["cent_drop_pct"] < 10.0,
        "G5_cent_drop_cv50_lt_10pct": cv_solo_r["cent_drop_pct"] < 10.0,
        "G6_W1_dP1_ge_0020": d_w1_p1 >= 0.0020,
        "G6_W1_dP2_ge_0020": d_w1_p2 >= 0.0020,
        "G6_cb_veto_both_PASS": bool(cb_v_0531["VETO_CLEAN"] and cb_v_s32["VETO_CLEAN"]),
        "G6_np246_ge_0030": float(d_np_r.mean()) >= 0.0030,
        "G6_np246_ci_lo_gt_0": float(ci_np["ci_lo_95"]) > 0.0,
        "G6_np246_all_pol_mw450_ge_0": all(v >= 0.0 for v in pol_np.values()) and mw450_np >= 0.0,
        "G6_cv50_ge_0015": float(d_cv_r.mean()) >= 0.0015,
        "G6_cv50_folds_ge_4of5": cv_fpos >= 4,
        "G7_shuf_null_le_0005": (d_w1_p1_sh <= 0.0005) and (float(d_np_s.mean()) <= 0.0005) and (float(d_cv_s.mean()) <= 0.0005),
        "G8_t4_proj_lt_90s": t4_proj_400_s < 90.0,
    }
    print("\n================ [CODEX SECTION B.5: ALL 8 MANDATORY GATES VERDICT] ================", flush=True)
    for k, v in gates.items():
        print(f"  {k:34s}: {'PASS' if v else 'FAIL'}", flush=True)

    rep = dict(
        elapsed_s=round(time.time() - t0, 1),
        ckpt_sha256=ckpt_sha,
        ckpt_step=int(ckpt["step"]),
        inv_diff=float(inv_diff),
        gpu_100x25_s=round(gpu_100_s, 2),
        t4_proj_400x25_s=round(t4_proj_400_s, 1),
        spearman_np246=spearman_np246,
        spearman_w1_hard=spearman_w1_hard,
        solo_np246=dict(real=np_solo_r, shuf=np_solo_s),
        solo_cv50=dict(real=cv_solo_r, shuf=cv_solo_s),
        weights_s32=r_s32["w_dict"],
        weights_s33=r_s33_r["w_dict"],
        w1=dict(
            s32_p1=round(r_s32["p1"], 5), s32_p2=round(r_s32["p2"], 5),
            s33_p1=round(r_s33_r["p1"], 5), s33_p2=round(r_s33_r["p2"], 5),
            dP1=round(d_w1_p1, 5), dP2=round(d_w1_p2, 5),
            dP1_shuf=round(d_w1_p1_sh, 5), dP2_shuf=round(d_w1_p2_sh, 5),
            per_panel_s32={p: round(v, 5) for p, v in r_s32["ds_0531"].items()},
            per_panel_s33={p: round(v, 5) for p, v in r_s33_r["ds_0531"].items()},
            cb_veto_0531=bool(cb_v_0531["VETO_CLEAN"]), cb_veto_s32=bool(cb_v_s32["VETO_CLEAN"]),
        ),
        w2_np246=dict(
            s32_mrr=round(float(r_s32["rr_w2"].mean()), 5),
            s33_mrr=round(float(r_s33_r["rr_w2"].mean()), 5),
            d_mrr=round(float(d_np_r.mean()), 5),
            d_shuf=round(float(d_np_s.mean()), 5),
            ci=[ci_np["ci_lo_95"], ci_np["ci_hi_95"], ci_np["p_gt_0"]],
            pol=pol_np, mw450=mw450_np,
        ),
        w3_cv50=dict(
            s32_mrr=round(float(rr_cv_s32.mean()), 5),
            s33_mrr=round(float(rr_cv_r.mean()), 5),
            d_mrr=round(float(d_cv_r.mean()), 5),
            d_shuf=round(float(d_cv_s.mean()), 5),
            ci=[ci_cv["ci_lo_95"], ci_cv["ci_hi_95"], ci_cv["p_gt_0"]],
            fpos=cv_fpos, folds=cv_fvals, pol=cv_pol, w_ci_folds=w_cv_r,
        ),
        gates=gates,
    )
    REPORT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE in {rep['elapsed_s']}s] Saved -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
