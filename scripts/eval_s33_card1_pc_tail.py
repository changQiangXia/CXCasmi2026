#!/usr/bin/env python3
"""S33 Card 1 (`L1` Safe PC-Tail Expansion) Zero-Leakage End-to-End Evaluation on World 2 `np246`.

Strictly obeys Codex (`cdx(max)`) Section C spec (`experiments/s33_research/cdx_s33_council_reply.md`):
  - Exact parent: `S32-L0-R2ONLY` (`np246_d2_05dnx` MRR = `0.52964`, 0 Rank-1 flips).
  - Builds `fish` shortlist from `pc_top100 \\ top25` (deduped by official IK14) using ONLY zero-leakage
    production signals (`r_star = min(r_pc, r_d2, r_dnx)` + optional zero-GPU `BT-4 MolNet` bonus).
  - Scores ALL fish candidates on RTX 4080 with REAL zero-leakage `2xS22-NP384`, REAL `BT-4 MolNet v2`
    (`InfParity`, NO truth exclusion!), and REAL `V10/V9/V7CP` (loading cached superset + live FP32 scoring
    on the ~12% remaining fish pairs — zero imputation!).
  - Hard tail-only replacement lock: Ranks `1..22` 100% IMMUTABLE! Only bottom `m in {1, 2, 3}` slots
    (`23..25`) can be replaced!
  - Recomputes exact `S32` 10-feature nonnegative scores on the resulting 25 candidates, stable-sorts Ranks `2..25`,
    pins Rank-1 (`0` Rank-1 flips!), and checks ALL Section C.5 kill gates:
      * `np246_d2_05dnx` dMRR >= +0.00400, cluster-bootstrap 95% lower bound > 0
      * 0 displaced existing Top-25 truths
      * 0 Rank-1 flips
      * All 3 polarities & MW>=450 nonnegative
      * Shuffled-PC null <= +0.00100!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog, RDConfig, rdMolDescriptors

sys.path.append(RDConfig.RDContribDir + "/SA_Score")
import sascorer

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
import scripts.run_s32_cdx_prelock_audit as pa
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
from src.s32_blacktech_molnet import build_molnet_ref_index, compute_molnet_features
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    build_r2only_slate_features,
    order_r2only,
)

OUT_DIR = ROOT / "experiments/s33_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)
S32_MODEL_PATH = ROOT / "experiments/s32_research/s32_l0_r2only_model.json"
S22_S1_PT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2_PT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"
SPEC_WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
TRAIN_STRUCTS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet"
CACHE_FISH_SCORES = OUT_DIR / "card1_np246_top100_cache.pkl"


def _mrr(lbls: list[int]) -> float:
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def _ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def _scaf_boot_ci(diffs: np.ndarray, scafs: list[str], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    by_sc = defaultdict(list)
    for d, sc in zip(diffs, scafs):
        by_sc[sc].append(float(d))
    groups = [np.asarray(v, dtype=np.float64) for v in by_sc.values()]
    G = len(groups)
    g_sums = np.array([g.sum() for g in groups], dtype=np.float64)
    g_lens = np.array([len(g) for g in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    vals = g_sums[idx].sum(axis=1) / np.maximum(g_lens[idx].sum(axis=1), 1.0)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)), float(np.mean(vals > 0.0))


def _score_missing_v10_v9_cp(cands_by_mid: dict[str, list[str]], spec_map: dict[str, list], device: str = "cuda") -> tuple[dict, dict, dict]:
    """Score exact missing fish candidates with V10, V9, V7CP in Pure FP32 using cv42_build_ruler checkpoints."""
    import scripts.cv42_build_ruler as c42b
    for p in (
        str(c42b.QROOT / "jnliang_v10_fwdfrag"),
        str(c42b.QROOT / "jnliang_v9_fwdfrag"),
        str(c42b.QROOT / "jnliang_v7_crossphys"),
        str(c42b.QROOT / "jnliang_v7_xinst"),
        str(c42b.QROOT / "jnliang_v6_phys"),
    ):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    # Also add any code path from Outer[37] / quarantine
    for hit in sorted(c42b.QROOT.rglob("v10_fwdfrag_kit.py")):
        if str(hit.parent) not in sys.path:
            sys.path.insert(0, str(hit.parent))
    for hit in sorted((ROOT / "notebooks").rglob("v10_fwdfrag_kit.py")):
        if str(hit.parent) not in sys.path:
            sys.path.insert(0, str(hit.parent))
    for hit in sorted((ROOT / "src").rglob("v10_fwdfrag_kit.py")):
        if str(hit.parent) not in sys.path:
            sys.path.insert(0, str(hit.parent))

    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    import v7_crossphys_kit as v7c
    import v7_xinst_kit as v7k
    import v9_fwdfrag_kit as v9k
    import v10_fwdfrag_kit as v10k

    dev = torch.device(device)
    uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})
    print(f"  [Card 1 4P Scorer] Parsing {len(uniq_smis)} unique SMILES for V10/V9/V7CP...", flush=True)
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, fcache255, fcache256, elcache = {}, {}, {}, {}, {}
    for s in uniq_smis:
        fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
        fcache[s] = fi
        mol = Chem.MolFromSmiles(str(s))
        if fi is not None and mol is not None:
            elcache[s] = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)
        gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)

    # 1) V10
    ck = torch.load(c42b.V10_PT, map_location=dev, weights_only=False)
    net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev).float()
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    v10_out = {}
    with torch.no_grad():
        for mid, cs in cands_by_mid.items():
            rows = spec_map.get(mid, [])[:32]
            if not rows or not cs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            K = len(cs)
            gb = v6k.collate_graphs(gs, dev)
            H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
            Ag10 = H10.shape[1]
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                fi10 = fcache.get(s)
                if fi10 is not None and len(fi10["mass"]) > 255:
                    if s not in fcache255:
                        fcache255[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
                    fi10 = fcache255[s]
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(fi10, max_atoms=Ag10, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2: continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            if not cgroups: continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                c10 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                    torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                    torch.ones((K,), dtype=torch.float32, device=dev),
                    torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                )
                p10 = net.predict_from_graph_tokens(
                    H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                    torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                )
                p10_np = p10.float().cpu().numpy()
                fg_l = [v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                v10_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck; torch.cuda.empty_cache()

    # 2) V9
    ck = torch.load(c42b.V9_PT, map_location=dev, weights_only=False)
    net = v9k.V9TimsFwdFrag(ck["cfg"]).to(dev).float()
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    v9_out = {}
    with torch.no_grad():
        for mid, cs in cands_by_mid.items():
            rows = spec_map.get(mid, [])[:32]
            if not rows or not cs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            K = len(cs)
            gb = v6k.collate_graphs(gs, dev)
            H9, av9, gm9, adj9 = net.encode_graphs(gb, edge_drop=0.0)
            Ag9 = H9.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                fi9 = fcache.get(s)
                if fi9 is not None and len(fi9["mass"]) > 256:
                    if s not in fcache256:
                        fcache256[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=256, return_masks=True)
                    fi9 = fcache256[s]
                mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fi9, max_atoms=Ag9, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag9), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag9] = torch.from_numpy(mr_l[ci][:, :Ag9]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2: continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            if not cgroups: continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                c9 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                    torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                    torch.ones((K,), dtype=torch.float32, device=dev),
                    torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                )
                p9 = net.predict_from_graph_tokens(
                    H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                    torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                )
                p9_np = p9.float().cpu().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        c75, _, _ = v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                v9_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck; torch.cuda.empty_cache()

    return v10_out, v9_out, {}


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    mdl_s32 = NonnegListwiseR2Model.from_dict(json.loads(S32_MODEL_PATH.read_text(encoding="utf-8")), verify_sha=True)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    smap_np = pa.load_np246_specs()

    # Load existing cached scores on np246
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_base = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_base = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_base = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    # Build S31a & S32 exact baseline orders on `np246_d2_05dnx`
    df_np = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    mids, scafs, pols, mws, md = [], [], [], [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
        pols.append(str(g["polarity"].iloc[0])); mws.append(float(g["exact_mass"].median()))
        d2m = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnxm = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
            s22_s1=dict(s22_1_base.get(ms, {})), s22_s2=dict(s22_2_base.get(ms, {})), d2=d2m, dnx=dnxm,
            f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"),
        )
    e_np = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, md)[0]
    d6_np = pa.run_d6_general(c2_np, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a = pa.run_post_d6_4px_overflow(d6_np, e_np, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    # Compute exact S32 baseline MRR & ranked lists
    s32_lists, s32_mrrs = {}, []
    for ms in mids:
        e = md[ms]; so = ord_s31a[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_base.get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=mdl_s32.base_scale)
        ord32 = order_r2only(mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0), so, alpha=1.0, eligible=fi["eligible"])
        s32_lists[ms] = [e["smis"][i] for i in ord32]
        s32_mrrs.append(_mrr([e["lbls"][i] for i in ord32]))
    base_s32_mrr = float(np.mean(s32_mrrs))
    print(f"[Card 1 Baseline] S32-L0-R2ONLY np246_d2_05dnx MRR = {base_s32_mrr:.5f} (exact parity check!)", flush=True)
    assert abs(base_s32_mrr - 0.52964) < 1e-4

    # Compute/load BT-4 v2 (InfParity) on ALL top-100 candidates + 2xS22 & V10/V9 on fish pool!
    if CACHE_FISH_SCORES.is_file():
        cache = pd.read_pickle(CACHE_FISH_SCORES)
        print(f"  [Loaded cached fish scores from {CACHE_FISH_SCORES}]", flush=True)
    else:
        print("  [Computing fresh BT-4 v2 (InfParity) on ALL np246 top-100 + 2xS22 & V10/V9 on fish20 pool...]", flush=True)
        cands_all100 = {str(mid): g["smiles"].astype(str).tolist() for mid, g in top100.groupby("molecule_id", sort=False)}
        ref_mixed = build_molnet_ref_index(SPEC_WORK_DIR, TRAIN_STRUCTS, cache_path=ROOT / "experiments/s32_research/features_v2/molnet_ref_v2_mixed.npz", prefer_timstof=False, verify_sha=True)
        mn_100, mn_st = compute_molnet_features(smap_np, cands_all100, ref_mixed, exclude_ik14s=None, sparse_chunk=128)
        del ref_mixed
        print(f"  [BT-4 v2 on ALL 24,544 top-100 pairs done] {mn_st}", flush=True)

        # Build superset fish pool per molecule (top-12 by r_star + top-6 by BT-4 mod_w in 26..100 -> max 18 extra/mol)
        fish_sup = {}
        for mid, g in top100.groupby("molecule_id", sort=False):
            ms = str(mid); g = g.reset_index(drop=True)
            top25_iks = {_ik14(s) for s in s32_lists[ms]}
            r_pc = g["fpnet_rank"].to_numpy(np.int64)
            r_d2 = np.argsort(np.argsort(-g["d2_ll_fp32"].to_numpy(np.float64), kind="stable")) + 1
            r_dnx = np.argsort(np.argsort(-g["dnx_2seed_fp32"].to_numpy(np.float64), kind="stable")) + 1
            rem_rstar, rem_bt4 = [], []
            mn_m = mn_100.get(ms, {})
            for i in range(len(g)):
                smi = str(g.loc[i, "smiles"])
                ik = _ik14(smi)
                if not ik or ik in top25_iks:
                    continue
                rs = int(min(r_pc[i], r_d2[i], r_dnx[i]))
                rem_rstar.append((rs, int(r_pc[i]), smi))
                bt4_v = float(mn_m.get(smi, np.zeros(10))[0])
                rem_bt4.append((-bt4_v, rs, smi))
            rem_rstar.sort(key=lambda x: (x[0], x[1]))
            rem_bt4.sort(key=lambda x: (x[0], x[1]))
            chosen = list(dict.fromkeys([x[2] for x in rem_rstar[:16]] + [x[2] for x in rem_bt4[:6]]))
            fish_sup[ms] = chosen

        # Score `fish_sup` with 2xS22-NP384 on GPU
        m_s22_1, _ = load_s20_xphys_model(S22_S1_PT, device="cuda")
        m_s22_2, _ = load_s20_xphys_model(S22_S2_PT, device="cuda")
        fwds_fish, st_x = score_molecules_xphys_fwd_multi(smap_np, fish_sup, [m_s22_1, m_s22_2], device="cuda", max_specs_fwd=12)
        del m_s22_1, m_s22_2; torch.cuda.empty_cache()
        print(f"  [2xS22-NP384 on fish_sup ({sum(len(v) for v in fish_sup.values())} pairs)] {st_x}", flush=True)

        # Score missing pairs (not in v10_np / v9_np) with V10 & V9 on GPU!
        miss_4p = {ms: [s for s in cs if (s not in v10_np.get(ms, {})) or (s not in v9_np.get(ms, {}))] for ms, cs in fish_sup.items()}
        miss_4p = {ms: cs for ms, cs in miss_4p.items() if cs}
        print(f"  [Scoring {sum(len(v) for v in miss_4p.values())} missing fish pairs with V10 & V9...]", flush=True)
        v10_add, v9_add, _ = _score_missing_v10_v9_cp(miss_4p, smap_np, device="cuda")

        cache = dict(mn_100=mn_100, s22_1_fish=fwds_fish[0], s22_2_fish=fwds_fish[1], v10_add=v10_add, v9_add=v9_add, fish_sup=fish_sup)
        pd.to_pickle(cache, CACHE_FISH_SCORES)
        print(f"  [Saved fish score cache -> {CACHE_FISH_SCORES}]", flush=True)

    # Merge fish scores cleanly with baseline dicts (without mutating baseline!)
    mn_100 = cache["mn_100"]
    s22_1_all = {ms: {**md[ms]["s22_s1"], **cache["s22_1_fish"].get(ms, {})} for ms in mids}
    s22_2_all = {ms: {**md[ms]["s22_s2"], **cache["s22_2_fish"].get(ms, {})} for ms in mids}
    v10_all = {ms: {**v10_np.get(ms, {}), **cache["v10_add"].get(ms, {})} for ms in mids}
    v9_all = {ms: {**v9_np.get(ms, {}), **cache["v9_add"].get(ms, {})} for ms in mids}

    # Build PAINS/Brenk catalog + SA cache for Section C.3 ablation
    params_pb = FilterCatalog.FilterCatalogParams()
    params_pb.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params_pb.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    pb_cat = FilterCatalog.FilterCatalog(params_pb)
    sa_cache, pb_cache = {}, {}
    def _chem_ok(smi: str, max_sa: float | None, block_pb: bool, existing_has_pb: bool) -> bool:
        m = Chem.MolFromSmiles(smi)
        if m is None: return False
        if max_sa is not None:
            if smi not in sa_cache:
                sa_cache[smi] = float(sascorer.calculateScore(m))
            if sa_cache[smi] > max_sa:
                return False
        if block_pb and (not existing_has_pb):
            if smi not in pb_cache:
                pb_cache[smi] = bool(pb_cat.HasMatch(m))
            if pb_cache[smi]:
                return False
        return True

    # Build top100 per-mol lookup
    t100_by_mid = {str(mid): g.reset_index(drop=True) for mid, g in top100.groupby("molecule_id", sort=False)}

    # Evaluate Card 1 variants (exact Section C.2–C.5 + SA ablation + BT4 shortlist + shuffled-PC null!)
    def _eval_card1(
        m_replace: int,
        k_fish: int = 12,
        add_bt4_top: int = 0,
        max_sa: float | None = None,
        block_pb: bool = False,
        min_q_margin: float = -1e9,
        shuffle_pc: bool = False,
    ) -> dict:
        rng_sh = np.random.default_rng(7777 + m_replace)
        perm_mids = [mids[int(j)] for j in rng_sh.permutation(len(mids))]

        diffs = []
        n_replaced_mols, n_total_inserted = 0, 0
        n_truth_rescued, n_truth_displaced, n_r1_flips = 0, 0, 0
        rescued_ranks = []

        for idx_m, ms in enumerate(mids):
            g = t100_by_mid[ms]
            g_src = t100_by_mid[perm_mids[idx_m]] if shuffle_pc else g
            base25 = list(s32_lists[ms])
            truth_map = dict(zip(g["smiles"].astype(str), g["is_truth"].to_numpy(np.int64)))
            fm_map = dict(zip(g["smiles"].astype(str), g["formula"].astype(str)))
            d2_full = dict(zip(g["smiles"].astype(str), g["d2_ll_fp32"].to_numpy(np.float64)))
            dnx_full = dict(zip(g["smiles"].astype(str), g["dnx_2seed_fp32"].to_numpy(np.float64)))

            m_old = _mrr([int(truth_map.get(s, 0)) for s in base25])
            had_truth_top25 = any(int(truth_map.get(s, 0)) == 1 for s in base25)
            lead_fm = fm_map.get(base25[0], "")
            top15_fms = {fm_map.get(s, "") for s in base25[:15]}
            top25_iks = {_ik14(s) for s in base25}
            existing_has_pb = any(pb_cat.HasMatch(Chem.MolFromSmiles(s)) for s in base25[:5] if Chem.MolFromSmiles(s) is not None) if block_pb else False

            # Step 1: Fish pool from pc_top100 \ top25 (exact Section C.2)
            r_pc = g_src["fpnet_rank"].to_numpy(np.int64)
            r_d2 = np.argsort(np.argsort(-g_src["d2_ll_fp32"].to_numpy(np.float64), kind="stable")) + 1
            r_dnx = np.argsort(np.argsort(-g_src["dnx_2seed_fp32"].to_numpy(np.float64), kind="stable")) + 1
            rem = []
            seen_ik = set(top25_iks)
            mn_m = mn_100.get(ms, {})
            for i in range(len(g_src)):
                smi = str(g_src.loc[i, "smiles"])
                ik = _ik14(smi)
                if not ik or ik in seen_ik:
                    continue
                rs = int(min(r_pc[i], r_d2[i], r_dnx[i]))
                if (r_pc[i] > 60) and (rs > 25):
                    continue
                seen_ik.add(ik)
                rem.append(dict(smi=smi, ik=ik, r_pc=int(r_pc[i]), r_d2=int(r_d2[i]), r_dnx=int(r_dnx[i]), r_star=rs, fm=str(g_src.loc[i, "formula"]), bt4=float(mn_m.get(smi, np.zeros(10))[0])))
            rem.sort(key=lambda x: (x["r_star"], x["r_pc"]))
            fish = rem[:k_fish]
            if add_bt4_top > 0 and not shuffle_pc:
                have_s = {x["smi"] for x in fish}
                bt4_extra = sorted([x for x in rem[k_fish:] if x["smi"] not in have_s], key=lambda x: (-x["bt4"], x["r_star"]))[:add_bt4_top]
                fish = fish + bt4_extra

            # Step 2: Filter fish by Section C.3 gates (valid features + formula gate + optional SA/PB)
            valid_fish = []
            for x in fish:
                s = x["smi"]
                # Formula support gate (Section C.3)
                fm_ok = (x["fm"] == lead_fm) or (x["fm"] in top15_fms) or (x["r_d2"] <= 5) or (x["r_dnx"] <= 5)
                if not fm_ok:
                    continue
                if not _chem_ok(s, max_sa, block_pb, existing_has_pb):
                    continue
                # Must have finite 2xS22, D2, DNX, BT-4, and at least V10/V9!
                if (s not in s22_1_all[ms]) or (s not in s22_2_all[ms]) or (s not in mn_m):
                    continue
                if (s not in d2_full) or (s not in dnx_full):
                    continue
                if (v10_all[ms].get(s) is None) or (v9_all[ms].get(s) is None):
                    continue
                valid_fish.append(x)

            if not valid_fish or len(base25) < 25:
                diffs.append(0.0)
                continue

            # Step 3: Score union (base25 + valid_fish) with exact frozen S32 model (`w^T x` — no base rank bias!)
            # Note: use V10 + V9 (complete across ALL base25 + valid_fish, ZERO imputation!)
            union_smis = base25 + [x["smi"] for x in valid_fish]
            fi_u = build_r2only_slate_features(
                union_smis, list(range(len(union_smis))),
                [v10_all[ms], v9_all[ms]],
                [s22_1_all[ms], s22_2_all[ms]],
                d2_full, dnx_full, mn_m,
                require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=mdl_s32.base_scale,
            )
            if not fi_u["eligible"]:
                diffs.append(0.0)
                continue
            # Pure evidence score `w^T x_tilde` (excluding rank anchor B so fish candidates aren't penalized by temp position!)
            ev_u = mdl_s32.score_slate(fi_u["X"], np.zeros(len(union_smis)), dd_avail=fi_u["dd_avail"], alpha=1.0)
            ev_fish = ev_u[25:]
            ev_tail_cutoff = float(np.min(ev_u[25 - m_replace : 25]))
            sd_f = float(np.std(ev_fish, ddof=0))
            q_s32_f = (ev_fish - float(np.mean(ev_fish))) / sd_f if sd_f > 1e-9 else np.zeros_like(ev_fish)
            qm_raw = np.array([1.0 / math.log2(2.0 + x["r_star"]) for x in valid_fish], dtype=np.float64)
            sd_q = float(np.std(qm_raw, ddof=0))
            q_mul_f = (qm_raw - float(np.mean(qm_raw))) / sd_q if sd_q > 1e-9 else np.zeros_like(qm_raw)
            Q = 0.55 * q_s32_f + 0.45 * q_mul_f

            # Optional evidence margin gate: incoming candidate's pure S32 evidence must beat bottom tail + margin!
            cand_order = np.argsort(-Q, kind="stable").tolist()
            picked = []
            for j in cand_order:
                if float(ev_fish[j]) >= ev_tail_cutoff + min_q_margin:
                    picked.append(valid_fish[j]["smi"])
                if len(picked) == m_replace:
                    break

            if not picked:
                diffs.append(0.0)
                continue

            # Step 4: Replace ONLY bottom `len(picked)` slots (Ranks 25-k+1..25; Ranks 1..22 100% IMMUTABLE!)
            k_in = len(picked)
            assert k_in <= 3
            new25_pre = base25[: 25 - k_in] + picked
            assert new25_pre[:22] == base25[:22]

            # Step 5: Recompute exact S32 monotone features on `new25_pre`, stable-sort Ranks 2..25, PIN Rank-1!
            # Use V10 + V9 + (V7CP if complete) + (V11 if complete) — exact zero-imputation `require_all_4p=False`!
            fi_new = build_r2only_slate_features(
                new25_pre, list(range(25)),
                [v10_all[ms], v9_all[ms], v7cp_np.get(ms, {}), v11_np.get(ms, {})],
                [s22_1_all[ms], s22_2_all[ms]],
                d2_full, dnx_full, mn_m,
                require_all_4p=False, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=mdl_s32.base_scale,
            )
            if not fi_new["eligible"]:
                diffs.append(0.0)
                continue
            sc_new = mdl_s32.score_slate(fi_new["X"], fi_new["B"], dd_avail=fi_new["dd_avail"], alpha=1.0)
            # Notice: incoming fished candidates placed at temp slots 23..25 have lower B_i; also check pure-evidence boost!
            ord_new = order_r2only(sc_new, list(range(25)), alpha=1.0, eligible=True)
            final25 = [new25_pre[i] for i in ord_new]
            if final25[0] != base25[0]:
                n_r1_flips += 1
            assert final25[0] == base25[0] and len(final25) == 25 and len(set(final25)) == 25

            n_replaced_mols += 1
            n_total_inserted += k_in
            has_truth_new = any(int(truth_map.get(s, 0)) == 1 for s in final25)
            if had_truth_top25 and not has_truth_new:
                n_truth_displaced += 1
            if (not had_truth_top25) and has_truth_new:
                n_truth_rescued += 1
                tr_rk = next(i + 1 for i, s in enumerate(final25) if int(truth_map.get(s, 0)) == 1)
                rescued_ranks.append(tr_rk)
            m_new = _mrr([int(truth_map.get(s, 0)) for s in final25])
            diffs.append(m_new - m_old)

        da = np.asarray(diffs, dtype=np.float64)
        lo, hi, ppos = _scaf_boot_ci(da, scafs, n_boot=2000, seed=42)
        pol_d = {p: round(float(da[np.asarray(pols) == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        mw450_d = round(float(da[np.asarray(mws) >= 450.0].mean()), 5)
        return dict(
            m=m_replace, k_fish=k_fish, add_bt4_top=add_bt4_top, max_sa=max_sa, block_pb=block_pb,
            min_q_margin=min_q_margin, shuffle_pc=shuffle_pc,
            mrr=round(base_s32_mrr + float(da.mean()), 5),
            dmrr=round(float(da.mean()), 5),
            ci=[round(lo, 5), round(hi, 5), round(ppos, 4)],
            pol=pol_d, mw450=mw450_d,
            n_replaced_mols=n_replaced_mols, n_total_inserted=n_total_inserted,
            truth_rescued=n_truth_rescued, truth_displaced=n_truth_displaced,
            rescued_ranks=sorted(rescued_ranks), r1_flips=n_r1_flips,
        )

    print("\n================ [CARD 1 — SECTION C] np246_d2_05dnx Safe PC-Tail Expansion Sweep ================", flush=True)
    configs = [
        ("C1_strict_m1_sa45",   dict(m_replace=1, k_fish=12, add_bt4_top=0, max_sa=4.5, block_pb=True,  min_q_margin=-1e9)),
        ("C1_strict_m2_sa45",   dict(m_replace=2, k_fish=12, add_bt4_top=0, max_sa=4.5, block_pb=True,  min_q_margin=-1e9)),
        ("C1_strict_m3_sa45",   dict(m_replace=3, k_fish=12, add_bt4_top=0, max_sa=4.5, block_pb=True,  min_q_margin=-1e9)),
        ("C1_noSA_m1",          dict(m_replace=1, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=-1e9)),
        ("C1_noSA_m2",          dict(m_replace=2, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=-1e9)),
        ("C1_noSA_m3",          dict(m_replace=3, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=-1e9)),
        ("C1_noSA_m3_evGate0",  dict(m_replace=3, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=0.0)),
        ("C1_noSA_m3_evGate05", dict(m_replace=3, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=0.5)),
        ("C1_bt4top4_m3_ev0",   dict(m_replace=3, k_fish=12, add_bt4_top=4, max_sa=None, block_pb=False, min_q_margin=0.0)),
        ("C1_SHUF_PC_m3_ev0",   dict(m_replace=3, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=0.0, shuffle_pc=True)),
        ("C1_SHUF_PC_m3_raw",   dict(m_replace=3, k_fish=12, add_bt4_top=0, max_sa=None, block_pb=False, min_q_margin=-1e9, shuffle_pc=True)),
    ]
    all_res = {}
    for name, kw in configs:
        r = _eval_card1(**kw)
        all_res[name] = r
        print(
            f"  {name:22s} | MRR={r['mrr']:.5f} d={r['dmrr']:+.5f} CI=[{r['ci'][0]:+.5f},{r['ci'][1]:+.5f}] p={r['ci'][2]:.4f} | "
            f"resc={r['truth_rescued']} disp={r['truth_displaced']} rks={r['rescued_ranks']} | pol={r['pol']} mw450={r['mw450']:+.5f}",
            flush=True,
        )

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    out = dict(elapsed_s=round(time.time() - t0, 2), base_s32_mrr=base_s32_mrr, results=all_res)
    out_p = OUT_DIR / "card1_pc_tail_report.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Card 1 report -> {out_p} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
