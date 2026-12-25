#!/usr/bin/env python3
"""Score all 8 Zero-Leakage Production Models on S37 P0 Ruler (`experiments/s37_p0_ruler/`):
  1. ICEBERG 2.1 (exact e160 positive [M+H]+/[M+Na]+ policy)
  2. GLACIER     (exact e160 H1N1 policy)
  3. V10_CV      (jnliang best_validation_v10_fwdfrag.pt)
  4. V9_CV       (jnliang best_validation_v9_fwdfrag.pt)
  5. V7CP_CV     (jnliang best_validation_crossphys.pt)
  6. V11_CV      (jnliang best_validation_v11_isomercross.pt)
  7. S35-V12-XL  (experiments/s35_v12_xl_clean_s42/final_v12_ema.pt)
  8. S36-V14-D3  (experiments/s36_v14_depth3_28ch_clean_s42/final_v14_ema.pt)

Each model is cached independently to `experiments/s37_p0_ruler/scores/<name>.parquet`
so the pipeline is 100% resumable. Merges all 8 into `p0_all8_scores.parquet`.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
QROOT = ROOT / "data/quarantine_dec7"
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
ICE_PKG = DS_ROOT / "ahmedberatozer-casmi26-iceberg"
GL_PKG = DS_ROOT / "ahmedberatozer-casmi26-glacier"
JN_CODE = ROOT / "experiments/public_intel_1209/datasets/jnliang_train"

for p in (str(ROOT), str(ROOT / "scripts"), str(JN_CODE), str(ICE_PKG), str(GL_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

V10_PT = QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt"
V9_PT = QROOT / "jnliang_v9_fwdfrag/best_validation_v9_fwdfrag.pt"
V7G_PT = QROOT / "jnliang_v7_xinst/v7_g_xinst_best/final_model.pt"
V7CP_PT = QROOT / "jnliang_v7_crossphys/best_validation_crossphys.pt"
V11_PT = QROOT / "jnliang_v11_isomercross/best_validation_v11_isomercross.pt"
V12_PT = ROOT / "experiments/s35_v12_xl_clean_s42/final_v12_ema.pt"
V14_PT = ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/final_v14_ema.pt"

RULER_DIR = ROOT / "experiments/s37_p0_ruler"
SC_DIR = RULER_DIR / "scores"
SC_DIR.mkdir(parents=True, exist_ok=True)


def _parse_s20_one(smi: str):
    from src.s20_xphys_physics import smiles_to_graph_and_cleavage, unpack_frag_masks
    r = smiles_to_graph_and_cleavage(smi, max_atoms=96, max_frags=256)
    if r is None:
        return smi, None
    r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
    return smi, r


def _parse_v14_one(smi: str):
    from src.s36_v14_physics import smiles_to_graph_and_cleavage_v14
    from src.s20_xphys_physics import unpack_frag_masks
    r = smiles_to_graph_and_cleavage_v14(smi, max_atoms=96, max_frags=256)
    if r is None:
        return smi, None
    r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
    return smi, r


def _parse_jn_one(smi: str):
    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    fi = mk.enumerate_cleavage_v2(str(smi), return_masks=True)
    mol = Chem.MolFromSmiles(str(smi))
    if fi is not None and mol is not None:
        el = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
        fm = rdMolDescriptors.CalcMolFormula(mol)
    else:
        el = np.zeros(1, dtype=np.uint8)
        fm = ""
    g = v6k.smiles_to_graph(str(smi), max_atoms=96)
    ft_arr, _ = v6k.parse_formula_targets([fm])
    fi255 = mk.enumerate_cleavage_v2(str(smi), max_frags_out=255, return_masks=True) if (fi is not None and len(fi["mass"]) > 255) else fi
    fi191 = mk.enumerate_cleavage_v2(str(smi), max_frags_out=191, return_masks=True) if (fi is not None and len(fi["mass"]) > 191) else fi
    return smi, (g, fi, fi255, fi191, el, ft_arr[0])


def run_ice_gl(slates: pd.DataFrame, specs_by_mid: dict) -> None:
    ice_pq = SC_DIR / "iceberg.parquet"
    gl_pq = SC_DIR / "glacier.parquet"
    if ice_pq.exists() and gl_pq.exists():
        print("[ICE/GL] Both cached, skipping.", flush=True)
        return
    import fuse as ice_fuse
    import gl_fuse

    items = []
    for mid, g in slates.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        slist_raw = specs_by_mid.get(mid_s, [])
        slist = []
        for sp in slist_raw:
            if not (int(sp["mode"]) == 1 and str(sp["adduct"]) in ("[M+H]+", "[M+Na]+")):
                continue
            ce_v = sp.get("ce")
            ce_ok = ce_v is not None and np.isfinite(ce_v)
            slist.append(dict(
                mz=np.asarray(sp["mz"], dtype=np.float64).tolist(),
                it=np.asarray(sp["it"], dtype=np.float64).tolist(),
                prec=float(sp["prec"]),
                adduct=str(sp["adduct"]),
                mode="positive",
                instrument=str(sp.get("instrument", "")),
                ce_ev=([float(ce_v)] if ce_ok else None),
                ce_orig=(str(float(ce_v)) if ce_ok else None),
                ce_units="eV",
            ))
        if not slist:
            continue
        cands = list(dict.fromkeys(g["smiles"].astype(str).tolist()))
        items.append(dict(mid=mid_s, spectra=slist, cands=cands))

    print(f"[ICE/GL] Built {len(items)} covered mols ({sum(len(x['cands']) for x in items):,} pairs)", flush=True)
    work = RULER_DIR / "icegl_work"
    site = ROOT / "experiments/pretrained-wheels-bench/icegl_site"

    if not ice_pq.exists():
        t1 = time.time()
        ice_out = ice_fuse.run_ice(
            str(ICE_PKG), items, workdir=str(work / "ice"), device="cuda",
            budget_s=2400.0, site=str(site), python=sys.executable, grace_s=180.0,
        )
        rows = []
        for mid, d in (ice_out or {}).items():
            for smi, val in (d or {}).items():
                rows.append(dict(molecule_id=str(mid), smiles=str(smi), ice=float(val) if val is not None else np.nan))
        pd.DataFrame(rows).to_parquet(ice_pq, index=False)
        print(f"[ICEBERG] Done {len(rows):,} pairs in {time.time()-t1:.1f}s", flush=True)

    if not gl_pq.exists():
        t2 = time.time()
        gl_out = gl_fuse.run_gl(
            str(GL_PKG), items, workdir=str(work / "gl"), device="cuda",
            budget_s=2400.0, site=str(site), wheels=str(ICE_PKG / "wheels"), python=sys.executable, grace_s=180.0,
        )
        rows = []
        for mid, d in (gl_out or {}).items():
            for smi, val in (d or {}).items():
                rows.append(dict(molecule_id=str(mid), smiles=str(smi), gl=float(val) if val is not None else np.nan))
        pd.DataFrame(rows).to_parquet(gl_pq, index=False)
        print(f"[GLACIER] Done {len(rows):,} pairs in {time.time()-t2:.1f}s", flush=True)


@torch.inference_mode()
def run_v12_v14(slates: pd.DataFrame, specs_by_mid: dict, device: torch.device) -> None:
    v12_pq = SC_DIR / "v12_xl.parquet"
    v14_pq = SC_DIR / "v14_d3.parquet"
    if v12_pq.exists() and v14_pq.exists():
        print("[V12/V14] Both cached, skipping.", flush=True)
        return
    from scripts.eval_s35_v12_3rulers import parse_raw_specs, score_mol_list_v12
    from scripts.eval_s36_v14_full_gates import score_items_v14
    from src.s35_v12_model import S35V12FwdFragXL
    from src.s36_v14_model import S36V14Depth3FwdXL

    uniq_smis = sorted(slates["smiles"].astype(str).unique().tolist())
    items = []
    for mid, g in slates.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        ps = parse_raw_specs(specs_by_mid.get(mid_s, []))
        items.append(dict(mid=mid_s, smis=g["smiles"].astype(str).tolist(), specs=ps))

    if not v12_pq.exists():
        t0 = time.time()
        print(f"[V12-XL] Parsing {len(uniq_smis):,} unique SMILES (20ch)...", flush=True)
        rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for s, r in ex.map(_parse_s20_one, uniq_smis, chunksize=64):
                rec_cache[s] = r
        ck = torch.load(V12_PT, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        net = S35V12FwdFragXL(cfg).to(device)
        sd = ck.get("ema_state_dict") or ck.get("state_dict") or ck.get("model")
        net.load_state_dict(sd, strict=True)
        net.eval()
        res = score_mol_list_v12(net, items, rec_cache, device)
        rows = []
        for it in items:
            arrs = res[it["mid"]]
            for i, smi in enumerate(it["smis"]):
                rows.append(dict(
                    molecule_id=it["mid"], smiles=smi,
                    v12_c75=float(arrs["c75"][i]), v12_bl75=float(arrs["bl75"][i]), v12_ent=float(arrs["ent"][i]),
                ))
        pd.DataFrame(rows).to_parquet(v12_pq, index=False)
        del net, ck, rec_cache
        torch.cuda.empty_cache()
        print(f"[V12-XL] Scored {len(rows):,} pairs in {time.time()-t0:.1f}s", flush=True)

    if not v14_pq.exists():
        t0 = time.time()
        print(f"[V14-D3] Parsing {len(uniq_smis):,} unique SMILES (Depth3 28ch)...", flush=True)
        rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for s, r in ex.map(_parse_v14_one, uniq_smis, chunksize=64):
                rec_cache[s] = r
        ck = torch.load(V14_PT, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        net = S36V14Depth3FwdXL(cfg).to(device)
        sd = ck.get("ema_state_dict") or ck.get("state_dict") or ck.get("model")
        net.load_state_dict(sd, strict=True)
        net.eval()
        res = score_items_v14(net, items, rec_cache, device)
        rows = []
        for it in items:
            arrs = res[it["mid"]]
            for i, smi in enumerate(it["smis"]):
                rows.append(dict(
                    molecule_id=it["mid"], smiles=smi,
                    v14_c75=float(arrs["c75"][i]), v14_bl75=float(arrs["bl75"][i]), v14_ent=float(arrs["ent"][i]),
                ))
        pd.DataFrame(rows).to_parquet(v14_pq, index=False)
        del net, ck, rec_cache
        torch.cuda.empty_cache()
        print(f"[V14-D3] Scored {len(rows):,} pairs in {time.time()-t0:.1f}s", flush=True)


@torch.inference_mode()
def run_jn4p(slates: pd.DataFrame, specs_by_mid: dict, device: torch.device) -> None:
    p_v10 = SC_DIR / "v10_cv.parquet"
    p_v9 = SC_DIR / "v9_cv.parquet"
    p_cp = SC_DIR / "v7cp_cv.parquet"
    p_v11 = SC_DIR / "v11_cv.parquet"
    if all(p.exists() for p in (p_v10, p_v9, p_cp, p_v11)):
        print("[JN-4P] All 4 cached, skipping.", flush=True)
        return

    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    import v7_crossphys_kit as v7c
    import v7_xinst_kit as v7k
    import v9_fwdfrag_kit as v9k
    import v10_fwdfrag_kit as v10k
    import v11_isomer_crossphys_kit as v11k

    t0 = time.time()
    cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in slates.groupby("molecule_id", sort=True)}
    uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})
    print(f"[JN-4P] Parsing {len(uniq_smis):,} unique SMILES in parallel...", flush=True)
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, fcache255, fcache191, elcache, ftcache = {}, {}, {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for smi, (g, fi, fi255, fi191, el, ft) in ex.map(_parse_jn_one, uniq_smis, chunksize=64):
            gcache[smi] = g
            fcache[smi] = fi
            fcache255[smi] = fi255
            fcache191[smi] = fi191
            elcache[smi] = el
            ftcache[smi] = ft
    print(f"[JN-4P] Parse done in {time.time()-t0:.1f}s", flush=True)

    # Convert specs_by_mid dicts to SimpleNamespace objects compatible with jnliang kits
    spec_rows = {}
    for mid, slist in specs_by_mid.items():
        spec_rows[mid] = [
            SimpleNamespace(
                precursor_mz=float(sp["prec"]),
                ms2_mzs=np.asarray(sp["mz"], dtype=np.float64),
                ms2_normalized_intensities=np.asarray(sp["it"], dtype=np.float64),
                adduct=str(sp["adduct"]),
                ionization_mode=("positive" if int(sp["mode"]) == 1 else "negative"),
                collision_energy_ev=([float(sp["ce"])] if np.isfinite(sp.get("ce", np.nan)) else []),
            )
            for sp in slist
        ]
    mids = sorted(cands_by_mid.keys())

    # 1. V10_CV
    if not p_v10.exists():
        t1 = time.time()
        ck = torch.load(V10_PT, map_location=device, weights_only=False)
        net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(device).float()
        net.load_state_dict(ck["state_dict"], strict=True); net.eval()
        rows_out = []
        for mid in mids:
            cs = cands_by_mid[mid]; rows = spec_rows.get(mid, [])[:16]
            if not rows: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, device)
            H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
            Ag10 = H10.shape[1]
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(fcache255.get(s), max_atoms=Ag10, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=device)
            fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(device)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 2: continue
                ad = r.adduct; aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(r.ionization_mode, ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                c10 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(cer), dtype=torch.float32, device=device),
                    torch.full((K,), float(cki), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.ones((K,), dtype=torch.float32, device=device),
                    torch.full((K,), float(prr), dtype=torch.float32, device=device),
                )
                p10 = net.predict_from_graph_tokens(
                    H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                    torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                ).float().cpu().numpy()
                fg_l = [v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10[ci, : fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                for i, s in enumerate(cs):
                    rows_out.append(dict(molecule_id=mid, smiles=s, v10_cv=(float(sc_tot[i] / nsp) if vg[i] else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_v10, index=False)
        del net, ck; torch.cuda.empty_cache()
        print(f"[V10_CV] Done {len(rows_out):,} pairs in {time.time()-t1:.1f}s", flush=True)

    # 2. V9_CV
    if not p_v9.exists():
        t1 = time.time()
        ck = torch.load(V9_PT, map_location=device, weights_only=False)
        net = v9k.V9TimsFwdFrag(ck["cfg"]).to(device).float()
        net.load_state_dict(ck["state_dict"], strict=True); net.eval()
        rows_out = []
        for mid in mids:
            cs = cands_by_mid[mid]; rows = spec_rows.get(mid, [])[:16]
            if not rows: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, device)
            H9, av9, gm9, adj9 = net.encode_graphs(gb, edge_drop=0.0)
            Ag9 = H9.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fcache255.get(s), max_atoms=Ag9, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag9), dtype=torch.float32, device=device)
            fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=device)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag9] = torch.from_numpy(mr_l[ci][:, :Ag9]).to(device)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 2: continue
                ad = r.adduct; aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(r.ionization_mode, ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                c9 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(cer), dtype=torch.float32, device=device),
                    torch.full((K,), float(cki), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.ones((K,), dtype=torch.float32, device=device),
                    torch.full((K,), float(prr), dtype=torch.float32, device=device),
                )
                p9 = net.predict_from_graph_tokens(
                    H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                    torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                ).float().cpu().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        c75, _, _ = v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9[ci, : fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                for i, s in enumerate(cs):
                    rows_out.append(dict(molecule_id=mid, smiles=s, v9_cv=(float(sc_tot[i] / nsp) if vg[i] else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_v9, index=False)
        del net, ck; torch.cuda.empty_cache()
        print(f"[V9_CV] Done {len(rows_out):,} pairs in {time.time()-t1:.1f}s", flush=True)

    # 3. V7CP_CV
    if not p_cp.exists():
        t1 = time.time()
        gck = torch.load(V7G_PT, map_location=device, weights_only=False)
        gnet = v7k.V7GraphXInst(gck["cfg"]).to(device).float(); gnet.load_state_dict(gck["state_dict"], strict=True); gnet.eval()
        cpck = torch.load(V7CP_PT, map_location=device, weights_only=False)
        cphead = v7c.V7CrossPhysHead(**cpck["cfg"]).to(device).float(); cphead.load_state_dict(cpck["state_dict"], strict=True); cphead.eval()
        P_CP = 48
        rows_out = []
        for mid in mids:
            cs = cands_by_mid[mid]; rows = spec_rows.get(mid, [])[:12]
            if not rows: continue
            vrecs = []
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 3: continue
                add = r.adduct; pol_f = v6k.parse_pol(r.ionization_mode, add); pol_i = 1 if pol_f >= 0.0 else -1
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                meta4 = v6k.build_meta_v4(prec, cev, cek, pol_f); aid = v6k.adduct_to_index(add)
                m48, i48 = mz, it
                if len(m48) > P_CP:
                    top = np.argsort(-i48)[:P_CP]; top.sort()
                    m48, i48 = m48[top], i48[top]
                L48 = len(m48); pk48 = np.zeros((P_CP, 4), dtype=np.float32)
                pk48[:L48, 0] = (m48 / 1000.0).astype(np.float32)
                pk48[:L48, 1] = np.sqrt(np.clip(i48, 0.0, 1.0)).astype(np.float32)
                pk48[:L48, 2] = (np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                pk48[:L48, 3] = (np.maximum(0.0, prec - m48) / 1000.0).astype(np.float32)
                vrecs.append((pk48, L48, meta4, aid, m48, i48, prec, pol_i, add))
            if not vrecs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, device)
            ha, av, _, _, _ = v7c.extract_v7g_graph_tokens(gnet, gb)
            ha_f = ha.float(); Ag = ha_f.shape[1]
            ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(device, dtype=torch.float32)
            x4 = torch.from_numpy(np.stack([v[0] for v in vrecs])).to(device)
            l4 = torch.tensor([v[1] for v in vrecs], device=device, dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in vrecs])).to(device)
            a4 = torch.tensor([v[3] for v in vrecs], device=device, dtype=torch.long)
            hp_b, pv_b, _, _, _, fp_b, ql_b = v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            sccp = np.zeros(K, dtype=np.float64)
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(vrecs):
                fl1 = (fp_b[bi : bi + 1].float() - ft_c).abs().mean(dim=-1)
                pf_np = np.zeros((K, P_CP, Ag, 6), dtype=np.float32)
                pp_np = np.zeros((K, P_CP, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32)
                cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cs):
                    fi = fcache.get(s)
                    na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi["mass"])) if fi is not None else 0.0
                    nr = float(fi["n_rings"]) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L48 > 0 and na > 0:
                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                        pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
                ms_t = torch.from_numpy(ms_np).to(device); cm_t = torch.from_numpy(cm_np).to(device)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                hp_r = hp_b[bi : bi + 1].float().expand(K, P_CP, -1); pv_r = pv_b[bi : bi + 1].expand(K, P_CP)
                scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(device), torch.from_numpy(pp_np).to(device), cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            for i, s in enumerate(cs):
                rows_out.append(dict(molecule_id=mid, smiles=s, v7cp_cv=(float(sccp[i]) if vg[i] else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_cp, index=False)
        del gnet, gck, cphead, cpck; torch.cuda.empty_cache()
        print(f"[V7CP_CV] Done {len(rows_out):,} pairs in {time.time()-t1:.1f}s", flush=True)

    # 4. V11_CV
    if not p_v11.exists():
        t1 = time.time()
        v11ck = torch.load(V11_PT, map_location=device, weights_only=False)
        v11net = v11k.V11MultiSpecIsomerCrossPhys(v11ck["cfg"]).to(device).float()
        v11net.load_state_dict(v11ck["state_dict"], strict=True); v11net.eval()
        rows_out = []
        for mid in mids:
            cs = cands_by_mid[mid]; rows = spec_rows.get(mid, [])[:16]
            if not rows or len(cs) < 2: continue
            aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 2: continue
                ad = r.adduct
                aids.append(v6k.adduct_to_index(ad))
                pols.append(1 if v6k.parse_pol(r.ionization_mode, ad) >= 0.0 else -1)
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                ces.append(cev); ceks.append(cek); precs.append(prec); mzs.append(mz); its.append(it)
            if not aids: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            sel = v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
            sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
            pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            mpl = max(int(pk["pk_valid"].sum()), 1)
            sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(device) for k, v in pk.items()}
            gb = v6k.collate_graphs(gs, device)
            frags = [v11k.build_v11_frag_arrays(fcache191.get(s), max_atoms=96, max_frags=192) for s in cs]
            mf = max(max(f[4] for f in frags), 1)
            mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=device)
            fm = torch.zeros((K, mf), dtype=torch.float32, device=device)
            fc = torch.zeros((K, mf), dtype=torch.float32, device=device)
            fd = torch.zeros((K, mf), dtype=torch.uint8, device=device)
            fv = torch.zeros((K, mf), dtype=torch.bool, device=device)
            for ci, (a, b, c, d, fn) in enumerate(frags):
                if fn > 0:
                    mr[ci, :fn] = torch.from_numpy(a).to(device)
                    fm[ci, :fn] = torch.from_numpy(b).to(device)
                    fc[ci, :fn] = torch.from_numpy(c).to(device)
                    fd[ci, :fn] = torch.from_numpy(d).to(device)
                    fv[ci, :fn] = True
            lg11, _, _ = v11net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            sc11 = lg11[0].float().cpu().numpy()
            for i, s in enumerate(cs):
                v = float(sc11[i])
                rows_out.append(dict(molecule_id=mid, smiles=s, v11_cv=(v if (vg[i] and math.isfinite(v)) else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_v11, index=False)
        del v11net, v11ck; torch.cuda.empty_cache()
        print(f"[V11_CV] Done {len(rows_out):,} pairs in {time.time()-t1:.1f}s", flush=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slates = pd.read_parquet(RULER_DIR / "p0_top25_slates.parquet")
    with open(RULER_DIR / "p0_query_spectra.pkl", "rb") as f:
        specs_by_mid = pickle.load(f)
    print(f"[P0-All8] Loaded {len(slates):,} slate rows across {slates['molecule_id'].nunique()} mols", flush=True)

    run_v12_v14(slates, specs_by_mid, device)
    run_jn4p(slates, specs_by_mid, device)
    run_ice_gl(slates, specs_by_mid)

    # Merge all 8 score tables cleanly onto p0_top25_slates
    df = slates.copy()
    for name in ("iceberg", "glacier", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_xl", "v14_d3"):
        sc = pd.read_parquet(SC_DIR / f"{name}.parquet").drop_duplicates(["molecule_id", "smiles"])
        df = df.merge(sc, on=["molecule_id", "smiles"], how="left")
    out_pq = RULER_DIR / "p0_all8_scores.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"\n[P0-All8] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_pq} ({df.shape})", flush=True)
    for c in ("ice", "gl", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"):
        print(f"  {c:10s}: finite={np.isfinite(df[c]).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
