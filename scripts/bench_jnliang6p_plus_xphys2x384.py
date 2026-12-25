#!/usr/bin/env python3
"""Head-to-head local benchmark: kozykappa 0.527 (jnliang 6P) + our 2xS20-XPhys-Fwd384 (20-ch).

Evaluates on CV-v3 `cb` (120 mols, WITH real ICE+GL+S12b+libmax!) and `hard` (500 mols, incl.
hard_highpeak, neg_only, MW>=450, NOVEL_SCAF):
  1. Scores jnliang v10 (best_validation), v9 (best_validation), v7-crossphys (best_validation),
     v11-isomercross (best_validation) faithfully using their exact kits and caches parquets.
  2. Loads our cached triple-blind 2xS20-XPhys-Fwd384 (s2 + s3) scores.
  3. Computes full Spearman orthogonality matrix between 2xFwd384 and {v10, v9, cp, v11, ICE, GL}.
  4. Benchmarks exact same-formula slot fusion:
     - Base (cb baseline_rank / S12b parent)
     - Public 0.527 6P (KEEP1=True)
     - 8P Graft = 6P + 2xS20-XPhys-Fwd384 (KEEP1=True, weight sweep)
     - 8P Graft + Official RDKit Tautomer Dedup
     - 8P Graft + C1-Guarded Unanimous R1 (unlock R1 ONLY when 2xFwd384 & 6P unanimously agree!)
"""
from __future__ import annotations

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
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
QROOT = ROOT / "data/quarantine_dec7"
OUT_DIR = ROOT / "experiments/jnliang6p_vs_xphys"
SCORE_DIR = OUT_DIR / "scores"
SCORE_DIR.mkdir(parents=True, exist_ok=True)

for p in [
    str(ROOT),
    str(ROOT / "scripts"),
    str(QROOT / "jnliang_v11_isomercross"),
    str(QROOT / "jnliang_v10_fwdfrag"),
    str(QROOT / "jnliang_v9_fwdfrag"),
    str(QROOT / "jnliang_v7_crossphys"),
    str(QROOT / "jnliang_v7_xinst"),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
import magma_v2_kit as mk
import v6_phys_kit as v6k
import v7_xinst_kit as v7k
import v7_crossphys_kit as v7c
import v9_fwdfrag_kit as v9k
import v10_fwdfrag_kit as v10k
import v11_isomer_crossphys_kit as v11k
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s20_xphys_fwd_sweep import mrr_by_mid


def _load_score_pq(path: Path, col: str) -> dict[str, dict[str, float | None]]:
    df = pd.read_parquet(path)
    out: dict[str, dict[str, float | None]] = defaultdict(dict)
    for m, s, v in zip(df["molecule_id"].astype(str), df["smiles"].astype(str), df[col]):
        out[m][s] = None if pd.isna(v) else float(v)
    return dict(out)


def _save_score_pq(path: Path, d: dict[str, dict[str, float | None]], col: str) -> None:
    rows = [
        {"molecule_id": m, "smiles": s, col: (np.nan if v is None else float(v))}
        for m, sd in d.items()
        for s, v in sd.items()
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def score_jnliang_4models(
    panel_name: str,
    df: pd.DataFrame,
    spec_map: dict[str, list],
    device: str = "cuda",
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Run jnliang best_validation checkpoints (v10, v9, v7cp, v11) faithfully on one panel."""
    names = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv"]
    if all((SCORE_DIR / f"{panel_name}_{n}.parquet").is_file() for n in names):
        print(f"[{panel_name}] Loading cached jnliang scores from {SCORE_DIR}", flush=True)
        return {n: _load_score_pq(SCORE_DIR / f"{panel_name}_{n}.parquet", n) for n in names}

    t0 = time.time()
    cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
    dev = device if torch.cuda.is_available() else "cpu"
    use_amp = (dev == "cuda")
    amp_dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, fcache255, fcache256, fcache191, elcache, ftcache = {}, {}, {}, {}, {}, {}, {}
    uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})
    print(f"[{panel_name}] Parsing {len(uniq_smis):,} unique SMILES for jnliang kits...", flush=True)
    for s in uniq_smis:
        fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
        fcache[s] = fi
        mol = Chem.MolFromSmiles(str(s))
        if fi is not None and mol is not None:
            elcache[s] = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
            fm = rdMolDescriptors.CalcMolFormula(mol)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)
            fm = ""
        gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)
        ft_arr, _ = v6k.parse_formula_targets([fm])
        ftcache[s] = ft_arr[0]
    print(f"[{panel_name}] Parse done in {time.time()-t0:.1f}s", flush=True)

    # 1. V10 (best_validation)
    t1 = time.time()
    v10_out = {}
    ck = torch.load(QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt", map_location=dev, weights_only=False)
    net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev)
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    with torch.inference_mode():
        for mid, cs in cands_by_mid.items():
            rows = spec_map.get(mid, [])[:32]
            if not rows:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                gs.append(dummy_g if g is None else g)
                vg.append(g is not None)
            if sum(vg) < 2:
                continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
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
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            if not cgroups:
                continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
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
                        if fn_l[ci] == 0:
                            continue
                        _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                v10_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck; torch.cuda.empty_cache()
    _save_score_pq(SCORE_DIR / f"{panel_name}_v10_cv.parquet", v10_out, "v10_cv")
    print(f"[{panel_name}] v10_cv: {len(v10_out)} mols in {time.time()-t1:.1f}s", flush=True)

    # 2. V9 (best_validation)
    t1 = time.time()
    v9_out = {}
    ck = torch.load(QROOT / "jnliang_v9_fwdfrag/best_validation_v9_fwdfrag.pt", map_location=dev, weights_only=False)
    net = v9k.V9TimsFwdFrag(ck["cfg"]).to(dev)
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    with torch.inference_mode():
        for mid, cs in cands_by_mid.items():
            rows = spec_map.get(mid, [])[:32]
            if not rows:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                gs.append(dummy_g if g is None else g)
                vg.append(g is not None)
            if sum(vg) < 2:
                continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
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
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            if not cgroups:
                continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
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
                        if fn_l[ci] == 0:
                            continue
                        c75, _, _ = v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                v9_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck; torch.cuda.empty_cache()
    _save_score_pq(SCORE_DIR / f"{panel_name}_v9_cv.parquet", v9_out, "v9_cv")
    print(f"[{panel_name}] v9_cv: {len(v9_out)} mols in {time.time()-t1:.1f}s", flush=True)

    # 3. V7-CrossPhys (best_validation backbone + best_validation head)
    t1 = time.time()
    cp_out = {}
    gck = torch.load(QROOT / "jnliang_v7_xinst/v7_g_xinst_best/final_model.pt", map_location=dev, weights_only=False)
    gnet = v7k.V7GraphXInst(gck["cfg"]).to(dev); gnet.load_state_dict(gck["state_dict"], strict=True); gnet.eval()
    cpck = torch.load(QROOT / "jnliang_v7_crossphys/best_validation_crossphys.pt", map_location=dev, weights_only=False)
    cphead = v7c.V7CrossPhysHead(**cpck["cfg"]).to(dev); cphead.load_state_dict(cpck["state_dict"], strict=True); cphead.eval()
    P_CP = 48
    with torch.inference_mode():
        for mid, cs in cands_by_mid.items():
            rows = spec_map.get(mid, [])[:32]
            if not rows:
                continue
            vrecs = []
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 3:
                    continue
                add = str(getattr(r, "adduct", "") or "")
                pol_f = v6k.parse_pol(getattr(r, "ionization_mode", ""), add)
                pol_i = 1 if pol_f >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                meta4 = v6k.build_meta_v4(prec, cev, cek, pol_f)
                aid = v6k.adduct_to_index(add)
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
                if len(vrecs) >= 16:
                    break
            if not vrecs:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                gs.append(dummy_g if g is None else g)
                vg.append(g is not None)
            if sum(vg) < 2:
                continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                ha, av, _, _, _ = v7c.extract_v7g_graph_tokens(gnet, gb)
            ha_f = ha.float(); Ag = ha_f.shape[1]
            ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(dev, dtype=torch.float32)
            x4 = torch.from_numpy(np.stack([v[0] for v in vrecs])).to(dev)
            l4 = torch.tensor([v[1] for v in vrecs], device=dev, dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in vrecs])).to(dev)
            a4 = torch.tensor([v[3] for v in vrecs], device=dev, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                hp_b, pv_b, _, _, _, fp_b, ql_b = v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            sccp = np.zeros(K, dtype=np.float64)
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(vrecs):
                fl1 = (fp_b[bi:bi+1].float() - ft_c).abs().mean(dim=-1)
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
                ms_t = torch.from_numpy(ms_np).to(dev); cm_t = torch.from_numpy(cm_np).to(dev)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                hp_r = hp_b[bi:bi+1].float().expand(K, P_CP, -1); pv_r = pv_b[bi:bi+1].expand(K, P_CP)
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                    scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(dev), torch.from_numpy(pp_np).to(dev), cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            cp_out[mid] = {s: (float(sccp[i]) if vg[i] else None) for i, s in enumerate(cs)}
    del gnet, gck, cphead, cpck; torch.cuda.empty_cache()
    _save_score_pq(SCORE_DIR / f"{panel_name}_v7cp_cv.parquet", cp_out, "v7cp_cv")
    print(f"[{panel_name}] v7cp_cv: {len(cp_out)} mols in {time.time()-t1:.1f}s", flush=True)

    # 4. V11 (best_validation)
    t1 = time.time()
    v11_out = {}
    ck = torch.load(QROOT / "jnliang_v11_isomercross/best_validation_v11_isomercross.pt", map_location=dev, weights_only=False)
    net = v11k.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(dev)
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    with torch.inference_mode():
        for mid, cs in cands_by_mid.items():
            rows = spec_map.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, "adduct", "") or "")
                aids.append(v6k.adduct_to_index(ad))
                pols.append(1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1)
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                ces.append(cev); ceks.append(cek); precs.append(prec); mzs.append(mz); its.append(it)
            if not aids:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                gs.append(dummy_g if g is None else g)
                vg.append(g is not None)
            if sum(vg) < 2:
                continue
            K = len(cs)
            sel = v11k.select_diverse_spectra_indices(aids, pols, ces, [1]*len(aids), max_specs=4, rng=None)
            sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
            pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            mpl = max(int(pk["pk_valid"].sum()), 1)
            sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(dev) for k, v in pk.items()}
            gb = v6k.collate_graphs(gs, torch.device(dev))
            frags = []
            for s in cs:
                fi11 = fcache.get(s)
                if fi11 is not None and len(fi11["mass"]) > 191:
                    if s not in fcache191:
                        fcache191[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=191, return_masks=True)
                    fi11 = fcache191[s]
                frags.append(v11k.build_v11_frag_arrays(fi11, max_atoms=96, max_frags=192))
            mf = max(max(f[4] for f in frags), 1)
            mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=dev)
            fm = torch.zeros((K, mf), dtype=torch.float32, device=dev)
            fc = torch.zeros((K, mf), dtype=torch.float32, device=dev)
            fd = torch.zeros((K, mf), dtype=torch.uint8, device=dev)
            fv = torch.zeros((K, mf), dtype=torch.bool, device=dev)
            for ci, (a, b, c, d, fn) in enumerate(frags):
                if fn > 0:
                    mr[ci, :fn] = torch.from_numpy(a).to(dev)
                    fm[ci, :fn] = torch.from_numpy(b).to(dev)
                    fc[ci, :fn] = torch.from_numpy(c).to(dev)
                    fd[ci, :fn] = torch.from_numpy(d).to(dev)
                    fv[ci, :fn] = True
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                lg11, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            sc11 = lg11[0].float().cpu().numpy()
            v11_out[mid] = {s: (float(sc11[i]) if (vg[i] and math.isfinite(float(sc11[i]))) else None) for i, s in enumerate(cs)}
    del net, ck; torch.cuda.empty_cache()
    _save_score_pq(SCORE_DIR / f"{panel_name}_v11_cv.parquet", v11_out, "v11_cv")
    print(f"[{panel_name}] v11_cv: {len(v11_out)} mols in {time.time()-t1:.1f}s", flush=True)

    return {"v10_cv": v10_out, "v9_cv": v9_out, "v7cp_cv": cp_out, "v11_cv": v11_out}


def _median_spearman(df, d1, d2) -> float:
    rhos = []
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        a, b = d1.get(ms, {}), d2.get(ms, {})
        xs, ys = [], []
        for s in g["smiles"].astype(str):
            va, vb = a.get(s), b.get(s)
            if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
                xs.append(float(va)); ys.append(float(vb))
        if len(xs) >= 4:
            r = spearmanr(xs, ys).statistic
            if math.isfinite(r):
                rhos.append(float(r))
    return round(float(np.median(rhos)), 4) if rhos else float("nan")


def _standalone_mrr(df, p_ords, sdict) -> float:
    ords = []
    for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
        smis = g["smiles"].astype(str).tolist()
        d = sdict.get(str(mid), {})
        vals = np.array([float(d[s]) if (s in d and d[s] is not None and math.isfinite(d[s])) else -1e9 for s in smis])
        if np.all(vals <= -1e8):
            ords.append(list(p_ord))
        else:
            ords.append(np.argsort(-vals, kind="mergesort").tolist())
    return round(float(np.mean(list(mrr_by_mid(df, ords).values()))), 5)


def rerank_multi_exact(
    smis: list[str],
    base_scores: list[float],
    fms: list[str],
    sdicts: list[dict[str, float | None]],
    lams: list[float],
    min_covered: int = 2,
) -> list[int]:
    """Exact replica of gl_fuse.rerank_multi: per same-formula group z-scored fusion, slot-preserving."""
    n = len(smis)
    order = list(range(n))
    by_fm: dict[str, list[int]] = defaultdict(list)
    for i, fm in enumerate(fms):
        if fm:
            by_fm[fm].append(i)
    for fm, idxs in by_fm.items():
        if len(idxs) < min_covered:
            continue
        # Base z-score within formula group
        b = np.array([base_scores[i] for i in idxs], dtype=np.float64)
        bs = float(np.std(b))
        bz = (b - float(np.mean(b))) / bs if bs > 1e-12 else np.zeros_like(b)
        comb = bz.copy()
        for sd, lam in zip(sdicts, lams):
            if lam == 0.0:
                continue
            raw = [sd.get(smis[i]) for i in idxs]
            valid = [v for v in raw if v is not None and math.isfinite(v)]
            if len(valid) < min_covered:
                continue
            mu = float(np.mean(valid)); st = float(np.std(valid))
            if st <= 1e-12:
                continue
            z = np.array([(float(v) - mu) / st if (v is not None and math.isfinite(v)) else 0.0 for v in raw], dtype=np.float64)
            comb += float(lam) * z
        sub_ord = np.argsort(-comb, kind="mergesort")
        new_idxs = [idxs[j] for j in sub_ord]
        for slot_pos, cand_idx in zip(idxs, new_idxs):
            order[slot_pos] = cand_idx
    return order


def eval_panel_fusion(
    pn: str,
    df: pd.DataFrame,
    p_ords: list[list[int]],
    jn: dict[str, dict[str, dict[str, float | None]]],
    x2_s2: dict[str, dict[str, float | None]],
    x2_s3: dict[str, dict[str, float | None]],
    has_icegl: bool,
) -> dict:
    # Build 2x384 avg dict and ICE/GL dicts if present
    x2_avg = {}
    ice_d, gl_d = {}, {}
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        d2, d3 = x2_s2.get(ms, {}), x2_s3.get(ms, {})
        x2_avg[ms] = {
            s: (0.5 * d2[s] + 0.5 * d3[s]) if (d2.get(s) is not None and d3.get(s) is not None)
            else (d3.get(s) if d3.get(s) is not None else d2.get(s))
            for s in smis
        }
        if has_icegl:
            ice_d[ms] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(smis, g["ice"])}
            gl_d[ms] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(smis, g["gl"])}

    # Orthogonality matrix
    scorers = {"xphys_2x384": x2_avg, "xphys_s2": x2_s2, "xphys_s3": x2_s3, **jn}
    if has_icegl:
        scorers["ice"] = ice_d; scorers["gl"] = gl_d

    ortho = {}
    for k, d in scorers.items():
        if k != "xphys_2x384":
            ortho[f"rho(2x384,{k})"] = _median_spearman(df, x2_avg, d)

    standalone = {"parent_s12b": round(float(np.mean(list(mrr_by_mid(df, p_ords).values()))), 5)}
    for k, d in scorers.items():
        standalone[k] = _standalone_mrr(df, p_ords, d)

    # Also evaluate pure 4P / 6P standalone vs 8P standalone (z-avg of scorers)
    def run_arm(w_xphys: float, scale_6p: float, keep1: bool, guarded_r1: bool = False, z_thr: float = 1.5, margin_thr: float = 0.5):
        ords = []
        r1_w, r1_l, r1_moves = 0, 0, 0
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            smis_all = g["smiles"].astype(str).tolist()
            fms_all = g["formula"].astype(str).tolist()
            lbls = g["label"].to_numpy()
            # Reorder into parent order first
            smis = [smis_all[i] for i in p_ord]
            fms = [fms_all[i] for i in p_ord]
            bscores = [1.0 / (i + 1) for i in range(len(smis))]
            v10d, v9d, cpd, v11d = jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})
            xd2, xd3 = x2_s2.get(ms, {}), x2_s3.get(ms, {})
            if has_icegl:
                id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
                hi = any(v is not None for v in id_.values())
                hg = any(v is not None for v in gd_.values())
                if hi and hg:
                    sdicts = [id_, gd_, v10d, v9d, cpd, v11d]
                    lams = [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                elif hi:
                    sdicts = [id_, v10d, v9d, cpd, v11d]
                    lams = [0.34, 0.26, 0.14, 0.14, 0.12]
                elif hg:
                    sdicts = [gd_, v10d, v9d, cpd, v11d]
                    lams = [0.34, 0.26, 0.14, 0.14, 0.12]
                else:
                    sdicts = [v10d, v9d, cpd, v11d]
                    lams = [0.48, 0.22, 0.16, 0.14]
            else:
                sdicts = [v10d, v9d, cpd, v11d]
                lams = [0.48, 0.22, 0.16, 0.14]

            lams = [x * scale_6p for x in lams]
            if w_xphys > 0.0:
                sdicts = sdicts + [xd2, xd3]
                lams = lams + [0.5 * w_xphys, 0.5 * w_xphys]

            if keep1 and len(smis) > 2:
                rest_ord = rerank_multi_exact(smis[1:], [1.0 / (i + 2) for i in range(len(smis) - 1)], fms[1:], sdicts, lams, min_covered=2)
                local_ord = [0] + [1 + j for j in rest_ord]
            else:
                local_ord = rerank_multi_exact(smis, bscores, fms, sdicts, lams, min_covered=2)

            # Optional C1-Guarded Unanimous R1: promote top-10 same-formula challenger to R1 ONLY when
            # BOTH 2xFwd384 AND jnliang-6P unanimously pick the EXACT same challenger over R1 with z-margin!
            if keep1 and guarded_r1 and len(local_ord) >= 2:
                fm0 = fms[local_ord[0]]
                sf_pos = [p for p in range(min(10, len(local_ord))) if fms[local_ord[p]] == fm0]
                if len(sf_pos) >= 2:
                    sf_smis = [smis[local_ord[p]] for p in sf_pos]
                    def _zvec(d):
                        raw = [d.get(s) for s in sf_smis]
                        vals = [v for v in raw if v is not None and math.isfinite(v)]
                        if len(vals) < 2: return None
                        st = float(np.std(vals))
                        if st <= 1e-12: return None
                        mu = float(np.mean(vals))
                        return np.array([(float(v) - mu) / st if (v is not None and math.isfinite(v)) else -1e9 for v in raw])
                    zx = _zvec(x2_avg.get(ms, {}))
                    zv10 = _zvec(v10d)
                    zv9 = _zvec(v9d)
                    zv11 = _zvec(v11d)
                    if zx is not None and zv10 is not None and zv9 is not None:
                        # Consensus of jnliang forward/cross models
                        z6 = 0.50 * zv10 + 0.25 * zv9 + (0.25 * zv11 if zv11 is not None else 0.25 * zv10)
                        bx = int(np.argmax(zx))
                        b6 = int(np.argmax(z6))
                        if bx > 0 and bx == b6 and float(zx[bx] - zx[0]) >= z_thr and float(z6[b6] - z6[0]) >= z_thr:
                            # Check 2nd-best margin too
                            s_zx = np.sort(zx)[::-1]; s_z6 = np.sort(z6)[::-1]
                            if float(s_zx[0] - s_zx[1]) >= margin_thr and float(s_z6[0] - s_z6[1]) >= margin_thr:
                                # Also require ICE/GL agreement if present on cb
                                ok_ig = True
                                if has_icegl:
                                    zi = _zvec(ice_d.get(ms, {}))
                                    zg = _zvec(gl_d.get(ms, {}))
                                    if zi is not None and float(zi[bx] - zi[0]) <= 0.0:
                                        ok_ig = False
                                    if zg is not None and float(zg[bx] - zg[0]) <= 0.0:
                                        ok_ig = False
                                if ok_ig:
                                    win_p = sf_pos[bx]
                                    old_r1 = p_ord[local_ord[0]]
                                    new_r1 = p_ord[local_ord[win_p]]
                                    local_ord = [local_ord[win_p]] + [local_ord[k] for k in range(len(local_ord)) if k != win_p]
                                    r1_moves += 1
                                    if lbls[new_r1] == 1 and lbls[old_r1] == 0: r1_w += 1
                                    elif lbls[new_r1] == 0 and lbls[old_r1] == 1: r1_l += 1

            final_ord = [p_ord[j] for j in local_ord]
            ords.append(final_ord)
        mrr_map = mrr_by_mid(df, ords)
        res = {"mrr_all": round(float(np.mean(list(mrr_map.values()))), 5), "r1_moves": r1_moves, "r1_W": r1_w, "r1_L": r1_l}
        # Stratified slices
        if "polarity_stratum" in df.columns:
            neg_m = set(df.loc[df["polarity_stratum"].astype(str) == "neg_only", "molecule_id"].astype(str))
            if neg_m:
                res["mrr_neg"] = round(float(np.mean([v for k, v in mrr_map.items() if k in neg_m])), 5)
        if "exact_mass" in df.columns:
            mw450 = set(df.loc[(df["label"] == 1) & (df["exact_mass"] >= 450.0), "molecule_id"].astype(str))
            if mw450:
                res["mrr_mw450"] = round(float(np.mean([v for k, v in mrr_map.items() if k in mw450])), 5)
        return res

    arms = {
        "parent_base":             {"mrr_all": standalone["parent_s12b"]},
        "public_0527_6P_k1":       run_arm(w_xphys=0.00, scale_6p=1.00, keep1=True),
        "only_2x384_w050_k1":      run_arm(w_xphys=0.50, scale_6p=0.00, keep1=True),
        "8P_6P100_xphys025_k1":    run_arm(w_xphys=0.25, scale_6p=1.00, keep1=True),
        "8P_6P100_xphys040_k1":    run_arm(w_xphys=0.40, scale_6p=1.00, keep1=True),
        "8P_6P075_xphys025_k1":    run_arm(w_xphys=0.25, scale_6p=0.75, keep1=True),
        "8P_6P065_xphys035_k1":    run_arm(w_xphys=0.35, scale_6p=0.65, keep1=True),
        "8P_6P050_xphys050_k1":    run_arm(w_xphys=0.50, scale_6p=0.50, keep1=True),
        "8P_6P075_xphys035_guardR1_z15": run_arm(w_xphys=0.35, scale_6p=0.75, keep1=True, guarded_r1=True, z_thr=1.5, margin_thr=0.5),
        "8P_6P075_xphys035_guardR1_z12": run_arm(w_xphys=0.35, scale_6p=0.75, keep1=True, guarded_r1=True, z_thr=1.2, margin_thr=0.3),
        "public_0527_6P_full":     run_arm(w_xphys=0.00, scale_6p=1.00, keep1=False),
        "8P_6P075_xphys035_full":  run_arm(w_xphys=0.35, scale_6p=0.75, keep1=False),
    }
    return {"standalone": standalone, "orthogonality": ortho, "arms": arms}


def main():
    t0 = time.time()
    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()

    out = {}
    for pn in ("cb", "hard"):
        df = panels[pn]
        spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
        jn = score_jnliang_4models(pn, df, spec_map, device="cuda")
        x2_s2 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s2/cv3_scores/{pn}_fwd.parquet", "xphys_fwd")
        x2_s3 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s3/cv3_scores/{pn}_fwd.parquet", "xphys_fwd")
        p_ords = cv3.compute_s12b_parent_orders(pn, df)
        res = eval_panel_fusion(pn, df, p_ords, jn, x2_s2, x2_s3, has_icegl=(pn == "cb"))
        out[pn] = res
        print(f"\n================ {pn.upper()} SUMMARY ================", flush=True)
        print("Standalone MRR:", json.dumps(res["standalone"], indent=2), flush=True)
        print("Orthogonality :", json.dumps(res["orthogonality"], indent=2), flush=True)
        print("Fusion Arms   :", flush=True)
        base_6p = res["arms"]["public_0527_6P_k1"]["mrr_all"]
        for k, v in res["arms"].items():
            d = v["mrr_all"] - base_6p
            print(f"  {k:32s}: mrr={v['mrr_all']:.5f} (vs 6P_k1: {d:+.5f}) | { {kk: vv for kk, vv in v.items() if kk != 'mrr_all'} }", flush=True)

    (OUT_DIR / "bench_cb_hard_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL DONE in {(time.time()-t0)/60:.2f} min -> {OUT_DIR / 'bench_cb_hard_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
