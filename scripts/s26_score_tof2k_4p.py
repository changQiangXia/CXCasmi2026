#!/usr/bin/env python3
"""Pure-FP32 exact jnliang 4P scoring (`v10_cv`, `v9_cv`, `v7cp_cv`, `v11_cv`) on `tof2k` (2,000 mols)
so `C0 (Live 0.527 4P)` and `C1 (StrictMonoCont_PinR1)` are 100% exact on `tof2k` (Criterion #5).

Writes strictly to `experiments/s26_fwdresid_slatediff/tof2k_jn_scores/`.
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
QROOT = ROOT / "data/quarantine_dec7"
OUT_DIR = ROOT / "experiments/s26_fwdresid_slatediff/tof2k_jn_scores"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
import v7_crossphys_kit as v7c
import v7_xinst_kit as v7k
import v9_fwdfrag_kit as v9k
import v10_fwdfrag_kit as v10k
import v11_isomer_crossphys_kit as v11k
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows


def _save_pq(path: Path, d: dict[str, dict[str, float | None]], col: str) -> None:
    rows = [{"molecule_id": m, "smiles": s, col: (np.nan if v is None else float(v))} for m, sd in d.items() for s, v in sd.items()]
    pd.DataFrame(rows).to_parquet(path, index=False)


def _parse_chunk(smis: list[str]) -> dict[str, tuple]:
    RDLogger.DisableLog("rdApp.*")
    out = {}
    for s in smis:
        fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
        mol = Chem.MolFromSmiles(str(s))
        if fi is not None and mol is not None:
            el = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
            fm = rdMolDescriptors.CalcMolFormula(mol)
        else:
            el = np.zeros(1, dtype=np.uint8)
            fm = ""
        g = v6k.smiles_to_graph(str(s), max_atoms=96)
        ft, _ = v6k.parse_formula_targets([fm])
        out[s] = (fi, g, el, ft[0])
    return out


def main() -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")

    panels = cv3.load_base_panels()
    df = panels["tof2k"]
    rows_by_key = load_blind_spec_rows_by_key()
    spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
    cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
    uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})

    print(f"[tof2k 4P] Parsing {len(uniq_smis):,} unique SMILES with 10 workers...", flush=True)
    chunk = max(1, (len(uniq_smis) + 9) // 10)
    fcache, gcache, elcache, ftcache = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for d in ex.map(_parse_chunk, [uniq_smis[i : i + chunk] for i in range(0, len(uniq_smis), chunk)]):
            for s, (fi, g, el, ft) in d.items():
                fcache[s] = fi; gcache[s] = g; elcache[s] = el; ftcache[s] = ft
    print(f"[tof2k 4P] Parsed in {time.time()-t0:.1f}s", flush=True)

    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    fcache255, fcache256, fcache191 = {}, {}, {}

    # 1. V10 (Pure FP32)
    path_v10 = OUT_DIR / "tof2k_v10_cv.parquet"
    if not path_v10.is_file():
        t1 = time.time()
        v10_out = {}
        ck = torch.load(QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt", map_location=dev, weights_only=False)
        net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev).float().eval()
        net.load_state_dict(ck["state_dict"], strict=True)
        with torch.inference_mode():
            for mid, cs in cands_by_mid.items():
                rows = spec_map.get(mid, [])[:32]
                if not rows:
                    continue
                gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
                vg = [gcache.get(s) is not None for s in cs]
                if sum(vg) < 2:
                    continue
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
                                mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, : fn_l[ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                            )
                            sc_tot[ci] += c75
                        nsp += 1
                if nsp > 0:
                    v10_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
        del net, ck; torch.cuda.empty_cache()
        _save_pq(path_v10, v10_out, "v10_cv")
        print(f"[tof2k] v10_cv: {len(v10_out)} mols in {time.time()-t1:.1f}s", flush=True)

    # 2. V9 (Pure FP32)
    path_v9 = OUT_DIR / "tof2k_v9_cv.parquet"
    if not path_v9.is_file():
        t1 = time.time()
        v9_out = {}
        ck = torch.load(QROOT / "jnliang_v9_fwdfrag/best_validation_v9_fwdfrag.pt", map_location=dev, weights_only=False)
        net = v9k.V9TimsFwdFrag(ck["cfg"]).to(dev).float().eval()
        net.load_state_dict(ck["state_dict"], strict=True)
        with torch.inference_mode():
            for mid, cs in cands_by_mid.items():
                rows = spec_map.get(mid, [])[:32]
                if not rows:
                    continue
                gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
                vg = [gcache.get(s) is not None for s in cs]
                if sum(vg) < 2:
                    continue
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
                                mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, : fn_l[ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                            )
                            sc_tot[ci] += c75
                        nsp += 1
                if nsp > 0:
                    v9_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
        del net, ck; torch.cuda.empty_cache()
        _save_pq(path_v9, v9_out, "v9_cv")
        print(f"[tof2k] v9_cv: {len(v9_out)} mols in {time.time()-t1:.1f}s", flush=True)

    # 3. V7-CrossPhys (Pure FP32)
    path_v7cp = OUT_DIR / "tof2k_v7cp_cv.parquet"
    if not path_v7cp.is_file():
        t1 = time.time()
        cp_out = {}
        gck = torch.load(QROOT / "jnliang_v7_xinst/v7_g_xinst_best/final_model.pt", map_location=dev, weights_only=False)
        gnet = v7k.V7GraphXInst(gck["cfg"]).to(dev).float().eval(); gnet.load_state_dict(gck["state_dict"], strict=True)
        cpck = torch.load(QROOT / "jnliang_v7_crossphys/best_validation_crossphys.pt", map_location=dev, weights_only=False)
        cphead = v7c.V7CrossPhysHead(**cpck["cfg"]).to(dev).float().eval(); cphead.load_state_dict(cpck["state_dict"], strict=True)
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
                gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
                vg = [gcache.get(s) is not None for s in cs]
                if sum(vg) < 2:
                    continue
                K = len(cs)
                gb = v6k.collate_graphs(gs, dev)
                ha, av, _, _, _ = v7c.extract_v7g_graph_tokens(gnet, gb)
                ha_f = ha.float(); Ag = ha_f.shape[1]
                ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(dev, dtype=torch.float32)
                x4 = torch.from_numpy(np.stack([v[0] for v in vrecs])).to(dev)
                l4 = torch.tensor([v[1] for v in vrecs], device=dev, dtype=torch.long)
                m4 = torch.from_numpy(np.stack([v[2] for v in vrecs])).to(dev)
                a4 = torch.tensor([v[3] for v in vrecs], device=dev, dtype=torch.long)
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
                    ms_t = torch.from_numpy(ms_np).to(dev); cm_t = torch.from_numpy(cm_np).to(dev)
                    cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                    hp_r = hp_b[bi : bi + 1].float().expand(K, P_CP, -1); pv_r = pv_b[bi : bi + 1].expand(K, P_CP)
                    scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(dev), torch.from_numpy(pp_np).to(dev), cphys, ms_t[:, 0])
                    sccp += float(wq4[bi]) * scc.float().cpu().numpy()
                cp_out[mid] = {s: (float(sccp[i]) if vg[i] else None) for i, s in enumerate(cs)}
        del gnet, gck, cphead, cpck; torch.cuda.empty_cache()
        _save_pq(path_v7cp, cp_out, "v7cp_cv")
        print(f"[tof2k] v7cp_cv: {len(cp_out)} mols in {time.time()-t1:.1f}s", flush=True)

    # 4. V11 (Pure FP32)
    path_v11 = OUT_DIR / "tof2k_v11_cv.parquet"
    if not path_v11.is_file():
        t1 = time.time()
        v11_out = {}
        ck = torch.load(QROOT / "jnliang_v11_isomercross/best_validation_v11_isomercross.pt", map_location=dev, weights_only=False)
        net = v11k.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(dev).float().eval()
        net.load_state_dict(ck["state_dict"], strict=True)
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
                gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
                vg = [gcache.get(s) is not None for s in cs]
                if sum(vg) < 2:
                    continue
                K = len(cs)
                sel = v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
                sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
                pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                mpl = max(int(pk["pk_valid"].sum()), 1)
                sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(dev) for k, v in pk.items()}
                gb = v6k.collate_graphs(gs, dev)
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
                lg11, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
                sc11 = lg11[0].float().cpu().numpy()
                v11_out[mid] = {s: (float(sc11[i]) if (vg[i] and math.isfinite(float(sc11[i]))) else None) for i, s in enumerate(cs)}
        del net, ck; torch.cuda.empty_cache()
        _save_pq(path_v11, v11_out, "v11_cv")
        print(f"[tof2k] v11_cv: {len(v11_out)} mols in {time.time()-t1:.1f}s", flush=True)

    print(f"[tof2k 4P] ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
