#!/usr/bin/env python3
"""
P2 Zero-W1 Evaluation Battery — World 3 `CV5.0` (n=1,101, 0.0% D2/DNX/S22 leakage, ZERO W1, ZERO BT-4!).
Runs REAL GPU Per-CE `D2+DNX` fishing from `v2_pool + LOTUS` + REAL GPU `2xS22-NP384` scoring on fished
candidates, and evaluates pure-downstream `TD_max1` / `TD_max3` rescue directly on top of `CV5.0` Top-25
(0 Rank-1 flips, kept incumbents order 100% preserved, ZERO W1, ZERO BT-4!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, sha256_file
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra, run_d2_dnx_per_spectrum
from scripts.eval_s34_pillar1_production_tail_rescue_3world import fish_from_v2pool_and_lotus
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
from src.s32_listwise_mrr import _strict_vec, _strict_z
from src.s34_downstream_rescue import SafeTautScoreKey
from src.wave10_pubchem_d2_dnx import _isolated_v4_casmi

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
V4CODE = ASSETS / "casmi26-v4b-models/code"
POOL_DIR = ASSETS / "casmi26-v2-pool"
S22_S1 = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2 = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"
OUT_JSON = ROOT / "experiments/s34_research/s34b_p2_cv50_zero_w1_audit.json"


def main():
    t0 = time.time()
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    _, s50, _, cv50_specs = load_np246_and_cv50_spectra()
    s50 = s50.copy()
    s50["molecule_id"] = s50["molecule_id"].astype(str)

    mids, base_post, base_lbls, base_mrrs, folds = [], {}, {}, {}, {}
    inc_d2, inc_dnx = {}, {}

    for mid, g in s50.groupby("molecule_id", sort=False):
        ms = str(mid)
        if ms not in cv50_specs:
            continue
        g = g.sort_values("fpnet_rank", kind="mergesort")
        mids.append(ms)
        smis = g["smiles"].astype(str).tolist()
        lbls = g["label"].to_numpy(np.int64).tolist()
        base_post[ms] = smis
        base_lbls[ms] = lbls
        base_mrrs[ms] = next((1.0 / (k + 1) for k, y in enumerate(lbls) if y == 1), 0.0)
        folds[ms] = str(g["fold"].iloc[0]) if "fold" in g.columns else "all"

    base_avg = float(np.mean([base_mrrs[m] for m in mids]))
    print(f"[CV5.0 BASE] n={len(mids)} base_fpnet_MRR={base_avg:.5f} (R@25={sum(v>0 for v in base_mrrs.values())}/{len(mids)})", flush=True)

    # Load v2_pool & LOTUS extra
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "mass"])
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
    pool_mass = pool_meta["mass"].to_numpy(np.float64)
    pool_keys = pool_meta["key"].astype(str).to_numpy()
    pool_smis = pool_meta["smiles"].astype(str).to_numpy()
    pool_order = np.argsort(pool_mass, kind="mergesort")
    pool_mass_s = pool_mass[pool_order]

    lot_meta = pd.read_parquet(ROOT / "experiments/s34_research/lotus_extra_meta.parquet", columns=["ik14", "smiles", "mono_mass"])
    lot_fp = np.load(ROOT / "experiments/s34_research/lotus_extra_fp10226.npy", mmap_mode="r")
    lot_mass = lot_meta["mono_mass"].to_numpy(np.float64)
    lot_keys = lot_meta["ik14"].astype(str).str[:14].to_numpy()
    lot_smis = lot_meta["smiles"].astype(str).to_numpy()
    lot_order = np.argsort(lot_mass, kind="mergesort")
    lot_mass_s = lot_mass[lot_order]

    # Run ONE GPU pass Per-CE D2+DNX on all CV5.0 spectra & fish from v2_pool + LOTUS!
    res_gpu = run_d2_dnx_per_spectrum({m: cv50_specs[m] for m in mids}, device="cuda")
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem as v4_chem
        fish_m, d2_f, dnx_f, fstats = fish_from_v2pool_and_lotus(
            mids, base_post, cv50_specs, res_gpu,
            pool_mass_s, pool_order, pool_keys, pool_smis, pool_fp,
            lot_mass_s, lot_order, lot_keys, lot_smis, lot_fp,
            v4_chem, k_fish=12, ppm=10.0,
        )
        # Also score incumbents on exact same d2_prod & dnx_hyb scale!
        bits = np.load(POOL_DIR / "fp_bits.npy")
        uniq_inc = sorted({s for m in mids for s in base_post[m]})
        fp_inc_map = {}
        for s in uniq_inc:
            try:
                rf = v4_chem.raw_fingerprint(s)
                if rf is not None:
                    fp_inc_map[s] = rf[bits].astype(np.float32)
            except Exception:
                pass

    a42, a13 = res_gpu["a42"], res_gpu["a1337"]
    with torch.inference_mode():
        for m in mids:
            cs = [s for s in base_post[m] if s in fp_inc_map]
            if not cs or m not in res_gpu["by_mid"]:
                inc_d2[m], inc_dnx[m] = {}, {}
                continue
            FP = np.stack([fp_inc_map[s] for s in cs], axis=0)
            tfp = torch.from_numpy(FP).cuda()
            M42 = a42.encode_mol(tfp).cpu().numpy()
            M13 = a13.encode_mol(tfp).cpu().numpy()
            info = res_gpu["by_mid"][m]
            si, mi = info["s_idx"], info["m_idx"]
            Zs_i, Zm_i = res_gpu["Zs"][si], res_gpu["Zm"][mi]
            d2_s = (Zs_i @ FP.T) - np.logaddexp(0.0, Zs_i).sum(axis=1, keepdims=True)
            d2_m = (Zm_i @ FP.T) - np.logaddexp(0.0, Zm_i).sum(axis=1, keepdims=True)
            d2_p = 0.5 * (d2_s.mean(axis=0) + d2_m.mean(axis=0))
            dnx_s = 0.5 * (res_gpu["Ns42_s"][si] @ M42.T + res_gpu["Ns13_s"][si] @ M13.T)
            dnx_m = 0.5 * (res_gpu["Ns42_m"][mi] @ M42.T + res_gpu["Ns13_m"][mi] @ M13.T)
            dnx_h = 0.5 * (dnx_m.mean(axis=0) + dnx_s.mean(axis=0))
            inc_d2[m] = dict(zip(cs, d2_p.tolist()))
            inc_dnx[m] = dict(zip(cs, dnx_h.tolist()))
    del res_gpu; torch.cuda.empty_cache()

    print(f"[CV5.0 FISH] {fstats}", flush=True)

    # Score fished candidates with REAL 2xS22-NP384!
    # Convert cv50_specs dicts to SimpleNamespace rows expected by score_molecules_xphys_fwd_multi
    from types import SimpleNamespace
    spec_rows = {
        m: [
            SimpleNamespace(
                ms2_mzs=s["mz"],
                ms2_normalized_intensities=s["it"],
                precursor_mz=s["prec"],
                adduct=s["adduct"],
                ionization_mode=("positive" if s["mode"] == 1 else "negative"),
                collision_energy_ev=s["ce"],
            )
            for s in cv50_specs[m]
        ]
        for m in mids
    }
    nonempty_fish = {m: cs for m, cs in fish_m.items() if cs}
    union_cands = {m: list(dict.fromkeys(base_post[m] + nonempty_fish[m])) for m in nonempty_fish}
    m1, _ = load_s20_xphys_model(S22_S1, device="cuda")
    m2, _ = load_s20_xphys_model(S22_S2, device="cuda")
    fwd_l, _ = score_molecules_xphys_fwd_multi({m: spec_rows[m] for m in nonempty_fish}, union_cands, [m1, m2], device="cuda", max_specs_fwd=12)
    s22_1_u_all, s22_2_u_all = fwd_l[0], fwd_l[1]
    del m1, m2; torch.cuda.empty_cache()

    sk = SafeTautScoreKey(64, 64)
    from rdkit import Chem
    _ik_cache = {}
    def ik14(s: str) -> str:
        v = _ik_cache.get(s)
        if v is None:
            m = Chem.MolFromSmiles(s)
            v = Chem.MolToInchiKey(m)[:14] if m is not None else ""
            _ik_cache[s] = v
        return v

    # Collect polarity & exact_mass for slice breakdown
    pol_by_m = s50.groupby("molecule_id")["polarity"].first().to_dict()
    mass_by_m = s50.groupby("molecule_id")["exact_mass"].first().to_dict()

    out = {"n_eval": len(mids), "base_mrr": round(base_avg, 5), "fish_stats": fstats, "configs": {}}

    for cname, max_rep, mg, shuf, med_guard in [
        ("CV50_TD_max1_2of2_m08",     1, 0.80, False, False),
        ("CV50_TD_max1_2of2_m10",     1, 1.00, False, False),
        ("CV50_TD_max2_2of2_m10",     2, 1.00, False, False),
        ("CV50_TD_max3_2of2_m10",     3, 1.00, False, False),
        ("CV50_TD_max1_2of2_m10_med", 1, 1.00, False, True),
        ("CV50_TD_max3_2of2_m10_med", 3, 1.00, False, True),
        ("CV50_SHUF_max3_m10",        3, 1.00, True,  False),
    ]:
        rng = np.random.default_rng(42)
        diffs, d_ex, d_mi = [], [], []
        slice_d = {"pos": [], "neg": [], "dual": [], "test_mw_245_460": []}
        fold_d = {}
        nW = nL = resc = disp = chg = r1_chg = 0
        for ms in mids:
            cur25 = list(base_post[ms]); K = len(cur25); had_t = (base_mrrs[ms] > 0.0)
            f_smis = nonempty_fish.get(ms, [])
            if not f_smis or K < 6:
                d = 0.0
            else:
                s22_1_u = s22_1_u_all.get(ms, {})
                s22_2_u = s22_2_u_all.get(ms, {})
                d2_u = {**inc_d2[ms], **d2_f.get(ms, {})}
                dnx_u = {**inc_dnx[ms], **dnx_f.get(ms, {})}
                cur_sks = {sk(s) for s in cur25 if sk(s)}
                vf, seen = [], set(cur_sks)
                for s in f_smis:
                    ks = sk(s)
                    if ks and ks not in seen and all(s in dd and dd[s] is not None and np.isfinite(dd[s]) for dd in (s22_1_u, s22_2_u, d2_u, dnx_u)):
                        seen.add(ks); vf.append(s)
                if not vf:
                    d = 0.0
                else:
                    union = cur25 + vf
                    def fz(ds):
                        zs = [_strict_z(_strict_vec(dd, union)[0])[0] for dd in ds if _strict_vec(dd, union)[1]]
                        return np.mean(zs, axis=0) if len(zs) == len(ds) else None
                    zx, zd = fz([s22_1_u, s22_2_u]), fz([d2_u, dnx_u])
                    if zx is None or zd is None:
                        d = 0.0
                    else:
                        if shuf and len(vf) >= 2:
                            perm = rng.permutation(len(vf))
                            zx[K:] = zx[K:][perm]; zd[K:] = zd[K:][perm]
                        ev = 0.55 * zx + 0.45 * zd
                        cut = max(1, K - 3)
                        picked = []
                        for j in np.argsort(-ev[K:], kind="stable"):
                            u = K + int(j)
                            if zx[u] > zx[cut:K].min() and zd[u] > zd[cut:K].min() and ev[u] >= ev[cut:K].min() + mg:
                                picked.append((union[u], u))
                            if len(picked) == max_rep: break
                        if not picked:
                            d = 0.0
                        else:
                            chg += 1
                            fin = list(cur25[: K - len(picked)])
                            idx_m = {s: i for i, s in enumerate(union)}
                            for s_new, u in picked:
                                ins = len(fin)
                                for pos in range(1, len(fin)):
                                    ii = idx_m[fin[pos]]
                                    if not (zx[u] > zx[ii] and zd[u] > zd[ii] and ev[u] > ev[ii] + mg):
                                        continue
                                    if med_guard:
                                        rest = [idx_m[s] for s in fin[pos:]]
                                        if not (zx[u] > float(np.median(zx[rest])) and zd[u] > float(np.median(zd[rest])) and ev[u] > float(np.median(ev[rest])) + mg):
                                            continue
                                    ins = pos; break
                                fin.insert(ins, s_new)
                            fin = fin[:K]
                            if fin[0] != cur25[0]: r1_chg += 1
                            orig_t = {cur25[i] for i, y in enumerate(base_lbls[ms]) if y == 1}
                            flbl = [1 if (s in orig_t or ik14(s) == ms[:14]) else 0 for s in fin]
                            m_new = next((1.0 / (k + 1) for k, y in enumerate(flbl) if y == 1), 0.0)
                            if (not had_t) and m_new > 0: resc += 1
                            if had_t and m_new == 0: disp += 1
                            d = m_new - base_mrrs[ms]
            diffs.append(d)
            if had_t: d_ex.append(d)
            else: d_mi.append(d)
            p_k = str(pol_by_m.get(ms, ""))
            if p_k in slice_d: slice_d[p_k].append(d)
            mw_v = float(mass_by_m.get(ms, 0.0))
            if 245.0 <= mw_v <= 460.0: slice_d["test_mw_245_460"].append(d)
            fold_d.setdefault(folds[ms], []).append(d)
            if d > 1e-9: nW += 1
            elif d < -1e-9: nL += 1
        da = np.asarray(diffs, float)
        br = np.random.default_rng(123)
        boots = da[br.integers(0, len(da), size=(4000, len(da)))].mean(axis=1)
        ci = [round(float(np.quantile(boots, 0.025)), 5), round(float(np.quantile(boots, 0.975)), 5)]
        p_pos = round(float(np.mean(boots > 0.0)), 4)
        slices = {k: round(float(np.mean(v)), 5) for k, v in slice_d.items() if v}
        f_out = {k: round(float(np.mean(v)), 5) for k, v in sorted(fold_d.items()) if v}
        rec = dict(mrr=round(base_avg + float(da.mean()), 5), dmrr=round(float(da.mean()), 5), ci95=ci, p_pos=p_pos, ex=round(float(np.mean(d_ex)), 5), mi=round(float(np.mean(d_mi)), 5), W=nW, L=nL, resc=resc, disp=disp, r1_chg=r1_chg, chg=chg, slices=slices, folds=f_out)
        out["configs"][cname] = rec
        print(f"  {cname:26s} | MRR={rec['mrr']:.5f} ({rec['dmrr']:+.5f}, CI={ci}, p={p_pos:.3f}) | ex={rec['ex']:+.5f} | {nW:2d}W/{nL:2d}L +{resc}/-{disp} chg={chg:3d}", flush=True)

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
