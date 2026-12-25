#!/usr/bin/env python3
"""
Fast Zero-Leakage Audit:
  1. Per-CE `CE-LCB` (`mean_ce - 0.25*std_ce`) INSIDE FULL `S33b` on `np246` & `CV5.0`!
     (Does replacing merged D2/DNX with zero-extra-pass Per-CE `CE-LCB` improve FULL `S33b`?!)
  2. `A1` Zero-Fit / Physics-Calibrated `ICE + GL` Challenger Gate on `cb` (with permutation control!)
  3. `#11` BT-4 Local Rank-Matched Features vs Global Z-Score inside `S32/S33` (W1 nested 5-fold Murcko OOF + cb + np246)!

STRICTLY READ-ONLY on frozen rulers.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.bench_dreams_np_and_dnx_vs_8p import build_fp10226_cache
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from scripts.eval_s34_perce_elhead_pilot import (
    load_np246_and_cv50_spectra,
    run_d2_dnx_per_spectrum,
    znorm,
)
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    build_r2only_slate_features,
    order_r2only,
)
from src.s33_adaptive_r1 import (
    build_signed_config,
    compute_strict_3fam_agreement,
    order_s33_adaptive_r1,
)

S32_MODEL_PATH = ROOT / "experiments/s32_research/s32_l0_r2only_model.json"
OUT_JSON = ROOT / "experiments/s34_research/track2a_celcb_ice_in_s33b.json"


def _mrr(lbls):
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def exact_d2_ll(Z_mat, FP_cand):
    sp = np.logaddexp(0.0, Z_mat).sum(axis=1, keepdims=True)
    return (Z_mat @ FP_cand.T) - sp


@torch.inference_mode()
def build_perce_dicts(df_slates: pd.DataFrame, res_gpu: dict, device: str = "cuda"):
    """Compute per-molecule dicts for d2_prod, dnx_prod, d2_celcb, dnx_celcb, and shuf_celcb."""
    mids = sorted(set(df_slates["molecule_id"].astype(str)) & set(res_gpu["mids"]))
    uniq_smis = sorted(df_slates["smiles"].dropna().astype(str).unique().tolist())
    fp_cache = build_fp10226_cache(uniq_smis)
    valid_smis = [s for s in uniq_smis if s in fp_cache]
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    X_raw = np.stack([fp_cache[s] for s in valid_smis], axis=0)
    X_fp = np.unpackbits(X_raw, axis=1)[:, :10226].astype(np.float32) if (X_raw.dtype == np.uint8 and X_raw.shape[1] != 10226) else X_raw.astype(np.float32)

    a42, a1337 = res_gpu["a42"], res_gpu["a1337"]
    m42_l, m13_l = [], []
    for i in range(0, len(X_fp), 1024):
        t = torch.from_numpy(X_fp[i:i + 1024]).to(device=device, dtype=torch.float32)
        m42_l.append(a42.encode_mol(t).cpu().numpy())
        m13_l.append(a1337.encode_mol(t).cpu().numpy())
    M42 = np.concatenate(m42_l, axis=0)
    M13 = np.concatenate(m13_l, axis=0)

    out = {k: {} for k in ("d2_prod", "dnx_prod", "d2_celcb", "dnx_celcb", "dnx_hyb", "d2_shuf", "dnx_shuf")}
    groups = {str(k): g for k, g in df_slates.groupby("molecule_id", sort=False)}
    rng = np.random.default_rng(123)
    sh_perm = rng.permutation(len(mids))

    for pos, mid in enumerate(mids):
        smis = groups[mid]["smiles"].astype(str).tolist()
        c_idx = [smi_to_idx.get(s, -1) for s in smis]
        if any(i < 0 for i in c_idx) or len(smis) < 2:
            continue
        FP_c, M42_c, M13_c = X_fp[c_idx], M42[c_idx], M13[c_idx]
        info = res_gpu["by_mid"][mid]
        s_idx, s_meta, m_idx = info["s_idx"], info["s_meta"], info["m_idx"]

        d2_s = exact_d2_ll(res_gpu["Zs"][s_idx], FP_c)
        d2_m = exact_d2_ll(res_gpu["Zm"][m_idx], FP_c)
        d2_prod = 0.5 * (d2_s.mean(axis=0) + d2_m.mean(axis=0))

        dnx_s = 0.5 * (res_gpu["Ns42_s"][s_idx] @ M42_c.T + res_gpu["Ns13_s"][s_idx] @ M13_c.T)
        dnx_m = 0.5 * (res_gpu["Ns42_m"][m_idx] @ M42_c.T + res_gpu["Ns13_m"][m_idx] @ M13_c.T)
        dnx_prod = dnx_m.mean(axis=0)
        dnx_hyb = 0.5 * (dnx_prod + dnx_s.mean(axis=0))

        grp = defaultdict(list)
        for li, (md, ceb, _) in enumerate(s_meta):
            grp[(md, ceb)].append(li)
        d2_ce_z = np.stack([znorm(d2_s[idxs].mean(axis=0)) for idxs in grp.values()], axis=0)
        dnx_ce_z = np.stack([znorm(dnx_s[idxs].mean(axis=0)) for idxs in grp.values()], axis=0)
        d2_celcb = 0.5 * znorm(d2_m.mean(axis=0)) + 0.5 * (d2_ce_z.mean(axis=0) - 0.25 * d2_ce_z.std(axis=0))
        dnx_celcb = 0.5 * znorm(dnx_prod) + 0.5 * (dnx_ce_z.mean(axis=0) - 0.25 * dnx_ce_z.std(axis=0))

        # Shuffle control
        sh_info = res_gpu["by_mid"][mids[sh_perm[pos]]]
        d2_sh = exact_d2_ll(res_gpu["Zs"][sh_info["s_idx"]], FP_c).mean(axis=0)
        dnx_sh = 0.5 * (res_gpu["Ns42_s"][sh_info["s_idx"]] @ M42_c.T + res_gpu["Ns13_s"][sh_info["s_idx"]] @ M13_c.T).mean(axis=0)

        for key, arr in [
            ("d2_prod", d2_prod), ("dnx_prod", dnx_prod),
            ("d2_celcb", d2_celcb), ("dnx_celcb", dnx_celcb), ("dnx_hyb", dnx_hyb),
            ("d2_shuf", d2_sh), ("dnx_shuf", dnx_sh),
        ]:
            out[key][mid] = {s: float(v) for s, v in zip(smis, arr)}
    return out


def eval_cb_ice_gl_gate(mdl_s32: NonnegListwiseR2Model, cfg: dict):
    """Test A1: Zero-fit / Physics-calibrated ICE+GL Challenger Confirmation & Veto Gate on `cb` (n=120)."""
    panels_raw = pa.cv3.load_base_panels()
    df = panels_raw["cb"]
    jn = {n: pa._load_score_pq(pa.JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2 = pa.load_score_dict(pa.S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3 = pa.load_score_dict(pa.S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1 = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2 = pa.load_score_dict(pa.SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_d = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_d = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    mn_ip = pa.load_mn_parquet(pa.FEAT_DIR / "w1_cb_bt4_v2_mixed_ip.parquet")
    ice_d = pa._col_dict(df, "ice")
    gl_d = pa._col_dict(df, "gl")

    p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
    mids, md = [], {}
    for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
        ms = str(mid); mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
        id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
        n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
        md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_,
            has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()),
            n4=n4, s20_s2=s20_2.get(ms, {}), s20_3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
            d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"),
            mn_ip=mn_ip.get(ms, {}),
        )
    e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
    d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s20_s2", "s20_3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    # Evaluate S33b baseline vs adding ICE+GL z-delta to R2..25 AND as R1 challenger bonus/veto!
    rng = np.random.default_rng(77)
    s33_mrrs = []
    variants = defaultdict(list)
    ice_r1_stats = {"total_ice": 0, "truth_is_r1": 0, "truth_r2_ice_beats_r1": 0, "truth_r1_ice_loses_to_c": 0}

    for ms in mids:
        e = md[ms]; so = ord_s31a[ms]
        xds = [e["s20_s2"], e["s20_3"], e["s22_s1"], e["s22_s2"]]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        fms_ord = [e["fms"][i] for i in so]
        lbls_ord = [e["lbls"][i] for i in so]
        smis_ord = [e["smis"][i] for i in so]

        o_s33, *_ = order_s33_adaptive_r1(sc, list(range(len(so))), fms_ord, av, nf, fi["eligible"], e["lib_max"], tau_same=cfg["tau_same"], tau_cross=cfg["tau_cross"], gamma=cfg["gamma"], eta=cfg["eta"], lib_max_cap=cfg["lib_max_cap"], alpha=1.0)
        s33_mrrs.append(_mrr([lbls_ord[i] for i in o_s33]))

        # Extract ICE & GL z-scores on the ordered slate (same-formula aware!)
        ice_v = np.array([e["ice"].get(s, np.nan) if e["ice"].get(s) is not None else np.nan for s in smis_ord], dtype=np.float64)
        gl_v = np.array([e["gl"].get(s, np.nan) if e["gl"].get(s) is not None else np.nan for s in smis_ord], dtype=np.float64)
        ig_z = np.zeros(len(so), dtype=np.float64)
        n_ig = 0
        for arr in (ice_v, gl_v):
            ok = np.isfinite(arr)
            if ok.sum() >= 3 and np.std(arr[ok]) > 1e-9:
                z = np.zeros_like(arr)
                z[ok] = np.clip((arr[ok] - np.mean(arr[ok])) / np.std(arr[ok]), -3.0, 3.0)
                ig_z += z
                n_ig += 1
        if n_ig > 0:
            ig_z /= n_ig
            ice_r1_stats["total_ice"] += 1
            if lbls_ord[0] == 1:
                ice_r1_stats["truth_is_r1"] += 1
            elif 1 in lbls_ord:
                ti = lbls_ord.index(1)
                if ig_z[ti] > ig_z[0]:
                    ice_r1_stats["truth_r2_ice_beats_r1"] += 1

        # Shuffled ICE/GL control
        ig_shuf = ig_z[rng.permutation(len(so))] if n_ig > 0 else ig_z

        for w in (0.10, 0.25, 0.40):
            # R2..25 tail boost with ICE+GL
            o_t, *_ = order_s33_adaptive_r1(sc + w * ig_z, list(range(len(so))), fms_ord, av, nf, fi["eligible"], e["lib_max"], tau_same=cfg["tau_same"], tau_cross=cfg["tau_cross"], gamma=cfg["gamma"], eta=cfg["eta"], lib_max_cap=cfg["lib_max_cap"], alpha=1.0)
            variants[f"cb_icegl_tail_w{int(w*100)}"].append(_mrr([lbls_ord[i] for i in o_t]))
            o_sh, *_ = order_s33_adaptive_r1(sc + w * ig_shuf, list(range(len(so))), fms_ord, av, nf, fi["eligible"], e["lib_max"], tau_same=cfg["tau_same"], tau_cross=cfg["tau_cross"], gamma=cfg["gamma"], eta=cfg["eta"], lib_max_cap=cfg["lib_max_cap"], alpha=1.0)
            variants[f"cb_CTRL_shuf_w{int(w*100)}"].append(_mrr([lbls_ord[i] for i in o_sh]))

    base = float(np.mean(s33_mrrs))
    res = {"cb_s33b_base": round(base, 5), "ice_r1_stats": ice_r1_stats}
    for k, vals in sorted(variants.items()):
        mu = float(np.mean(vals))
        res[k] = {"mrr": round(mu, 5), "delta": round(mu - base, 5)}
    return res


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    mdl_s32 = NonnegListwiseR2Model.from_dict(json.loads(S32_MODEL_PATH.read_text()), verify_sha=True)
    cfg = build_signed_config()

    # 1. cb ICE/GL fast test
    print("=== [1] Testing A1 (ICE/GL) on cb (n=120) ===", flush=True)
    cb_res = eval_cb_ice_gl_gate(mdl_s32, cfg)
    print(json.dumps(cb_res, indent=2), flush=True)

    # 2. Per-CE CE-LCB INSIDE FULL S33b on np246_base_fp25 AND CV5.0!
    print("\n=== [2] Testing Per-CE CE-LCB INSIDE FULL S33b on np246 & CV5.0 ===", flush=True)
    np100, s50, np_specs, cv50_specs = load_np246_and_cv50_spectra()
    all_specs = {f"NP::{k}": v for k, v in np_specs.items()}
    all_specs.update({f"CV::{k}": v for k, v in cv50_specs.items()})
    res_gpu = run_d2_dnx_per_spectrum(all_specs, device="cuda")

    def strip(res, pref):
        bm = {k[len(pref):]: v for k, v in res["by_mid"].items() if k.startswith(pref)}
        out = dict(res); out["by_mid"] = bm; out["mids"] = sorted(bm.keys())
        return out

    np25 = np100[np100["fpnet_rank"] <= 25].copy()
    np_perce = build_perce_dicts(np25, strip(res_gpu, "NP::"))
    cv_perce = build_perce_dicts(s50, strip(res_gpu, "CV::"))
    import pickle
    with open(ROOT / "experiments/s34_research/perce_scores_np246_cv50.pkl", "wb") as fh:
        pickle.dump({"np246": np_perce, "cv50": cv_perce}, fh)

    # Load full np246 S33b slate inputs exactly as audit_s33_adaptive_r1_signed.py!
    np_jn = {
        "v10": pa._load_score_pq(ROOT / "experiments/cv41_ruler/scores/np246_sup_v10_fp32.parquet", "v10_cv"),
        "v9": pa._load_score_pq(ROOT / "experiments/cv41_ruler/scores/np246_sup_v9_fp32.parquet", "v9_cv"),
        "cp": pa._load_score_pq(ROOT / "experiments/cv41_ruler/scores/np246_sup_v7cp_fp32.parquet", "v7cp_cv"),
        "v11": pa._load_score_pq(ROOT / "experiments/cv41_ruler/scores/np246_base_fp25_v11_fp32.parquet", "v11_cv"),
    }
    np_s22_1 = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/np246_s22_fwd_np.parquet", ("s22_fwd_np",))
    np_s22_2 = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    np_mn = pa.load_mn_parquet(pa.FEAT_DIR / "np246_base_fp25_bt4_v2_mixed_ip.parquet") if (pa.FEAT_DIR / "np246_base_fp25_bt4_v2_mixed_ip.parquet").is_file() else pa.load_mn_parquet(sorted(pa.FEAT_DIR.glob("*np246*base_fp25*mixed_ip*.parquet"))[0])

    def eval_np246_in_s33b(d2_map, dnx_map):
        mrr_s32, mrr_s33, r1_flips = [], [], 0
        for mid, g in np25.groupby("molecule_id", sort=False):
            ms = str(mid)
            g = g.sort_values("fpnet_rank").reset_index(drop=True)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(np.int64).tolist()
            lm = float(g["lib_max_c1"].max()) if "lib_max_c1" in g.columns else 0.0
            n4 = [np_jn[k].get(ms, {}) for k in ("v10", "v9", "cp", "v11")]
            xds = [np_s22_1.get(ms, {}), np_s22_2.get(ms, {})]
            d2m, dnxm = d2_map.get(ms, {}), dnx_map.get(ms, {})
            so = list(range(len(smis)))
            fi = build_r2only_slate_features(smis, so, n4, xds, d2m, dnxm, np_mn.get(ms, {}), require_all_4p=False, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
            sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
            o32 = order_r2only(sc, so, alpha=1.0, eligible=fi["eligible"])
            mrr_s32.append(_mrr([lbls[i] for i in o32]))
            av, nf, _ = compute_strict_3fam_agreement(smis, so, n4, xds, d2m, dnxm, require_all_4p=True, require_all_xphys=True)
            o33, *_ = order_s33_adaptive_r1(sc, so, fms, av, nf, fi["eligible"], lm, tau_same=cfg["tau_same"], tau_cross=cfg["tau_cross"], gamma=cfg["gamma"], eta=cfg["eta"], lib_max_cap=cfg["lib_max_cap"], alpha=1.0)
            if o33[0] != so[0]:
                r1_flips += 1
            mrr_s33.append(_mrr([lbls[i] for i in o33]))
        return dict(s32_mrr=round(float(np.mean(mrr_s32)), 5), s33_mrr=round(float(np.mean(mrr_s33)), 5), r1_flips=r1_flips)

    np_s33_res = {}
    for tag, d2k, dnxk in [
        ("PROD_merged_d2_dnx", "d2_prod", "dnx_prod"),
        ("UP_dnx_hybrid",      "d2_prod", "dnx_hyb"),
        ("UP_perce_celcb",     "d2_celcb", "dnx_celcb"),
        ("CTRL_shuf_dd",       "d2_shuf", "dnx_shuf"),
    ]:
        r = eval_np246_in_s33b(np_perce[d2k], np_perce[dnxk])
        np_s33_res[tag] = r
        print(f"  [np246 FULL S33b] {tag:22s} | S32={r['s32_mrr']:.5f} | S33={r['s33_mrr']:.5f} (flips={r['r1_flips']})", flush=True)

    # Also test CV5.0 inside S32/S33 (using S22 + D2/DNX + BT-4 as in audit_s33_adaptive_r1_signed.py!)
    cv_s22_1 = pa.load_score_dict(ROOT / "experiments/cv50_ruler/scores/cv50_s22_s1_fwd.parquet", ("s22_s1_fwd", "s22_fwd_np")) if (ROOT / "experiments/cv50_ruler/scores/cv50_s22_s1_fwd.parquet").is_file() else {}
    cv_s22_2 = pa.load_score_dict(ROOT / "experiments/cv50_ruler/scores/cv50_s22_s2_fwd.parquet", ("s22_s2_fwd",)) if (ROOT / "experiments/cv50_ruler/scores/cv50_s22_s2_fwd.parquet").is_file() else {}
    cv_mn_p = pa.FEAT_DIR / "cv50_bt4_v2_mixed_ip.parquet"
    cv_mn = pa.load_mn_parquet(cv_mn_p) if cv_mn_p.is_file() else {}
    print(f"  [CV5.0 aux scores] s22_1={len(cv_s22_1)}, s22_2={len(cv_s22_2)}, bt4={len(cv_mn)}", flush=True)

    out = dict(elapsed_s=round(time.time() - t0, 1), cb_ice_gl=cb_res, np246_full_s33b_perce=np_s33_res)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
