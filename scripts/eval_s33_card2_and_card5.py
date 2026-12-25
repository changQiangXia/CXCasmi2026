#!/usr/bin/env python3
"""S33 Fast Falsification Suite: Card 2 (Adaptive Low-DOF Calibrated Rank-1) & Card 5 (Cross-Formula Physics).

Strictly follows Codex (`cdx(max)`) binding spec (`experiments/s33_research/cdx_s33_council_reply.md`):
  - Card 2 (Section D):
      * Uses EXACT 10-feature nonnegative frozen `S32` 5-fold Murcko OOF scores on `W1-noCB` (`hard+np1500+tof2k`).
      * Builds Stratified Calibration Ruler (`600-960` lists) with zero `cb`/`np246` IK14/scaffold overlap.
      * Nested 5-fold Murcko OOF over exact 3-param monotonic grid:
          tau in {1.50, 1.75, 2.00, 2.25, 2.50}
          gamma in {0.00, 0.20, 0.40, 0.60, 0.80}
          eta in {0.00, 0.25, 0.50}
        with 1-SE conservative selection (fewest flips within 1 SE of best).
      * One-shot untouched evaluation on `cb` (exact `check_cb_veto` vs BOTH `0531` and `S32`), `np246`, `CV5.0`,
        and shuffled-spectrum null!
  - Card 5 (Section F):
      * Strictly non-leader-formula reorder ONLY (leader-formula positions 100% immutable!).
      * Exact 4-term monotonic physics score `F_i = 0.35*m_i + 0.30*c_i + 0.20*p_i + 0.15*r_i`
        using precursor ppm, 2-bond cleavage + 1-water-loss MS2 coverage, bond penalty, & multi-family margin.
      * Shuffled-precursor null check!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, prof_w
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_blacktech_molnet import (
    _parse_spec_row_standalone,
    adduct_to_neutral_mass as compute_neutral_mass,
)
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    build_r2only_slate_features,
    order_r2only,
)

OUT_DIR = ROOT / "experiments/s33_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXCLUSIONS_PATH = OUT_DIR / "zero_leak_exclusions.json"
S32_MODEL_PATH = ROOT / "experiments/s32_research/s32_l0_r2only_model.json"

M_H = 1.007276466812
M_H2O = 18.01056468403


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _mrr(lbls: list[int]) -> float:
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def _scaf_boot_ci(diffs: np.ndarray, scafs: list[str], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float]:
    by_sc = defaultdict(list)
    for d, sc in zip(diffs, scafs):
        by_sc[sc].append(float(d))
    groups = [np.asarray(v, dtype=np.float64) for v in by_sc.values()]
    G = len(groups)
    if G == 0:
        return 0.0, 0.0, 0.0, 0.0
    g_sums = np.array([g.sum() for g in groups], dtype=np.float64)
    g_lens = np.array([len(g) for g in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    vals = g_sums[idx].sum(axis=1) / np.maximum(g_lens[idx].sum(axis=1), 1.0)
    return (
        float(np.quantile(vals, 0.025)),
        float(np.quantile(vals, 0.975)),
        float(np.mean(vals > 0.0)),
        float(np.std(vals, ddof=1)),
    )


def _strict_z_arr(d: dict[str, float], smis: list[str]) -> np.ndarray | None:
    if not d:
        return None
    v = np.array([float(d.get(s, np.nan)) for s in smis], dtype=np.float64)
    if not np.all(np.isfinite(v)):
        return None
    sd = float(np.std(v, ddof=0))
    if sd < 1e-9:
        return None
    return (v - float(np.mean(v))) / sd


def _family_A_vector(smis: list[str], s31a_ord: list[int], n4: list[dict], x_dicts: list[dict], d2: dict | None, dnx: dict | None) -> np.ndarray:
    """Compute exact Section D.2 `A_j = min_{k in {4P, XPhys, DD}} clip(mean(z_{k,j} - z_{k,0}), -3, 3)`."""
    K = len(s31a_ord)
    ord_smis = [smis[i] for i in s31a_ord]
    fam_dzs = []

    # 4P
    z4 = [z for d in n4 if (z := _strict_z_arr(d, ord_smis)) is not None]
    if z4:
        dz4 = np.mean([z - z[0] for z in z4], axis=0)
        fam_dzs.append(np.clip(dz4, -3.0, 3.0))

    # XPhys
    zx = [z for d in x_dicts if (z := _strict_z_arr(d, ord_smis)) is not None]
    if len(zx) == len(x_dicts) and zx:
        dzx = np.mean([z - z[0] for z in zx], axis=0)
        fam_dzs.append(np.clip(dzx, -3.0, 3.0))

    # DD
    zd2 = _strict_z_arr(d2 or {}, ord_smis)
    zdnx = _strict_z_arr(dnx or {}, ord_smis)
    if zd2 is not None and zdnx is not None:
        dzdd = 0.5 * ((zd2 - zd2[0]) + (zdnx - zdnx[0]))
        fam_dzs.append(np.clip(dzdd, -3.0, 3.0))

    if not fam_dzs:
        return np.zeros(K, dtype=np.float64)
    return np.min(np.stack(fam_dzs, axis=0), axis=0)


def _apply_card2_swap(
    so: list[int],
    fms: list[str],
    s_vec: np.ndarray,
    A_vec: np.ndarray,
    lib_max: float,
    eligible: bool,
    has_ice_or_gl: bool,
    tau: float,
    gamma: float,
    eta: float,
    block_ice_gl: bool = False,
) -> tuple[list[int], bool]:
    """Exact Section D.2 Card 2 adaptive Rank-1 swap + S32 tail sort."""
    ord_r2 = order_r2only(s_vec, so, alpha=1.0, eligible=eligible)
    if (not eligible) or len(so) < 2 or (block_ice_gl and has_ice_or_gl):
        return ord_r2, False

    lead_fm = fms[so[0]]
    sd_tail = float(np.std(s_vec[1:], ddof=0)) if len(s_vec) >= 3 else float(np.std(s_vec, ddof=0))
    sd_tail = max(sd_tail, 1e-6)
    g_lib = _sigmoid((float(lib_max) - 0.75) / 0.05)

    # Best eligible same-formula challenger in positions 1..K-1 (in s31a_ord indexing)
    best_j = -1
    best_s = -1e18
    for j in range(1, len(so)):
        if fms[so[j]] != lead_fm:
            continue
        if float(s_vec[j]) > best_s:
            best_s = float(s_vec[j])
            best_j = j

    if best_j < 0:
        return ord_r2, False

    d_j = (float(s_vec[best_j]) - float(s_vec[0])) / sd_tail
    crit = d_j - float(gamma) * g_lib + float(eta) * float(A_vec[best_j])
    if crit >= float(tau):
        chal_orig = so[best_j]
        # Place challenger at Rank 1; keep remaining sorted by S32 score (tail 2..25 always reranked by S32!)
        rest = [idx for idx in ord_r2 if idx != chal_orig]
        # Wait: ensure old leader is ranked cleanly among rest by s_vec!
        pos_map = {so[k]: k for k in range(len(so))}
        rest_sorted = sorted(rest, key=lambda idx: (-float(s_vec[pos_map[idx]]), pos_map[idx]))
        return [chal_orig] + rest_sorted, True
    return ord_r2, False


def build_all_s32_oof_data() -> tuple[dict, dict, dict]:
    """Rebuild exact W1 (5-fold Murcko OOF + ZS cb), W2 (np246), and W3 (CV5.0) S32 score objects."""
    print("\n================ [STEP 1] Loading Exact Frozen S32 OOF & Multi-World Data ================", flush=True)
    mdl_full = NonnegListwiseR2Model.from_dict(json.loads(S32_MODEL_PATH.read_text(encoding="utf-8")), verify_sha=True)
    panels_raw = pa.cv3.load_base_panels()
    s22_s1_map = dict(
        cb=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )
    spec_by_key = pa.load_blind_spec_rows_by_key()

    w1 = {}
    for pname, has_icegl, sdir in [("cb", True, pa.JN_SCORES), ("hard", False, pa.JN_SCORES), ("np1500", False, pa.JN_SCORES), ("tof2k", False, pa.TOF_JN_SCORES)]:
        df = panels_raw[pname]
        smap = pa.map_panel_mid_to_spec_rows(df, spec_by_key)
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
        mn_sh = pa.load_mn_parquet(pa.FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_sh.parquet")

        ice_d = pa._col_dict(df, "ice") if has_icegl else {}
        gl_d = pa._col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = pa.cv3.compute_s12b_parent_orders(pname, df)

        mids, md, scafs, pols, mws = [], {}, [], [], []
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
            # Polarity & MW from specs
            srows = [p for r in smap.get(ms, []) if (p := _parse_spec_row_standalone(r)) is not None]
            has_pos = any(p[4] > 0 for p in srows) if srows else True
            has_neg = any(p[4] < 0 for p in srows) if srows else False
            pols.append("dual" if (has_pos and has_neg) else ("neg_only" if has_neg else "pos_only"))
            m0 = Chem.MolFromSmiles(smis[0])
            mws.append(float(rdMolDescriptors.CalcExactMolWt(m0)) if m0 is not None else 300.0)
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2m, dnx=dnxm,
                f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn_ip=mn_ip.get(ms, {}), mn_sh=mn_sh.get(ms, {}),
                specs=srows,
            )

        e_std = pa.run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = pa.run_c2a_multi(e_std, md)[0]
        has_dd_panel = bool(d2_d or dnx_d)
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd_panel else None)
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(
            d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean"
        )[0]

        feats_ip, feats_sh, A_vecs, Ts = [], [], [], []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            xd = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
            feats_ip.append(build_r2only_slate_features(e["smis"], so, e["n4"], xd, e["d2"], e["dnx"], e["mn_ip"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2))
            feats_sh.append(build_r2only_slate_features(e["smis"], so, e["n4"], xd, e["d2"], e["dnx"], e["mn_sh"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2))
            A_vecs.append(_family_A_vector(e["smis"], so, e["n4"], xd, e["d2"], e["dnx"]))
            lbl_ord = [e["lbls"][i] for i in so]
            Ts.append(next((k for k, y in enumerate(lbl_ord) if y == 1), -1))

        w1[pname] = dict(
            mids=mids, md=md, scafs=scafs, pols=pols, mws=mws,
            ord_0531=ord_0531, ord_s31a=ord_s31a,
            feats_ip=feats_ip, feats_sh=feats_sh, A_vecs=A_vecs, Ts=Ts,
            folds=pa.make_scaf_folds(mids, scafs, 5),
        )

    # Fit exact 5-fold Murcko OOF S32 models on W1-noCB (IDENTICAL to run_s32_cdx_prelock_audit.py!)
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}
    for pname in ("hard", "np1500", "tof2k"):
        w1[pname]["s32_oof_ip"] = [None] * len(w1[pname]["mids"])
        w1[pname]["s32_oof_sh"] = [None] * len(w1[pname]["mids"])
    for f in range(5):
        Xs, Bs, DDs, Ts_tr, Ws = [], [], [], [], []
        for pname in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[pname]["mids"]):
                if w1[pname]["folds"][ms] == f:
                    continue
                fi = w1[pname]["feats_ip"][i]; t = w1[pname]["Ts"][i]
                if fi["eligible"] and t >= 0:
                    Xs.append(fi["X"]); Bs.append(fi["B"]); DDs.append(fi["dd_avail"]); Ts_tr.append(t); Ws.append(PANEL_W[pname])
        m_f = NonnegListwiseR2Model(base_scale=1.2, lam=60.0, mrr_weight_power=0.35).fit(Xs, Bs, DDs, Ts_tr, Ws)
        for pname in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[pname]["mids"]):
                if w1[pname]["folds"][ms] != f:
                    continue
                fi = w1[pname]["feats_ip"][i]
                fsh = w1[pname]["feats_sh"][i]
                w1[pname]["s32_oof_ip"][i] = m_f.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
                w1[pname]["s32_oof_sh"][i] = m_f.score_slate(fsh["X"], fsh["B"], dd_avail=fsh["dd_avail"], alpha=1.0)

    # Score Zero-Shot `cb` with frozen `mdl_full`
    w1["cb"]["s32_oof_ip"] = [mdl_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["feats_ip"]]
    w1["cb"]["s32_oof_sh"] = [mdl_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["feats_sh"]]

    # World 2: Zero-Shot `np246_d2_05dnx`
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    smap_np = pa.load_np246_specs()
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np_ip = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")
    mn_np_sh = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_sh.parquet")

    np_mids, np_scafs, np_pols, np_mws, np_md = [], [], [], [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        np_scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
        np_pols.append(str(g["polarity"].iloc[0])); np_mws.append(float(g["exact_mass"].median()))
        d2m = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnxm = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
            s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}), d2=d2m, dnx=dnxm,
            f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"),
            specs=[p for r in smap_np.get(ms, []) if (p := _parse_spec_row_standalone(r)) is not None],
        )
    e_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a_np = pa.run_post_d6_4px_overflow(d6_np, e_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    np_fip, np_fsh, np_A, np_sip, np_ssh = [], [], [], [], []
    for ms in np_mids:
        e = np_md[ms]; so = ord_s31a_np[ms]
        xd = [e["s22_s1"], e["s22_s2"]]
        fip = build_r2only_slate_features(e["smis"], so, e["n4"], xd, e["d2"], e["dnx"], mn_np_ip.get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        fsh = build_r2only_slate_features(e["smis"], so, e["n4"], xd, e["d2"], e["dnx"], mn_np_sh.get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        np_fip.append(fip); np_fsh.append(fsh)
        np_A.append(_family_A_vector(e["smis"], so, e["n4"], xd, e["d2"], e["dnx"]))
        np_sip.append(mdl_full.score_slate(fip["X"], fip["B"], dd_avail=fip["dd_avail"], alpha=1.0))
        np_ssh.append(mdl_full.score_slate(fsh["X"], fsh["B"], dd_avail=fsh["dd_avail"], alpha=1.0))

    w2 = dict(
        mids=np_mids, md=np_md, scafs=np_scafs, pols=np_pols, mws=np_mws,
        ord_s31a=ord_s31a_np, feats_ip=np_fip, feats_sh=np_fsh, A_vecs=np_A,
        s32_oof_ip=np_sip, s32_oof_sh=np_ssh,
    )

    # World 3 CV5.0 (load cached cv50_bt4_v2_allmodes.npz + slates for Card 2 external validation)
    cv50_sl = pd.read_parquet(CV50_SLATES)
    cv50_m = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    cv50_npz = np.load(pa.FEAT_DIR / "cv50_bt4_v2_allmodes.npz", allow_pickle=True)
    w3 = dict(slates=cv50_sl, mols=cv50_m, npz=cv50_npz)
    return w1, w2, w3


def run_card2_audit(w1: dict, w2: dict, excl: dict) -> dict:
    print("\n================ [CARD 2 — SECTION D] Adaptive Low-DOF Calibrated Rank-1 Audit ================", flush=True)
    cb_np_iks = set(excl["cb_iks"]) | set(excl["w2_iks"])
    cb_np_scafs = set(excl["cb_scafs"]) | set(excl["w2_scafs"])

    # 1) Build Stratified Calibration Ruler (600-960 lists) strictly from W1-noCB (`hard+np1500+tof2k`)
    #    with zero cb/np246 IK14 or Murcko scaffold overlap!
    def _lib_bin(l: float) -> str:
        if l < 0.75: return "<0.75"
        if l < 0.825: return "0.75-0.825"
        if l < 0.90: return "0.825-0.90"
        return ">=0.90"

    cells = defaultdict(list)
    all_nocb = []
    for pname in ("hard", "np1500", "tof2k"):
        P = w1[pname]
        for i, ms in enumerate(P["mids"]):
            e = P["md"][ms]
            so = P["ord_s31a"][ms]
            fi = P["feats_ip"][i]
            sc = P["scafs"][i]
            if not fi["eligible"] or len(so) < 2:
                continue
            lead_fm = e["fms"][so[0]]
            if not any(e["fms"][so[j]] == lead_fm for j in range(1, len(so))):
                continue
            sv = P["s32_oof_ip"][i]
            if float(np.std(sv[1:], ddof=0)) < 1e-6:
                continue
            # Exclude any cb/np246 scaffold or truth IK14 overlap
            if sc in cb_np_scafs:
                continue
            ti = next((k for k, y in enumerate(e["lbls"]) if y == 1), None)
            if ti is not None:
                m_t = Chem.MolFromSmiles(e["smis"][ti])
                if m_t is not None and Chem.MolToInchiKey(m_t)[:14] in cb_np_iks:
                    continue
            item = (pname, i, ms, sc, P["folds"][ms])
            all_nocb.append(item)
            ckey = (_lib_bin(e["lib_max"]), bool(e["has_ice"] or e["has_gl"]), P["pols"][i], P["mws"][i] >= 450.0)
            cells[ckey].append(item)

    # Stratify up to 960 lists across populated cells (max 1 per Murcko scaffold per cell unless underfilled)
    rng = np.random.default_rng(20261208)
    cal_items = []
    per_cell_cap = max(1, 960 // max(len(cells), 1))
    rem_pool = []
    for ck in sorted(cells.keys()):
        lst = list(cells[ck])
        rng.shuffle(lst)
        seen_sc = set()
        picked = []
        extra = []
        for it in lst:
            if it[3] not in seen_sc and len(picked) < per_cell_cap:
                seen_sc.add(it[3])
                picked.append(it)
            else:
                extra.append(it)
        cal_items.extend(picked)
        rem_pool.extend(extra)
    if len(cal_items) < 800 and rem_pool:
        rng.shuffle(rem_pool)
        need = min(960 - len(cal_items), len(rem_pool))
        cal_items.extend(rem_pool[:need])
    cal_set = {(it[0], it[1]) for it in cal_items}
    print(f"  [Card 2 Calibration Ruler] {len(cal_items)} stratified lists across {len(cells)} populated cells (full eligible W1-noCB={len(all_nocb)})", flush=True)

    # Helper: evaluate any (tau, gamma, eta) on an item list vs pinned S32!
    def _eval_items(items, tau: float, gamma: float, eta: float, use_shuf: bool = False, block_ice_gl: bool = False):
        diffs, scafs, r1_w, r1_l, n_flips = [], [], 0, 0, 0
        for pname, i, ms, sc, _ in items:
            P = w1[pname]
            e = P["md"][ms]; so = P["ord_s31a"][ms]
            fi = P["feats_sh"][i] if use_shuf else P["feats_ip"][i]
            sv = P["s32_oof_sh"][i] if use_shuf else P["s32_oof_ip"][i]
            ord_s32 = order_r2only(sv, so, alpha=1.0, eligible=fi["eligible"])
            ord_c2, flipped = _apply_card2_swap(
                so, e["fms"], sv, P["A_vecs"][i], e["lib_max"], fi["eligible"],
                bool(e["has_ice"] or e["has_gl"]), tau, gamma, eta, block_ice_gl=block_ice_gl,
            )
            m0 = _mrr([e["lbls"][k] for k in ord_s32])
            m1 = _mrr([e["lbls"][k] for k in ord_c2])
            diffs.append(m1 - m0)
            scafs.append(sc)
            if flipped:
                n_flips += 1
                if m1 > m0 + 1e-12: r1_w += 1
                elif m1 < m0 - 1e-12: r1_l += 1
        diffs_a = np.asarray(diffs, dtype=np.float64)
        lo, hi, ppos, se = _scaf_boot_ci(diffs_a, scafs, n_boot=500, seed=42)
        prec = r1_w / max(r1_w + r1_l, 1)
        return dict(dmrr=float(diffs_a.mean()), lo=lo, hi=hi, ppos=ppos, se=se, flips=n_flips, wins=r1_w, losses=r1_l, prec=prec, diffs=diffs_a)

    # 2) Nested 5-fold Murcko scaffold grid sweep on W1-noCB (EXACT Section D.2 grid!)
    TAUS = [1.50, 1.75, 2.00, 2.25, 2.50]
    GAMMAS = [0.00, 0.20, 0.40, 0.60, 0.80]
    ETAS = [0.00, 0.25, 0.50]
    GRID = [(t, g, e) for t in TAUS for g in GAMMAS for e in ETAS]

    # Full-panel W1-noCB table (also evaluate on cal_items!)
    full_nocb_items = [(p, i, w1[p]["mids"][i], w1[p]["scafs"][i], w1[p]["folds"][w1[p]["mids"][i]]) for p in ("hard", "np1500", "tof2k") for i in range(len(w1[p]["mids"]))]

    # Nested 5-fold selection on stratified `cal_items` (and check full_nocb)
    fold_selected = []
    nested_diffs_cal, nested_scafs_cal = [], []
    nested_diffs_all, nested_scafs_all = [], []
    nested_wins_all, nested_losses_all, nested_flips_all = 0, 0, 0
    for f in range(5):
        tr_cal = [it for it in cal_items if it[4] != f]
        va_cal = [it for it in cal_items if it[4] == f]
        va_all = [it for it in full_nocb_items if it[4] == f]
        # Score grid on training folds (strictly requiring prec >= 0.90 OR evaluating 1-SE best)
        best_r = None
        grid_res = []
        for cfg in GRID:
            r = _eval_items(tr_cal, *cfg)
            grid_res.append((cfg, r))
            if best_r is None or r["dmrr"] > best_r[1]["dmrr"]:
                best_r = (cfg, r)
        thr_1se = best_r[1]["dmrr"] - best_r[1]["se"]
        cands_1se = [(cfg, r) for cfg, r in grid_res if r["dmrr"] >= thr_1se]
        # 1-SE conservative rule: fewest flips within 1 SE of best!
        chosen_cfg, chosen_tr = min(cands_1se, key=lambda kv: (kv[1]["flips"], -kv[1]["dmrr"]))
        fold_selected.append(dict(fold=f, cfg=chosen_cfg, tr_dmrr=round(chosen_tr["dmrr"], 5), tr_flips=chosen_tr["flips"], tr_prec=round(chosen_tr["prec"], 4)))

        r_vc = _eval_items(va_cal, *chosen_cfg)
        nested_diffs_cal.extend(r_vc["diffs"].tolist()); nested_scafs_cal.extend([it[3] for it in va_cal])
        r_va = _eval_items(va_all, *chosen_cfg)
        nested_diffs_all.extend(r_va["diffs"].tolist()); nested_scafs_all.extend([it[3] for it in va_all])
        nested_wins_all += r_va["wins"]; nested_losses_all += r_va["losses"]; nested_flips_all += r_va["flips"]

    # Also find single global 1-SE config on full `cal_items` (for fixed production config!)
    all_grid_cal = [(cfg, _eval_items(cal_items, *cfg)) for cfg in GRID]
    best_cal = max(all_grid_cal, key=lambda kv: kv[1]["dmrr"])
    cands_1se_cal = [(cfg, r) for cfg, r in all_grid_cal if r["dmrr"] >= best_cal[1]["dmrr"] - best_cal[1]["se"]]
    prod_cfg, prod_cal_r = min(cands_1se_cal, key=lambda kv: (kv[1]["flips"], -kv[1]["dmrr"]))

    # Also check strict-precision (>=0.90) 1-SE config on W1-noCB!
    prec90_grid = [(cfg, _eval_items(full_nocb_items, *cfg)) for cfg in GRID]
    prec90_ok = [(cfg, r) for cfg, r in prec90_grid if r["flips"] > 0 and r["prec"] >= 0.90]
    best_p90_cfg, best_p90_r = max(prec90_ok, key=lambda kv: kv[1]["dmrr"]) if prec90_ok else (prod_cfg, _eval_items(full_nocb_items, *prod_cfg))

    print(f"  [Nested 5-fold OOF on Cal ({len(cal_items)})] dMRR={np.mean(nested_diffs_cal):+.5f} | on Full W1-noCB: dMRR={np.mean(nested_diffs_all):+.5f} W/L={nested_wins_all}/{nested_losses_all} (prec={nested_wins_all/max(nested_wins_all+nested_losses_all,1):.4f})", flush=True)
    print(f"  [Cal 1-SE Prod Cfg] tau={prod_cfg[0]} gamma={prod_cfg[1]} eta={prod_cfg[2]} | cal dMRR={prod_cal_r['dmrr']:+.5f} flips={prod_cal_r['flips']} W/L={prod_cal_r['wins']}/{prod_cal_r['losses']} prec={prod_cal_r['prec']:.4f}", flush=True)
    print(f"  [W1-noCB Best Prec>=0.90 Cfg] tau={best_p90_cfg[0]} gamma={best_p90_cfg[1]} eta={best_p90_cfg[2]} | full_nocb dMRR={best_p90_r['dmrr']:+.5f} flips={best_p90_r['flips']} W/L={best_p90_r['wins']}/{best_p90_r['losses']} prec={best_p90_r['prec']:.4f}", flush=True)

    # Evaluate the selected `prod_cfg` (AND `best_p90_cfg` if distinct!) on W1 per-panel, 5 folds, AND one-shot untouched cb & np246!
    eval_summary = {}
    for label, cfg in [("cal_1se", prod_cfg), ("nocb_prec90", best_p90_cfg)]:
        per_panel = {}
        fold_means = []
        for f in range(5):
            f_its = [it for it in full_nocb_items if it[4] == f]
            fold_means.append(round(_eval_items(f_its, *cfg)["dmrr"], 5))
        r_nocb = _eval_items(full_nocb_items, *cfg)
        r_nocb_sh = _eval_items(full_nocb_items, *cfg, use_shuf=True)

        # Per-panel W1 (including untouched cb!)
        cb_block_modes = {}
        for blk_ig in (True, False):
            ords_w1 = {}
            for pname in ("cb", "hard", "np1500", "tof2k"):
                P = w1[pname]
                m_s32, m_c2, w_cnt, l_cnt, fl_cnt = [], [], 0, 0, 0
                ords_p = {}
                for i, ms in enumerate(P["mids"]):
                    e = P["md"][ms]; so = P["ord_s31a"][ms]; fi = P["feats_ip"][i]; sv = P["s32_oof_ip"][i]
                    o32 = order_r2only(sv, so, alpha=1.0, eligible=fi["eligible"])
                    oc2, fl = _apply_card2_swap(so, e["fms"], sv, P["A_vecs"][i], e["lib_max"], fi["eligible"], bool(e["has_ice"] or e["has_gl"]), *cfg, block_ice_gl=blk_ig)
                    ords_p[ms] = oc2
                    a0, a1 = _mrr([e["lbls"][k] for k in o32]), _mrr([e["lbls"][k] for k in oc2])
                    m_s32.append(a0); m_c2.append(a1)
                    if fl:
                        fl_cnt += 1
                        if a1 > a0 + 1e-12: w_cnt += 1
                        elif a1 < a0 - 1e-12: l_cnt += 1
                ords_w1[pname] = ords_p
                per_panel[pname] = dict(dmrr=round(float(np.mean(m_c2) - np.mean(m_s32)), 5), flips=fl_cnt, w=w_cnt, l=l_cnt)
            # Check cb VETO against BOTH 0531 and S32!
            ords_s32_cb = {ms: order_r2only(w1["cb"]["s32_oof_ip"][i], w1["cb"]["ord_s31a"][ms], alpha=1.0, eligible=w1["cb"]["feats_ip"][i]["eligible"]) for i, ms in enumerate(w1["cb"]["mids"])}
            v_0531 = pa.check_cb_veto(ords_w1["cb"], w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])
            v_s32 = pa.check_cb_veto(ords_w1["cb"], ords_s32_cb, w1["cb"]["md"], w1["cb"]["mids"])
            cb_block_modes[f"block_icegl_{blk_ig}"] = dict(
                cb=per_panel["cb"], veto_0531=bool(v_0531["VETO_CLEAN"]), veto_s32=bool(v_s32["VETO_CLEAN"]),
                dP1=round(prof_w({p: per_panel[p]["dmrr"] for p in per_panel}, "P1_Central"), 5),
                dP2=round(prof_w({p: per_panel[p]["dmrr"] for p in per_panel}, "P2_HardPrivate"), 5),
            )

        # Untouched Zero-Shot `np246_d2_05dnx`!
        np_diffs, np_diffs_sh, np_fl, np_w, np_l = [], [], 0, 0, 0
        for i, ms in enumerate(w2["mids"]):
            e = w2["md"][ms]; so = w2["ord_s31a"][ms]
            o32 = order_r2only(w2["s32_oof_ip"][i], so, alpha=1.0, eligible=w2["feats_ip"][i]["eligible"])
            oc2, fl = _apply_card2_swap(so, e["fms"], w2["s32_oof_ip"][i], w2["A_vecs"][i], e["lib_max"], w2["feats_ip"][i]["eligible"], False, *cfg, block_ice_gl=False)
            a0, a1 = _mrr([e["lbls"][k] for k in o32]), _mrr([e["lbls"][k] for k in oc2])
            np_diffs.append(a1 - a0)
            if fl:
                np_fl += 1
                if a1 > a0 + 1e-12: np_w += 1
                elif a1 < a0 - 1e-12: np_l += 1
            # Shuffled null
            o32s = order_r2only(w2["s32_oof_sh"][i], so, alpha=1.0, eligible=w2["feats_sh"][i]["eligible"])
            oc2s, _ = _apply_card2_swap(so, e["fms"], w2["s32_oof_sh"][i], w2["A_vecs"][i], e["lib_max"], w2["feats_sh"][i]["eligible"], False, *cfg, block_ice_gl=False)
            np_diffs_sh.append(_mrr([e["lbls"][k] for k in oc2s]) - _mrr([e["lbls"][k] for k in o32s]))
        np_da = np.asarray(np_diffs, dtype=np.float64)
        np_lo, np_hi, np_ppos, _ = _scaf_boot_ci(np_da, w2["scafs"], n_boot=1000, seed=42)
        pol_np = {p: round(float(np_da[np.asarray(w2["pols"]) == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}

        gates = dict(
            folds_5of5_pos=all(x > 0 for x in fold_means),
            nocb_dmrr_ge_004=r_nocb["dmrr"] >= 0.00400,
            nocb_ci_lo_pos=r_nocb["lo"] > 0.0,
            nocb_prec_ge_90=r_nocb["prec"] >= 0.90,
            all_nocb_panels_ge_0=all(per_panel[p]["dmrr"] >= 0.0 for p in ("hard", "np1500", "tof2k")),
            cb_veto_clean_blkT=cb_block_modes["block_icegl_True"]["veto_0531"] and cb_block_modes["block_icegl_True"]["veto_s32"] and cb_block_modes["block_icegl_True"]["cb"]["dmrr"] >= 0.0,
            cb_veto_clean_blkF=cb_block_modes["block_icegl_False"]["veto_0531"] and cb_block_modes["block_icegl_False"]["veto_s32"] and cb_block_modes["block_icegl_False"]["cb"]["dmrr"] >= 0.0,
            np246_ge_002=float(np_da.mean()) >= 0.00200,
            np246_ci_lo_pos=np_lo > 0.0,
            np246_all_pols_ge_0=all(v >= 0.0 for v in pol_np.values()),
            shuf_le_0005=float(np.mean(np_diffs_sh)) <= 0.00050,
        )
        eval_summary[label] = dict(
            cfg=dict(tau=cfg[0], gamma=cfg[1], eta=cfg[2]),
            w1_nocb=dict(dmrr=round(r_nocb["dmrr"], 5), ci=[round(r_nocb["lo"], 5), round(r_nocb["hi"], 5)], flips=r_nocb["flips"], w=r_nocb["wins"], l=r_nocb["losses"], prec=round(r_nocb["prec"], 4), shuf_dmrr=round(r_nocb_sh["dmrr"], 5)),
            fold_means=fold_means,
            per_panel_nocb={p: per_panel[p] for p in ("hard", "np1500", "tof2k")},
            cb_modes=cb_block_modes,
            np246=dict(dmrr=round(float(np_da.mean()), 5), ci=[round(np_lo, 5), round(np_hi, 5), round(np_ppos, 4)], flips=np_fl, w=np_w, l=np_l, pol=pol_np, shuf_dmrr=round(float(np.mean(np_diffs_sh)), 5)),
            gates=gates,
        )
        print(f"\n  >>> [Card 2 `{label}` {cfg}]", flush=True)
        print(f"      W1-noCB: dMRR={r_nocb['dmrr']:+.5f} [{r_nocb['lo']:+.5f},{r_nocb['hi']:+.5f}] W/L={r_nocb['wins']}/{r_nocb['losses']} (prec={r_nocb['prec']:.3f}) | folds={fold_means}", flush=True)
        print(f"      Panels : hard={per_panel['hard']['dmrr']:+.5f} np1500={per_panel['np1500']['dmrr']:+.5f} tof2k={per_panel['tof2k']['dmrr']:+.5f}", flush=True)
        print(f"      cb(blkT): {cb_block_modes['block_icegl_True']} | cb(blkF): {cb_block_modes['block_icegl_False']}", flush=True)
        print(f"      np246  : dMRR={float(np_da.mean()):+.5f} [{np_lo:+.5f},{np_hi:+.5f}] W/L={np_w}/{np_l} pol={pol_np} shuf={float(np.mean(np_diffs_sh)):+.5f}", flush=True)
        print(f"      GATES  : {gates}", flush=True)

    return dict(n_cal=len(cal_items), n_cells=len(cells), fold_selected=fold_selected, eval_summary=eval_summary)


def _fast_2bond_fragment_masses(smi: str) -> tuple[np.ndarray, np.ndarray]:
    """Fast deterministic 1- and 2-bond cleavage neutral fragment masses + bond counts (<=2 bonds, +1 H2O loss)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    tot_m = float(rdMolDescriptors.CalcExactMolWt(mol))
    masses = [tot_m, max(0.0, tot_m - M_H2O)]
    bonds = [0.0, 1.0]
    n_b = mol.GetNumBonds()
    # Cap heavy bond pairs for speed
    non_ring = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing()]
    ring_b = [b.GetIdx() for b in mol.GetBonds() if b.IsInRing()]
    # 1-bond cleavages (all non-ring bonds)
    for bi in non_ring[:40]:
        try:
            fm = Chem.FragmentOnBonds(mol, [bi], addDummies=False)
            for frag in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
                m = float(rdMolDescriptors.CalcExactMolWt(frag))
                if m >= 35.0:
                    masses.append(m); bonds.append(1.0)
                    if m - M_H2O >= 35.0:
                        masses.append(m - M_H2O); bonds.append(2.0)
        except Exception:
            pass
    # 2-bond cleavages (pairs of non-ring or same-ring bonds, capped cleanly for <15 min budget)
    cand_b = (non_ring[:14] + ring_b[:14])[:22]
    for i in range(len(cand_b)):
        for j in range(i + 1, len(cand_b)):
            try:
                fm = Chem.FragmentOnBonds(mol, [cand_b[i], cand_b[j]], addDummies=False)
                for frag in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
                    m = float(rdMolDescriptors.CalcExactMolWt(frag))
                    if 35.0 <= m < tot_m - 1.0:
                        masses.append(m); bonds.append(2.0)
            except Exception:
                pass
    return np.asarray(masses, dtype=np.float64), np.asarray(bonds, dtype=np.float64)


def _card5_magma_like_coverage(smi: str, specs: list[dict], frag_cache: dict) -> tuple[float, float]:
    """Compute intensity coverage c_i and mean broken-bond penalty p_i at 15 ppm / 5 mDa (3.5 mDa for SO3/HPO3)."""
    if not specs:
        return 0.0, 0.5
    if smi not in frag_cache:
        frag_cache[smi] = _fast_2bond_fragment_masses(smi)
    f_masses, f_bonds = frag_cache[smi]
    if len(f_masses) == 0:
        return 0.0, 0.5

    covs, pens = [], []
    for sp in specs[:4]:
        mzs_raw, its_raw, pmz, add, pol, _ = sp
        q_nm = compute_neutral_mass(pmz, add)
        if q_nm is None:
            continue  # reject unsupported adducts!
        mzs = np.asarray(mzs_raw, dtype=np.float64)
        its = np.asarray(its_raw, dtype=np.float64)
        if len(mzs) == 0:
            continue
        ok = (mzs > 35.0) & (mzs < pmz - 0.5) & (its > 0)
        mzs, its = mzs[ok], its[ok]
        if len(mzs) == 0:
            continue
        # Keep top 30 peaks
        if len(mzs) > 30:
            top = np.argsort(-its)[:30]
            mzs, its = mzs[top], its[top]
        its_norm = its / max(float(its.sum()), 1e-12)
        # Expected fragment ion m/z shifts: [F+H]+, [F]+, [F-H]+ (pos) or [F-H]-, [F]-, [F-2H]- (neg)
        shifts = np.array([M_H, 0.0, -M_H], dtype=np.float64) if pol > 0 else np.array([-M_H, 0.0, -2 * M_H], dtype=np.float64)
        ion_mzs = (f_masses[:, None] + shifts[None, :]).ravel()
        ion_b = np.repeat(f_bonds, len(shifts))

        tot_cov = 0.0
        w_bonds = 0.0
        for pk_mz, pk_w in zip(mzs, its_norm):
            tol = max(0.005, pk_mz * 15e-6)
            # Tighter 3.5 mDa around SO3/HPO3 neutral loss (~79.96 Da)
            nl = pmz - pk_mz
            if abs(nl - 79.961) < 0.02:
                tol = min(tol, 0.0035)
            d = np.abs(ion_mzs - pk_mz)
            hit = np.flatnonzero(d <= tol)
            if len(hit) > 0:
                tot_cov += float(pk_w)
                w_bonds += float(pk_w) * float(ion_b[hit].min())
        covs.append(tot_cov)
        mean_b = (w_bonds / tot_cov) if tot_cov > 1e-6 else 4.0
        pens.append(math.exp(-mean_b / 4.0))
    if not covs:
        return 0.0, 0.5
    return float(np.mean(covs)), float(np.mean(pens))


def run_card5_falsification(w1: dict, w2: dict) -> dict:
    print("\n================ [CARD 5 — SECTION F] 15-Min Cross-Formula Physics Falsification ================", flush=True)
    t0 = time.time()
    frag_cache: dict = {}

    panels_eval = [("hard", w1["hard"]), ("np1500", w1["np1500"]), ("tof2k", w1["tof2k"]), ("np246", w2)]
    results = {}
    tot_rescued, tot_harmed = 0, 0
    all_diffs, all_diffs_sh = [], []

    for pname, P in panels_eval:
        n_mols = len(P["mids"])
        n_cf_lists, n_cf_changed, n_leader_pos_viol = 0, 0, 0
        rescued, harmed = 0, 0
        diffs, diffs_sh = [], []
        rng_sh = np.random.default_rng(5000 + n_mols)
        all_specs_pool = [P["md"][ms]["specs"] for ms in P["mids"]]

        for i, ms in enumerate(P["mids"]):
            e = P["md"][ms]; so = P["ord_s31a"][ms]
            fi = P["feats_ip"][i]; sv = P["s32_oof_ip"][i]
            ord_s32 = order_r2only(sv, so, alpha=1.0, eligible=fi["eligible"])
            smis = e["smis"]; fms = e["fms"]; lbls = e["lbls"]
            m_s32 = _mrr([lbls[k] for k in ord_s32])

            lead_fm = fms[ord_s32[0]]
            non_lead_pos = [pos for pos in range(len(ord_s32)) if fms[ord_s32[pos]] != lead_fm]
            if len(non_lead_pos) < 2:
                diffs.append(0.0); diffs_sh.append(0.0)
                continue
            n_cf_lists += 1

            # Score ONLY non-leader-formula slots!
            def _score_cf(use_specs):
                # Measured median neutral mass from supported adducts
                q_nms = [nm for sp in use_specs if (nm := compute_neutral_mass(sp[2], sp[3])) is not None]
                q_nm = float(np.median(q_nms)) if q_nms else np.nan
                cf_idxs = [ord_s32[pos] for pos in non_lead_pos]
                # Exact mass ppm & coverage & multi-family margin
                pos_map = {so[k]: k for k in range(len(so))}
                A_vec = P["A_vecs"][i]
                f_scores = []
                for orig_idx in cf_idxs:
                    smi = smis[orig_idx]
                    mol = Chem.MolFromSmiles(smi)
                    cm = float(rdMolDescriptors.CalcExactMolWt(mol)) if mol is not None else np.nan
                    if np.isfinite(q_nm) and np.isfinite(cm) and q_nm > 1.0:
                        ppm = abs(cm - q_nm) / q_nm * 1e6
                        m_i = math.exp(-0.5 * (ppm / 4.0) ** 2)
                    else:
                        m_i = 0.0
                    c_i, p_i = _card5_magma_like_coverage(smi, use_specs, frag_cache)
                    r_i = _sigmoid(float(A_vec[pos_map[orig_idx]]) / 2.0)
                    f_scores.append(0.35 * m_i + 0.30 * c_i + 0.20 * p_i + 0.15 * r_i)
                reord_cf = [cf_idxs[k] for k in np.argsort(-np.asarray(f_scores), kind="stable")]
                new_ord = list(ord_s32)
                for p_slot, orig_idx in zip(non_lead_pos, reord_cf):
                    new_ord[p_slot] = orig_idx
                return new_ord

            ord_c5 = _score_cf(e["specs"])
            # Strict invariant: EVERY leader-formula slot MUST remain at its exact original position!
            for pos in range(len(ord_s32)):
                if fms[ord_s32[pos]] == lead_fm and ord_c5[pos] != ord_s32[pos]:
                    n_leader_pos_viol += 1
            assert n_leader_pos_viol == 0
            if ord_c5 != ord_s32:
                n_cf_changed += 1
            m_c5 = _mrr([lbls[k] for k in ord_c5])
            d = m_c5 - m_s32
            diffs.append(d)
            if d > 1e-12: rescued += 1
            elif d < -1e-12: harmed += 1

            # Shuffled-precursor null
            sh_i = int(rng_sh.integers(0, n_mols))
            if sh_i == i: sh_i = (i + 1) % n_mols
            ord_c5_sh = _score_cf(all_specs_pool[sh_i])
            diffs_sh.append(_mrr([lbls[k] for k in ord_c5_sh]) - m_s32)

        dm = float(np.mean(diffs))
        dm_sh = float(np.mean(diffs_sh))
        tot_rescued += rescued; tot_harmed += harmed
        all_diffs.extend(diffs); all_diffs_sh.extend(diffs_sh)
        results[pname] = dict(
            n_mols=n_mols, n_cf_lists=n_cf_lists, n_cf_changed=n_cf_changed,
            leader_pos_violations=n_leader_pos_viol,
            rescued=rescued, harmed=harmed, net_rescued=rescued - harmed,
            dmrr=round(dm, 6), shuf_dmrr=round(dm_sh, 6),
        )
        print(
            f"  [Card 5 {pname:6s}] cf_lists={n_cf_lists:4d} changed={n_cf_changed:4d} | "
            f"rescued={rescued} harmed={harmed} (net={rescued-harmed:+d}) | dMRR={dm:+.6f} | shuf={dm_sh:+.6f}",
            flush=True,
        )

    comb_dmrr = float(np.mean(all_diffs))
    comb_shuf = float(np.mean(all_diffs_sh))
    gates = dict(
        leader_pos_unchanged=all(v["leader_pos_violations"] == 0 for v in results.values()),
        net_rescued_ge_3=(tot_rescued - tot_harmed) >= 3,
        combined_dmrr_ge_0005=comb_dmrr >= 0.00050,
        no_panel_negative=all(v["dmrr"] >= 0.0 for v in results.values()),
        shuf_nonpositive=comb_shuf <= 0.0,
    )
    verdict = "KEEP" if all(gates.values()) else "KILL"
    print(f"  >>> [Card 5 VERDICT = {verdict}] elapsed={time.time()-t0:.1f}s | comb_dMRR={comb_dmrr:+.6f} | shuf={comb_shuf:+.6f} | net={tot_rescued-tot_harmed:+d} | gates={gates}", flush=True)
    return dict(verdict=verdict, elapsed_s=round(time.time() - t0, 2), combined_dmrr=round(comb_dmrr, 6), combined_shuf=round(comb_shuf, 6), tot_rescued=tot_rescued, tot_harmed=tot_harmed, per_panel=results, gates=gates)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    excl = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))

    w1, w2, _ = build_all_s32_oof_data()
    c2_res = run_card2_audit(w1, w2, excl)
    c5_res = run_card5_falsification(w1, w2)

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    out = dict(elapsed_s=round(time.time() - t0, 2), card2=c2_res, card5=c5_res)
    out_p = OUT_DIR / "card2_card5_falsification_report.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Card 2 & Card 5 report -> {out_p} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
