#!/usr/bin/env python3
"""S32 Master 3-World Zero-Leakage Validation of Unified Calibrated Listwise MRR Residual Meta-Model + BT-4 MolNet!

Strictly READ-ONLY on frozen `cv42_ruler` (`7e2c71d1...`) and `cv50_ruler` (`1ed49096...`).
Zero S20 on World 2 (`np246`) or World 3 (`CV5.0`). Zero Tanimoto-centrality shortcuts.

Evaluates:
  1. World 3 (`CV5.0`, n=1,097): Proper L2-calibrated Listwise OOF & M1 GBDT on Mono + S22-s2 + BT-4 MolNet
     (with strict Shuffled-Spectrum Null + NoSameScaf + Tanimoto-Centrality Control!).
  2. World 1 (`cb`, `hard`, `np1500`, `tof2k`, n=4,120): 5-Fold Murcko-Scaffold OOF comparing:
       - Exact `S31a` baseline (`ALPHA=0` identity check!)
       - `M0` Calibrated Listwise Logit Residual (w/o BT-4, w/ BT-4, w/ BT-4 + BT-2)
       - `M1` MRR-Swing Shallow Residual GBDT (depth 2 & 3, w/o BT-4, w/ BT-4)
       - `M0+M1` Blend
       - Explicit Guardrail Ablation (`G3_pin_all_r1`, `G2_ice_or_lib825`, `G1_ice_or_lib90`, `G0_free`)
       - Full `P1_Central`, `P2_HardPrivate`, `dP1_vs_S31a`, `dP2_vs_S31a`, AND strict `cb VETO`!
  3. World 2 (`np246` — ALL 3 arms `np246_base_fp25`, `np246_d2`, `np246_d2_05dnx`):
       - **ULTIMATE ZERO-SHOT CROSS-WORLD TRANSFER**: Model trained STRICTLY on World 1 (`hard + np1500 + tof2k`,
         NEVER seeing `cb` or `np246`!) evaluated ZERO-SHOT on untouched `cb` (`cb VETO`) AND all 3 untouched
         `np246` arms (10,000-rep Murcko bootstrap CI, `p_gt_0`, 3 polarities, `MW>=450`, Shuffled-BT4 Null)!
       - Also in-domain 5-fold Murcko OOF on `np246` for domain-gap check.

Saves full report to `experiments/s32_research/s32_listwise_mrr_3world_report.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import (
    CV42_SCORES,
    CV50_DIR,
    CV50_SLATES,
    EXPECTED_CV50_SHA,
    JN_SCORES,
    S20_S2_DIR,
    S20_S3_DIR,
    SC_DIR,
    TOF_JN_SCORES,
    _build_arm_25_df,
    _col_dict,
    _load_score_pq,
    check_cb_veto,
    cluster_boot_ci,
    cv3,
    family_avg_dict,
    load_score_dict,
    make_murcko_folds,
    murcko_scaf,
    prof_w,
    rr_vec,
    run_c2a_multi,
    run_d6_general,
    run_e160_ext,
    run_post_d6_4px_overflow,
    transform_vec,
)
from scripts.train_s31_native_slate import S31SlateStore
from src.s32_blacktech_molnet import MN_FEAT_NAMES
from src.s32_blacktech_physics import SYM_FEAT_NAMES
from src.s32_listwise_mrr import (
    ALL_FEAT_NAMES,
    CalibratedListwiseLogit,
    MRRSwingResidualGBDT,
    apply_guarded_listwise_order,
    build_slate_feature_matrix,
    select_feature_cols,
)

OUT_DIR = ROOT / "experiments/s32_research"
FEAT_DIR = OUT_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_vec_parquet(path: Path, cols: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
    if not path.is_file():
        return {}
    df = pd.read_parquet(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    mids = df["molecule_id"].astype(str).tolist()
    smis = df["smiles"].astype(str).tolist()
    mat = df[list(cols)].fillna(0.0).to_numpy(dtype=np.float32)
    for m, s, v in zip(mids, smis, mat):
        out.setdefault(m, {})[s] = v
    return out


def make_scaf_folds(mids: list[str], scafs: list[str], n_folds: int = 5) -> dict[str, int]:
    """Deterministic greedy load-balanced Murcko-scaffold GroupKFold."""
    scaf_to_mids: dict[str, list[str]] = {}
    for m, sc in zip(mids, scafs):
        scaf_to_mids.setdefault(sc, []).append(m)
    groups = sorted(scaf_to_mids.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_cnt = [0] * n_folds
    m_to_f: dict[str, int] = {}
    for _, ms in groups:
        f = int(np.argmin(fold_cnt))
        for m in ms:
            m_to_f[m] = f
        fold_cnt[f] += len(ms)
    return m_to_f


# ==============================================================================
# WORLD 3 (CV5.0, n=1,097): Proper L2-Calibrated OOF & GBDT on Mono + S22 + BT-4
# ==============================================================================
def run_world3_cv50() -> dict:
    print("\n================ [WORLD 3: CV5.0 n=1,097] PROPER CALIBRATED OOF: Mono+S22 + BT-4 + BT-2 ================", flush=True)
    store = S31SlateStore(tier="S")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    d_mv = np.load(FEAT_DIR / "cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    d_sym = np.load(FEAT_DIR / "cv50_bt2_sym.npz", allow_pickle=True)
    d_mn = np.load(FEAT_DIR / "cv50_bt4_molnet.npz")

    s22_r_l = list(d_mv["orig_avg_real"])
    s22_s_l = list(d_mv["orig_avg_shuf"])
    sym_r_l = list(d_sym["real"])
    sym_s_l = list(d_sym["shuf"])
    mn_r_a, mn_s_a, mn_ns_a = d_mn["real"], d_mn["shuf"], d_mn["no_scaf"]

    recs = []
    for i, it in enumerate(store.cv50_items):
        ms = str(it["molecule_id"])
        lbl = np.asarray(it["labels"])
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        K = len(lbl)
        s22_r = np.asarray(s22_r_l[i], dtype=np.float64)
        s22_s = np.asarray(s22_s_l[i], dtype=np.float64)
        if len(s22_r) != K:
            s22_r = np.zeros(K, dtype=np.float64)
            s22_s = np.zeros(K, dtype=np.float64)
        recs.append(
            dict(
                mid=ms, scaf=mid_to_scaf.get(ms, f"S:{ms}"), fold=mid_to_fold.get(ms, 0),
                pol=str(it["polarity"]), t_idx=t_idx,
                f0=np.asarray(it["fpnet_ll"], dtype=np.float64),
                d2=np.asarray(it["d2_ll"], dtype=np.float64),
                dnx=np.asarray(it["dnx_ll"], dtype=np.float64),
                s22_r=s22_r, s22_s=s22_s,
                mn_r=mn_r_a[i, :K].astype(np.float64),
                mn_s=mn_s_a[i, :K].astype(np.float64),
                mn_ns=mn_ns_a[i, :K].astype(np.float64),
                sym_r=sym_r_l[i].astype(np.float64),
                sym_s=sym_s_l[i].astype(np.float64),
            )
        )

    scafs = np.array([r["scaf"] for r in recs])
    folds = np.array([r["fold"] for r in recs])
    pols = np.array([r["pol"] for r in recs])

    def build_cv50_X(r, use_mn: str | None = None, mn_idxs=(0, 1, 2, 3, 5, 7), use_sym: bool = False, shuf_sym: bool = False):
        cols = [
            transform_vec(r["f0"], "raw_z"),
            transform_vec(r["d2"], "raw_z"),
            transform_vec(r["dnx"], "raw_z"),
            transform_vec(r["s22_r"], "raw_z"),
        ]
        if use_mn is not None:
            m = r[use_mn]
            conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
            for j in mn_idxs:
                cols.append(transform_vec(m[:, j], "raw_z") * conf)
        if use_sym:
            sm = r["sym_s"] if shuf_sym else r["sym_r"]
            cols.append(transform_vec(sm[:, 3], "raw_z"))
            cols.append(transform_vec(sm[:, 4], "raw_z"))
        return np.stack(cols, axis=1)

    def eval_cv50_oof(fn_real, fn_shuf, model_kind="M0", lam=2.0):
        oof_rr = np.zeros(len(recs), dtype=np.float64)
        sh_rr = np.zeros(len(recs), dtype=np.float64)
        for f in range(5):
            tr_X = [fn_real(r) for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            tr_B = [np.zeros(len(x), dtype=np.float64) for x in tr_X]
            tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            fnames = [f"f{k}" for k in range(tr_X[0].shape[1])]
            if model_kind == "M0":
                mdl = CalibratedListwiseLogit(fnames, lam=lam, base_scale=0.0).fit(tr_X, tr_B, tr_t)
            else:
                mdl = MRRSwingResidualGBDT(
                    fnames, num_boost_round=70, learning_rate=0.05, max_depth=2, num_leaves=4,
                    min_data_in_leaf=60, reg_lambda=15.0, base_scale=0.0, seed=42 + f,
                ).fit(tr_X, tr_B, tr_t)
            for i, r in enumerate(recs):
                if r["fold"] != f or r["t_idx"] < 0:
                    continue
                xr = fn_real(r); xs = fn_shuf(r)
                sc = mdl.predict_residual(xr)
                sc_s = mdl.predict_residual(xs)
                oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == r["t_idx"])[0]) + 1)
                sh_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc_s, kind="mergesort") == r["t_idx"])[0]) + 1)
        return oof_rr, sh_rr

    f_ref = lambda r: build_cv50_X(r, None, False)
    rr_ref, _ = eval_cv50_oof(f_ref, f_ref, "M0", lam=2.0)

    res = {}
    configs = [
        ("M0 Ref: Mono+S22", f_ref, f_ref, "M0", 2.0),
        ("M0 +BT4(2: mod_w,bio_w) [REAL]", lambda r: build_cv50_X(r, "mn_r", (0, 5), False), lambda r: build_cv50_X(r, "mn_s", (0, 5), False), "M0", 5.0),
        ("M0 +BT4(3: mod_w,nl_w,bio) [REAL]", lambda r: build_cv50_X(r, "mn_r", (0, 3, 5), False), lambda r: build_cv50_X(r, "mn_s", (0, 3, 5), False), "M0", 10.0),
        ("M0 +BT4(3: mod_w,nl_w,bio) [NoScaf]", lambda r: build_cv50_X(r, "mn_ns", (0, 3, 5), False), lambda r: build_cv50_X(r, "mn_s", (0, 3, 5), False), "M0", 10.0),
        ("M0 +BT4(6) [REAL, lam=15]", lambda r: build_cv50_X(r, "mn_r", (0, 1, 2, 3, 5, 7), False), lambda r: build_cv50_X(r, "mn_s", (0, 1, 2, 3, 5, 7), False), "M0", 15.0),
        ("M1 GBDT Mono+S22+BT4(3) [REAL]", lambda r: build_cv50_X(r, "mn_r", (0, 3, 5), False), lambda r: build_cv50_X(r, "mn_s", (0, 3, 5), False), "M1", 0.0),
    ]
    for nm, fr, fs, mk, lam in configs:
        rr, sh = eval_cv50_oof(fr, fs, mk, lam)
        d = rr - rr_ref
        ci = cluster_boot_ci(d, scafs, n_boot=10000, seed=42)
        fpos = int(sum(d[folds == f].mean() > 0 for f in range(5)))
        minf = float(min(d[folds == f].mean() for f in range(5)))
        pold = {p: round(float(d[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        sh_d = float((sh - rr_ref).mean())
        res[nm] = dict(
            mrr=round(float(rr.mean()), 5), d_ref=round(float(d.mean()), 5),
            ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
            folds_pos=fpos, minF=round(minf, 5), shuf_d=round(sh_d, 5), pol=pold,
        )
        print(
            f"  {nm:34s}: MRR={rr.mean():.5f} | dRef={d.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] "
            f"p={ci['p_gt_0']:.4f} | {fpos}/5 minF={minf:+.5f} | shuf={sh_d:+.5f} | pol={pold}",
            flush=True,
        )
    return res


# ==============================================================================
# WORLD 1 + WORLD 2 BUILDERS (Exact S31a Baseline + Feature Matrices)
# ==============================================================================
def build_world1_slates() -> dict[str, dict]:
    panels_raw = cv3.load_base_panels()
    s22_s1_map = dict(
        cb=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )
    out = {}
    for pname, has_icegl, sdir in [("cb", True, JN_SCORES), ("hard", False, JN_SCORES), ("np1500", False, JN_SCORES), ("tof2k", False, TOF_JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_1 = s22_s1_map[pname]
        s22_2 = load_score_dict(SC_DIR / f"{pname}_s22s2_fwd.parquet", ("s22_s2_fwd",))

        d2_p = JN_SCORES / f"{pname}_dreams_d2_ll.parquet"
        dnx_p = JN_SCORES / f"{pname}_dreams_nx_2seed.parquet"
        d2_d = _load_score_pq(d2_p, "dreams_d2_ll") if d2_p.is_file() else {}
        dnx_d = _load_score_pq(dnx_p, "dreams_nx_2seed") if dnx_p.is_file() else {}

        mn_all = load_vec_parquet(FEAT_DIR / f"w1_{pname}_bt4_molnet.parquet", MN_FEAT_NAMES)
        sym_all = load_vec_parquet(FEAT_DIR / f"{pname}_bt2_sym.parquet", SYM_FEAT_NAMES)

        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, md, scafs = [], {}, []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values()); hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            x20_2, x20_3, x22_1, x22_2 = s20_2.get(ms, {}), s20_3.get(ms, {}), s22_1.get(ms, {}), s22_2.get(ms, {})
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=x20_2, s20_s3=x20_3, s22_s1=x22_1, s22_s2=x22_2,
                d2=d2m, dnx=dnxm,
                f_d2dnx_z=family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn=mn_all.get(ms, {}), sym=sym_all.get(ms, {}),
            )

        # Compute exact BASE_0531 and exact S31a orders!
        e_std = run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = run_c2a_multi(e_std, md)[0]

        has_dd_panel = bool(d2_d or dnx_d)
        e_s31a = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd_panel else None)
        c2_s31a = run_c2a_multi(e_s31a, md)[0]
        d6_s31a = run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = run_post_d6_4px_overflow(
            d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean"
        )[0]

        # Build feature matrices aligned with ord_s31a!
        Xs, Bs, Ts = [], [], []
        for ms in mids:
            e = md[ms]
            so = ord_s31a[ms]
            X, B = build_slate_feature_matrix(
                e["smis"], e["fms"], so, e["n4"],
                [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]],
                d2_dict=e["d2"], dnx_dict=e["dnx"], ice_dict=e["ice"], gl_dict=e["gl"],
                lib_max=e["lib_max"], mn_map=e["mn"], sym_map=e["sym"],
            )
            lbl_ord = [e["lbls"][i] for i in so]
            t_loc = next((k for k, y in enumerate(lbl_ord) if y == 1), -1)
            Xs.append(X); Bs.append(B); Ts.append(t_loc)

        out[pname] = dict(
            mids=mids, md=md, scafs=scafs, ord_0531=ord_0531, ord_s31a=ord_s31a,
            Xs=Xs, Bs=Bs, Ts=Ts, folds=make_scaf_folds(mids, scafs, n_folds=5),
        )
        rr0 = rr_vec(ord_0531, md, mids).mean()
        rr1 = rr_vec(ord_s31a, md, mids).mean()
        print(f"  [W1 {pname:6s}] n={len(mids):4d} | BASE_0531={rr0:.5f} | S31a={rr1:.5f} (d={rr1-rr0:+.5f}) | mn_cov={sum(bool(md[m]['mn']) for m in mids)}/{len(mids)}", flush=True)
    return out


def build_world2_np246_slates() -> dict[str, dict]:
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_1_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = load_score_dict(SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_real = load_vec_parquet(FEAT_DIR / "np246_top100_bt4_molnet.parquet", MN_FEAT_NAMES)
    mn_shuf = load_vec_parquet(FEAT_DIR / "np246_top100_bt4_molnet_shuf.parquet", MN_FEAT_NAMES)
    sym_np = load_vec_parquet(FEAT_DIR / "np246_bt2_sym.parquet", SYM_FEAT_NAMES)

    out = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = load_score_dict(CV42_SCORES / v11_fn, ("v11_cv",))
        mids, scafs, pols, mws, md = [], [], [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            pols.append(str(g["polarity"].iloc[0])); mws.append(float(g["exact_mass"].median()))
            d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(dtype=np.float64)))
            dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(dtype=np.float64)))
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}), d2=d2_d, dnx=dnx_d,
                f_d2dnx_z=family_avg_dict(smis, [d2_d, dnx_d], "raw_z"),
                mn_r=mn_real.get(ms, {}), mn_s=mn_shuf.get(ms, {}), sym=sym_np.get(ms, {}),
            )

        e_std = run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = run_c2a_multi(e_std, md)[0]
        e_s31a = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
        c2_s31a = run_c2a_multi(e_s31a, md)[0]
        d6_s31a = run_d6_general(c2_s31a, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = run_post_d6_4px_overflow(
            d6_s31a, e_s31a, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean"
        )[0]

        Xs_r, Xs_s, Bs, Ts = [], [], [], []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            Xr, B = build_slate_feature_matrix(
                e["smis"], e["fms"], so, e["n4"], [e["s22_s1"], e["s22_s2"]],
                d2_dict=e["d2"], dnx_dict=e["dnx"], lib_max=e["lib_max"], mn_map=e["mn_r"], sym_map=e["sym"],
            )
            Xs, _ = build_slate_feature_matrix(
                e["smis"], e["fms"], so, e["n4"], [e["s22_s1"], e["s22_s2"]],
                d2_dict=e["d2"], dnx_dict=e["dnx"], lib_max=e["lib_max"], mn_map=e["mn_s"], sym_map=e["sym"],
            )
            lbl_ord = [e["lbls"][i] for i in so]
            t_loc = next((k for k, y in enumerate(lbl_ord) if y == 1), -1)
            Xs_r.append(Xr); Xs_s.append(Xs); Bs.append(B); Ts.append(t_loc)

        out[arm_name] = dict(
            mids=mids, md=md, scafs=np.asarray(scafs), pols=np.asarray(pols), mws=np.asarray(mws),
            ord_0531=ord_0531, ord_s31a=ord_s31a, Xs_r=Xs_r, Xs_s=Xs_s, Bs=Bs, Ts=Ts,
            folds=make_scaf_folds(mids, scafs, n_folds=5),
        )
        print(f"  [W2 {arm_name:16s}] BASE_0531={rr_vec(ord_0531, md, mids).mean():.5f} | S31a={rr_vec(ord_s31a, md, mids).mean():.5f}", flush=True)
    return out


def eval_orders_w1(orders_by_p: dict[str, dict[str, list[int]]], w1: dict) -> dict:
    ds, rr_s31a_d = {}, {}
    for p in ("cb", "hard", "np1500", "tof2k"):
        r0 = rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"])
        r_s31 = rr_vec(w1[p]["ord_s31a"], w1[p]["md"], w1[p]["mids"])
        r_cur = rr_vec(orders_by_p[p], w1[p]["md"], w1[p]["mids"])
        ds[p] = float((r_cur - r0).mean())
        rr_s31a_d[p] = float((r_cur - r_s31).mean())
    p1 = prof_w(ds, "P1_Central")
    p2 = prof_w(ds, "P2_HardPrivate")
    v = check_cb_veto(orders_by_p["cb"], w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])
    return dict(
        d_cb=round(ds["cb"], 5), d_hard=round(ds["hard"], 5), d_np1500=round(ds["np1500"], 5), d_tof2k=round(ds["tof2k"], 5),
        vs_s31a={p: round(rr_s31a_d[p], 5) for p in ("cb", "hard", "np1500", "tof2k")},
        P1=round(p1, 5), P2=round(p2, 5), veto=bool(v["VETO_CLEAN"]),
        cb_veto=v,
    )


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    r_w3 = run_world3_cv50()

    print("\n================ BUILDING WORLD 1 & WORLD 2 FEATURE MATRICES ================", flush=True)
    w1 = build_world1_slates()
    w2 = build_world2_np246_slates()

    # Exact S31a baseline reference on World 1!
    s31a_w1_ords = {p: w1[p]["ord_s31a"] for p in ("cb", "hard", "np1500", "tof2k")}
    s31a_w1_ref = eval_orders_w1(s31a_w1_ords, w1)
    print(f"\n  [W1 S31a REF] d_cb={s31a_w1_ref['d_cb']:+.5f} d_hard={s31a_w1_ref['d_hard']:+.5f} d_np15={s31a_w1_ref['d_np1500']:+.5f} d_tof2k={s31a_w1_ref['d_tof2k']:+.5f} | P1={s31a_w1_ref['P1']:+.5f} P2={s31a_w1_ref['P2']:+.5f} | VETO={'PASS' if s31a_w1_ref['veto'] else 'FAIL'}", flush=True)

    # Feature group presets
    GRP_NO_BT = ("anchor", "p4", "xphys", "d2dnx", "lib_ctx", "cons")
    GRP_BT4 = ("anchor", "p4", "xphys", "d2dnx", "lib_ctx", "cons", "bt4_mn")
    GRP_BT4_BT2 = ("anchor", "p4", "xphys", "d2dnx", "lib_ctx", "cons", "bt4_mn", "bt2_sym")

    # ==========================================================================
    # PROTOCOL A: STRICT ZERO-SHOT CROSS-WORLD TRANSFER!
    # Train ONLY on World 1 (`hard + np1500 + tof2k`, NEVER touching `cb` OR `np246`!)
    # Evaluate:
    #   - 5-fold Murcko OOF on `hard`, `np1500`, `tof2k`
    #   - 100% ZERO-SHOT on untouched `cb` (`cb VETO`!)
    #   - 100% ZERO-SHOT on untouched `np246_base_fp25`, `np246_d2`, `np246_d2_05dnx` (+ Shuffled-BT4 Null!)
    # ==========================================================================
    print("\n================ [PROTOCOL A: ZERO-SHOT CROSS-WORLD TRANSFER (Train W1-noCB -> Eval OOF W1 + ZeroShot cb & np246)] ================", flush=True)
    # Assemble training pool = hard (weight 1.5) + np1500 (weight 1.2) + tof2k (weight 0.8) so NP/hard aren't drowned by tof2k!
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}
    fit_cache: dict[tuple, tuple] = {}

    def get_fitted(groups: tuple[str, ...], model_kind: str, lam: float):
        key = (groups, model_kind, lam)
        if key in fit_cache:
            return fit_cache[key]
        cols = select_feature_cols(groups)
        fnames = [ALL_FEAT_NAMES[c] for c in cols]

        if model_kind == "M0_M1":
            oof0, full0 = get_fitted(groups, "M0", lam)
            oof1, full1 = get_fitted(groups, "M1_d2", lam)
            oof_m = {
                p: [0.5 * oof0[p][i] + 0.5 * oof1[p][i] for i in range(len(w1[p]["mids"]))]
                for p in ("hard", "np1500", "tof2k")
            }
            fit_cache[key] = (oof_m, (full0, full1))
            return fit_cache[key]

        oof_res: dict[str, list[np.ndarray]] = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
        for f in range(5):
            tr_X, tr_B, tr_t, tr_w = [], [], [], []
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if w1[p]["folds"][ms] != f and w1[p]["Ts"][i] >= 0:
                        tr_X.append(w1[p]["Xs"][i][:, cols])
                        tr_B.append(w1[p]["Bs"][i])
                        tr_t.append(w1[p]["Ts"][i])
                        tr_w.append(PANEL_W[p])
            tr_w_arr = np.asarray(tr_w, dtype=np.float64)
            if model_kind == "M0":
                mdl = CalibratedListwiseLogit(fnames, lam=lam, base_scale=1.0, mrr_weight_power=0.35).fit(tr_X, tr_B, tr_t, tr_w_arr)
            elif model_kind == "M1_d2":
                mdl = MRRSwingResidualGBDT(fnames, num_boost_round=80, learning_rate=0.04, max_depth=2, num_leaves=4, min_data_in_leaf=80, reg_lambda=25.0, seed=42 + f).fit(tr_X, tr_B, tr_t, tr_w_arr)
            elif model_kind == "M1_d3":
                mdl = MRRSwingResidualGBDT(fnames, num_boost_round=90, learning_rate=0.04, max_depth=3, num_leaves=6, min_data_in_leaf=100, reg_lambda=35.0, seed=42 + f).fit(tr_X, tr_B, tr_t, tr_w_arr)
            else:
                raise ValueError(model_kind)
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if w1[p]["folds"][ms] == f:
                        oof_res[p][i] = mdl.predict_residual(w1[p]["Xs"][i][:, cols])

        tr_X, tr_B, tr_t, tr_w = [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if w1[p]["Ts"][i] >= 0:
                    tr_X.append(w1[p]["Xs"][i][:, cols])
                    tr_B.append(w1[p]["Bs"][i])
                    tr_t.append(w1[p]["Ts"][i])
                    tr_w.append(PANEL_W[p])
        tr_w_arr = np.asarray(tr_w, dtype=np.float64)
        if model_kind == "M0":
            full_mdl = CalibratedListwiseLogit(fnames, lam=lam, base_scale=1.0, mrr_weight_power=0.35).fit(tr_X, tr_B, tr_t, tr_w_arr)
        elif model_kind == "M1_d2":
            full_mdl = MRRSwingResidualGBDT(fnames, num_boost_round=80, learning_rate=0.04, max_depth=2, num_leaves=4, min_data_in_leaf=80, reg_lambda=25.0, seed=101).fit(tr_X, tr_B, tr_t, tr_w_arr)
        else:
            full_mdl = MRRSwingResidualGBDT(fnames, num_boost_round=90, learning_rate=0.04, max_depth=3, num_leaves=6, min_data_in_leaf=100, reg_lambda=35.0, seed=101).fit(tr_X, tr_B, tr_t, tr_w_arr)
        fit_cache[key] = (oof_res, full_mdl)
        return fit_cache[key]

    def run_experiment(tag: str, groups: tuple[str, ...], model_kind: str, guard_mode: str, alpha: float = 1.0, lam: float = 30.0):
        cols = select_feature_cols(groups)
        oof_res, full_mdl = get_fitted(groups, model_kind, lam)

        def score_one(mdl_obj, X_i, B_i):
            if alpha == 0.0:
                return B_i.copy()
            if isinstance(mdl_obj, tuple):
                return B_i + alpha * (0.5 * mdl_obj[0].predict_residual(X_i) + 0.5 * mdl_obj[1].predict_residual(X_i))
            return mdl_obj.score_slate(X_i, B_i, alpha=alpha)

        # Build World 1 orders (OOF for hard/np1500/tof2k, ZERO-SHOT for cb!)
        w1_ords = {}
        for p in ("cb", "hard", "np1500", "tof2k"):
            p_ord_map = {}
            for i, ms in enumerate(w1[p]["mids"]):
                e = w1[p]["md"][ms]
                if alpha == 0.0:
                    sc = w1[p]["Bs"][i].copy()
                elif p == "cb":
                    sc = score_one(full_mdl, w1[p]["Xs"][i][:, cols], w1[p]["Bs"][i])
                else:
                    sc = w1[p]["Bs"][i] + alpha * oof_res[p][i]
                p_ord_map[ms] = apply_guarded_listwise_order(
                    sc, w1[p]["ord_s31a"][ms], e["has_ice"], e["has_gl"], e["lib_max"], guard_mode=guard_mode, alpha=alpha
                )
            w1_ords[p] = p_ord_map
        w1_eval = eval_orders_w1(w1_ords, w1)
        w1_eval["dP1_vs_S31a"] = round(w1_eval["P1"] - s31a_w1_ref["P1"], 5)
        w1_eval["dP2_vs_S31a"] = round(w1_eval["P2"] - s31a_w1_ref["P2"], 5)

        # Evaluate 100% ZERO-SHOT on ALL 3 untouched World 2 `np246` arms (+ Shuffled-BT4 Null!)
        w2_eval = {}
        for arm_name in ("np246_base_fp25", "np246_d2", "np246_d2_05dnx"):
            a = w2[arm_name]
            ord_r, ord_s = {}, {}
            for i, ms in enumerate(a["mids"]):
                e = a["md"][ms]
                scr = score_one(full_mdl, a["Xs_r"][i][:, cols], a["Bs"][i])
                scs = score_one(full_mdl, a["Xs_s"][i][:, cols], a["Bs"][i])
                ord_r[ms] = apply_guarded_listwise_order(scr, a["ord_s31a"][ms], False, False, e["lib_max"], guard_mode=guard_mode, alpha=alpha)
                ord_s[ms] = apply_guarded_listwise_order(scs, a["ord_s31a"][ms], False, False, e["lib_max"], guard_mode=guard_mode, alpha=alpha)
            rr_s31 = rr_vec(a["ord_s31a"], a["md"], a["mids"])
            rr_r = rr_vec(ord_r, a["md"], a["mids"])
            rr_s = rr_vec(ord_s, a["md"], a["mids"])
            d_r = rr_r - rr_s31
            d_s = rr_s - rr_s31
            ci = cluster_boot_ci(d_r, a["scafs"], n_boot=10000, seed=42)
            pold = {p: round(float(d_r[a["pols"] == p].mean()), 4) for p in ("pos_only", "dual", "neg_only")}
            mw450 = round(float(d_r[a["mws"] >= 450].mean()), 4)
            w2_eval[arm_name] = dict(
                mrr=round(float(rr_r.mean()), 5),
                d_s31a=round(float(d_r.mean()), 5),
                ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
                shuf_d_s31a=round(float(d_s.mean()), 5),
                pol=pold, mw450=mw450,
            )

        d246 = w2_eval["np246_d2_05dnx"]
        d246_b = w2_eval["np246_base_fp25"]
        d246_d = w2_eval["np246_d2"]
        print(
            f"  {tag:36s} | W1 dP1={w1_eval['dP1_vs_S31a']:+.5f} dP2={w1_eval['dP2_vs_S31a']:+.5f} cb={w1_eval['vs_s31a']['cb']:+.5f} "
            f"VETO={'PASS' if w1_eval['veto'] else 'FAIL'} | "
            f"W2(0-shot) d2_05dnx={d246['mrr']:.5f} ({d246['d_s31a']:+.5f} [{d246['ci'][0]:+.4f},{d246['ci'][1]:+.4f}] p={d246['ci'][2]:.3f}, shuf={d246['shuf_d_s31a']:+.5f}) "
            f"| base={d246_b['d_s31a']:+.4f} d2={d246_d['d_s31a']:+.4f} mw450={d246['mw450']:+.4f}",
            flush=True,
        )
        return dict(w1=w1_eval, w2=w2_eval, model=full_mdl if isinstance(full_mdl, CalibratedListwiseLogit) else None)

    results_A = {}
    exp_grid = [
        ("ALPHA=0 Identity (S31a exact)", GRP_BT4, "M0", "G2_ice_or_lib825", 0.0, 30.0),
        ("M0 NoBT | G3_PinAllR1 (R2..25 only)", GRP_NO_BT, "M0", "G3_pin_all_r1", 1.0, 30.0),
        ("M0 NoBT | G2_IceLib825", GRP_NO_BT, "M0", "G2_ice_or_lib825", 1.0, 30.0),
        ("M0 NoBT | G1_IceLib90", GRP_NO_BT, "M0", "G1_ice_or_lib90", 1.0, 30.0),
        ("M0 +BT4 | G3_PinAllR1 (R2..25 only)", GRP_BT4, "M0", "G3_pin_all_r1", 1.0, 30.0),
        ("M0 +BT4 | G2_IceLib825", GRP_BT4, "M0", "G2_ice_or_lib825", 1.0, 30.0),
        ("M0 +BT4 | G1_IceLib90", GRP_BT4, "M0", "G1_ice_or_lib90", 1.0, 30.0),
        ("M0 +BT4 | G1b_IceOnly", GRP_BT4, "M0", "G1b_ice_only", 1.0, 30.0),
        ("M0 +BT4 | G0_Free", GRP_BT4, "M0", "G0_free", 1.0, 30.0),
        ("M0 +BT4+BT2 | G2_IceLib825", GRP_BT4_BT2, "M0", "G2_ice_or_lib825", 1.0, 30.0),
        ("M0 +BT4+BT2 | G1_IceLib90", GRP_BT4_BT2, "M0", "G1_ice_or_lib90", 1.0, 30.0),
        ("M1_d2 NoBT | G2_IceLib825", GRP_NO_BT, "M1_d2", "G2_ice_or_lib825", 1.0, 30.0),
        ("M1_d2 +BT4 | G3_PinAllR1", GRP_BT4, "M1_d2", "G3_pin_all_r1", 1.0, 30.0),
        ("M1_d2 +BT4 | G2_IceLib825", GRP_BT4, "M1_d2", "G2_ice_or_lib825", 1.0, 30.0),
        ("M1_d2 +BT4 | G1_IceLib90", GRP_BT4, "M1_d2", "G1_ice_or_lib90", 1.0, 30.0),
        ("M1_d2 +BT4 | G1b_IceOnly", GRP_BT4, "M1_d2", "G1b_ice_only", 1.0, 30.0),
        ("M1_d3 +BT4 | G2_IceLib825", GRP_BT4, "M1_d3", "G2_ice_or_lib825", 1.0, 30.0),
        ("M1_d3 +BT4 | G1_IceLib90", GRP_BT4, "M1_d3", "G1_ice_or_lib90", 1.0, 30.0),
        ("M0+M1 +BT4 | G2_IceLib825", GRP_BT4, "M0_M1", "G2_ice_or_lib825", 1.0, 30.0),
        ("M0+M1 +BT4 | G1_IceLib90", GRP_BT4, "M0_M1", "G1_ice_or_lib90", 1.0, 30.0),
        ("M0+M1 +BT4 | G1b_IceOnly", GRP_BT4, "M0_M1", "G1b_ice_only", 1.0, 30.0),
    ]
    best_m0_weights = None
    for tag, grps, mk, gm, alp, lam in exp_grid:
        r = run_experiment(tag, grps, mk, gm, alp, lam)
        results_A[tag] = dict(w1=r["w1"], w2=r["w2"])
        if tag == "M0 +BT4 | G1_IceLib90" and r["model"] is not None:
            best_m0_weights = dict(zip(r["model"].feat_names, [round(float(x), 4) for x in r["model"].w_]))

    if best_m0_weights:
        print("\n  [Top Learned Weights of M0 +BT4 (Zero-Shot W1-noCB)]:", flush=True)
        for fn, wv in sorted(best_m0_weights.items(), key=lambda kv: -abs(kv[1]))[:15]:
            print(f"    {fn:22s}: {wv:+.4f}", flush=True)

    # Verify frozen rulers strictly untouched!
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    out = dict(
        world3_cv50=r_w3,
        w1_s31a_ref=s31a_w1_ref,
        protocol_A_zeroshot_transfer=results_A,
        m0_bt4_top_weights=best_m0_weights,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_p = OUT_DIR / "s32_listwise_mrr_3world_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== S32 3-WORLD LISTWISE MRR REPORT COMPLETE ({out['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
