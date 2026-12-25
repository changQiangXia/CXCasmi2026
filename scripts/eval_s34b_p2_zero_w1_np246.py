#!/usr/bin/env python3
"""
P2 Zero-W1 Evaluation Battery (World 2 `np246`, 0.0% D2/DNX leakage, ZERO W1 files, ZERO BT-4!).
Evaluates `S34b-PureS28b-PoolRescue-A` directly on top of PURE `S28b` (`Outer[37]` vanilla + `Outer[41]` c2a —
ZERO `A1`, ZERO `S31a`, ZERO `S32`, ZERO `S33`, ZERO `BT-4`!).

HARD RULE: Never imports or reads ANY W1 (`cb/hard/np1500/tof2k`) file!
"""
from __future__ import annotations

import json
import pickle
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
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import _strict_vec, _strict_z
from src.s34_downstream_rescue import SafeTautScoreKey

OUT_JSON = ROOT / "experiments/s34_research/s34b_p2_np246_zero_w1_audit.json"


def boot_ci(diffs: np.ndarray, scafs: list[str], seed: int = 42):
    rng = np.random.default_rng(seed)
    by_c: dict[str, list[int]] = {}
    for i, c in enumerate(scafs):
        by_c.setdefault(c, []).append(i)
    grps = [np.asarray(v, dtype=np.int64) for v in by_c.values()]
    G = len(grps)
    bs = [float(np.concatenate([diffs[grps[i]] for i in rng.integers(0, G, size=G)]).mean()) for _ in range(2000)]
    return round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5), round(float(np.mean(np.array(bs) > 0)), 4)


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA

    with open(ROOT / "experiments/s34_research/pillar1_fish_scores_cache.pkl", "rb") as f:
        cache = pickle.load(f)

    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))

    np_mids, np_md, np_scafs, np_pols, np_mws = [], {}, [], [], []
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        tr = top100.loc[(top100["molecule_id"].astype(str) == ms) & (top100["is_truth"] == 1), "smiles"]
        sc = pa.murcko_scaf(str(tr.iloc[0])) if len(tr) else ""
        np_scafs.append(sc if sc else f"NO:{ms}")
        np_pols.append(str(g["polarity"].iloc[0]))
        np_mws.append(float(g["exact_mass"].median()))
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm,
            ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}),
            d2=d2_d, dnx=dnx_d,
        )

    # Pure S28b baseline (Outer[37] vanilla e160 + Outer[41] c2a; ZERO S31a/S32/S33/BT-4!)
    e_28 = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=[])
    c2_28 = pa.run_c2a_multi(e_28, np_md)[0]
    s28_post, s28_bm = {}, {}
    for ms in np_mids:
        o = c2_28[ms]
        s28_post[ms] = [np_md[ms]["smis"][i] for i in o]
        s28_bm[ms] = next((1.0 / (k + 1) for k, i in enumerate(o) if np_md[ms]["lbls"][i] == 1), 0.0)
    base_mrr = float(np.mean(list(s28_bm.values())))
    print(f"[PURE S28b BASELINE on 0%-leak np246] MRR={base_mrr:.5f} (R@25={sum(v>0 for v in s28_bm.values())}/246)", flush=True)

    sk = SafeTautScoreKey(64, 64)
    pols_a = np.asarray(np_pols)
    mws_a = np.asarray(np_mws)

    out = {"base_pure_s28b_mrr": round(base_mrr, 5), "configs": {}}
    configs = [
        ("TD_max1_3of3_m08",     1, 0.80, "topdown_pos", False),
        ("TD_max1_3of3_m10",     1, 1.00, "topdown_pos", False),
        ("TD_max1_3of3_m12",     1, 1.20, "topdown_pos", False),
        ("TD_max2_3of3_m10",     2, 1.00, "topdown_pos", False),
        ("TD_max3_3of3_m10",     3, 1.00, "topdown_pos", False),
        ("TD_max1_3of3_m08_med", 1, 0.80, "topdown_pos_and_sufmed", False),
        ("TD_max1_3of3_m10_med", 1, 1.00, "topdown_pos_and_sufmed", False),
        ("TD_max2_3of3_m10_med", 2, 1.00, "topdown_pos_and_sufmed", False),
        ("TD_max3_3of3_m10_med", 3, 1.00, "topdown_pos_and_sufmed", False),
        ("SHUF_max1_m10_med",    1, 1.00, "topdown_pos_and_sufmed", True),
        ("SHUF_max3_m10_med",    3, 1.00, "topdown_pos_and_sufmed", True),
    ]

    for cname, max_rep, mg, mode, shuf in configs:
        rng = np.random.default_rng(42)
        diffs, d_ex, d_mi = [], [], []
        nW = nL = resc = disp = chg = r1_chg = 0
        rks = []
        for ms in np_mids:
            cur25 = list(s28_post[ms])
            K = len(cur25)
            e = np_md[ms]
            kp = f"NP::{ms}"
            had_t = (s28_bm[ms] > 0.0)
            f_smis = cache["np_fish"].get(ms, [])
            if e["lib_max"] >= 0.85 or not f_smis:
                d = 0.0
            else:
                v10_u = {**e["n4"][0], **cache["v10_f"].get(kp, {})}
                v9_u = {**e["n4"][1], **cache["v9_f"].get(kp, {})}
                s22_1_u = {**e["s22_s1"], **cache["s22_1_f"].get(kp, {})}
                s22_2_u = {**e["s22_s2"], **cache["s22_2_f"].get(kp, {})}
                d2_u = {**e["d2"], **cache["np_d2_f"].get(ms, {})}
                dnx_u = {**e["dnx"], **cache["np_dnx_f"].get(ms, {})}
                cur_sks = {sk(s) for s in cur25 if sk(s)}
                vf, seen = [], set(cur_sks)
                for s in f_smis:
                    ks = sk(s)
                    if ks and ks not in seen and all(
                        s in dd and dd[s] is not None and np.isfinite(dd[s])
                        for dd in (v10_u, v9_u, s22_1_u, s22_2_u, d2_u, dnx_u)
                    ):
                        seen.add(ks)
                        vf.append(s)
                if not vf:
                    d = 0.0
                else:
                    union = cur25 + vf
                    def fz(ds):
                        zs = [_strict_z(_strict_vec(dd, union)[0])[0] for dd in ds if _strict_vec(dd, union)[1]]
                        return np.mean(zs, axis=0) if len(zs) == len(ds) else None
                    z4, zx, zd = fz([v10_u, v9_u]), fz([s22_1_u, s22_2_u]), fz([d2_u, dnx_u])
                    if z4 is None or zx is None or zd is None:
                        d = 0.0
                    else:
                        if shuf and len(vf) >= 2:
                            perm = rng.permutation(len(vf))
                            z4[K:] = z4[K:][perm]
                            zx[K:] = zx[K:][perm]
                            zd[K:] = zd[K:][perm]
                        ev = 0.35 * z4 + 0.35 * zx + 0.30 * zd
                        cut = max(1, K - 3)
                        picked = []
                        for j in np.argsort(-ev[K:], kind="stable"):
                            u = K + int(j)
                            if (
                                z4[u] > z4[cut:K].min()
                                and zx[u] > zx[cut:K].min()
                                and zd[u] > zd[cut:K].min()
                                and ev[u] >= ev[cut:K].min() + mg
                            ):
                                picked.append((union[u], u))
                            if len(picked) == max_rep:
                                break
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
                                    ok_pos = (
                                        z4[u] > z4[ii]
                                        and zx[u] > zx[ii]
                                        and zd[u] > zd[ii]
                                        and ev[u] > ev[ii] + mg
                                    )
                                    if not ok_pos:
                                        continue
                                    if mode == "topdown_pos_and_sufmed":
                                        suf_i = [idx_m[s] for s in fin[pos:]]
                                        if not (
                                            z4[u] > np.median(z4[suf_i])
                                            and zx[u] > np.median(zx[suf_i])
                                            and zd[u] > np.median(zd[suf_i])
                                            and ev[u] > np.median(ev[suf_i]) + mg
                                        ):
                                            continue
                                    ins = pos
                                    break
                                fin.insert(ins, s_new)
                            fin = fin[:K]
                            if fin[0] != cur25[0]:
                                r1_chg += 1
                            orig_t = {e["smis"][i] for i, y in enumerate(e["lbls"]) if y == 1}
                            flbl = [1 if (s in orig_t or sk(s) == ms) else 0 for s in fin]
                            m_new = next((1.0 / (k + 1) for k, y in enumerate(flbl) if y == 1), 0.0)
                            if (not had_t) and m_new > 0:
                                resc += 1
                                rks.append(flbl.index(1) + 1)
                            if had_t and m_new == 0:
                                disp += 1
                            d = m_new - s28_bm[ms]
            diffs.append(d)
            if had_t:
                d_ex.append(d)
            else:
                d_mi.append(d)
            if d > 1e-9:
                nW += 1
            elif d < -1e-9:
                nL += 1

        da = np.asarray(diffs, float)
        lo, hi, p0 = boot_ci(da, np_scafs)
        slices = {}
        for sn, mask in [
            ("pos_only", pols_a == "pos_only"),
            ("dual", pols_a == "dual"),
            ("neg_only", pols_a == "neg_only"),
            ("mw_ge_450", mws_a >= 450.0),
        ]:
            slices[sn] = dict(n=int(mask.sum()), dmrr=round(float(da[mask].mean()), 5), W=int((da[mask] > 1e-9).sum()), L=int((da[mask] < -1e-9).sum()))
        rec = dict(
            mrr=round(base_mrr + float(da.mean()), 5),
            dmrr=round(float(da.mean()), 5),
            ci=[lo, hi],
            p_gt0=p0,
            ex=round(float(np.mean(d_ex)), 5),
            mi=round(float(np.mean(d_mi)), 5),
            W=nW, L=nL, resc=resc, disp=disp, r1_chg=r1_chg, chg=chg,
            med_rk=round(float(np.median(rks)), 1) if rks else 0.0,
            rks=sorted(rks),
            slices=slices,
        )
        out["configs"][cname] = rec
        sl = " ".join(f"{k}:{v['dmrr']:+.4f}" for k, v in slices.items())
        print(f"  {cname:22s} | MRR={rec['mrr']:.5f} ({rec['dmrr']:+.5f}) CI[{lo:+.4f},{hi:+.4f}] p={p0:.3f} | ex={rec['ex']:+.5f} | {nW:2d}W/{nL:2d}L +{resc}/-{disp} chg={chg:3d} med_rk={rec['med_rk']:4.1f} | {sl}", flush=True)

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
