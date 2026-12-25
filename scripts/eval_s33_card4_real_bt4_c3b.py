#!/usr/bin/env python3
"""Real-World End-to-End Card 4 Test: ACTUAL BT-4 MolNet Spectral Analog Parents (X_frag + X_nl
+ Exact Greedy Modified Cosine) + Test<->Test Top-1 Relay -> 4-Lock Editor (14 Forward + 7 Reverse
Enzymatic SMARTS) on:
  1. Real `np246` 35 truths absent from `blend25` (19 in 26..100 + 16 true Class-3b absent from Top-100!)
  2. Real `CV5.0` truths absent from `v2-pool` top-25 slates (real timsTOF spectra)!
  3. Exact shuffled-spectrum negative control on BOTH!

Pure CPU/RDKit — runs cleanly in parallel with RTX 4080 Card 3 training.
STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from scipy import sparse

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_blacktech_molnet import (
    N_FRAG_BINS,
    N_NL_BINS,
    _bin_spectrum_peaks,
    _exact_greedy_cosine,
    _parse_spec_row_standalone,
    _select_diverse_query_specs,
    adduct_to_neutral_mass,
    build_molnet_ref_index,
)
from src.s33_biosyn_editor import (
    BIOSYN_RULES_14,
    BiosynRule,
    _COMPILED_RXNS,
    _alert_names,
    _fast_2bond_cov,
    _has_diagnostic_nl,
    sascorer,
)

SPEC_WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
TRAIN_STRUCTS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet"
OUT_PATH = ROOT / "experiments/s33_research/card4_real_bt4_c3b_report.json"

REVERSE_RULES_7: tuple[BiosynRule, ...] = (
    BiosynRule("rev_O_demethylation", "[OX2:1][CH3]>>[OX2H:1]", -14.015650064, "-CH2", "CYP450", None, 0.0, 0.01, False),
    BiosynRule("rev_N_demethylation", "[NX3:1][CH3]>>[NX3H:1]", -14.015650064, "-CH2", "CYP450", None, 0.0, 0.01, False),
    BiosynRule("rev_O_deacetylation", "[OX2:1][C](=[O])[CH3]>>[OX2H:1]", -42.010564684, "-C2H2O", "esterase", None, 0.0, 0.01, False),
    BiosynRule("rev_O_dehexosylation", "[OX2:1][C]1[O][C]([CH2][OH])[C]([OH])[C]([OH])[C]1[OH]>>[OX2H:1]", -162.052823424, "-C6H10O5", "glucosidase", None, 0.0, 0.01, False),
    BiosynRule("rev_O_desulfation", "[OX2:1][S](=[O])(=[O])[OH]>>[OX2H:1]", -79.956814859, "-SO3", "sulfatase", None, 0.0, 0.01, False),
    BiosynRule("rev_dehydroxylation", "[c:1][OX2H]>>[cH:1]", -15.994914620, "-O", "reductase", None, 0.0, 0.01, False),
    BiosynRule("rev_decarboxylation", "[c:1][C](=[O])[OH]>>[cH:1]", -43.989829240, "-CO2", "decarboxylase", None, 0.0, 0.01, False),
)
ALL_RULES_21 = BIOSYN_RULES_14 + REVERSE_RULES_7
ALL_RXNS_21 = {**_COMPILED_RXNS, **{r.name: AllChem.ReactionFromSmarts(r.smarts) for r in REVERSE_RULES_7}}
RULE_DMS = np.array([r.delta_mass for r in ALL_RULES_21], dtype=np.float64)


def retrieve_bt4_bio_parents_batch(
    queries: list[tuple[str, list, str]],  # (mid, raw_specs, exclude_ik14)
    ref_index: dict,
    sid_to_smi: dict[int, str],
    sid_to_ik14: dict[int, str],
    top_k_parents: int = 24,
) -> dict[str, list[tuple[float, str, str]]]:
    """Batch sparse BT-4 search (X_frag + X_nl + exact greedy mod-cosine) filtered to exact 21-rule ΔM!"""
    q_items = {"pos": [], "neg": []}
    q_f_rows = {"pos": [], "neg": []}; q_f_cols = {"pos": [], "neg": []}; q_f_vals = {"pos": [], "neg": []}
    q_n_rows = {"pos": [], "neg": []}; q_n_cols = {"pos": [], "neg": []}; q_n_vals = {"pos": [], "neg": []}
    excl_by_mid = {mid: ex for mid, _, ex in queries}
    best_by_mid: dict[str, dict[str, tuple[float, str, str]]] = {mid: {} for mid, _, _ in queries}

    for mid, raw_specs, _ in queries:
        parsed = [p for r in raw_specs if (p := _parse_spec_row_standalone(r)) is not None]
        if not parsed:
            continue
        for mz_a, it_a, prec, add, pol_i, _ in _select_diverse_query_specs(parsed, max_specs=4):
            q_nm = adduct_to_neutral_mass(prec, add)
            if q_nm is None:
                continue
            pt = "pos" if pol_i > 0 else "neg"
            pm, pw, fb, fw, nb, nw = _bin_spectrum_peaks(mz_a, it_a, prec, top_k=36)
            if len(pm) == 0:
                continue
            ri = len(q_items[pt])
            q_items[pt].append((mid, float(prec), float(q_nm), pm, pw))
            if len(fb):
                q_f_rows[pt].append(np.full(len(fb), ri, dtype=np.int32)); q_f_cols[pt].append(fb); q_f_vals[pt].append(fw)
            if len(nb):
                q_n_rows[pt].append(np.full(len(nb), ri, dtype=np.int32)); q_n_cols[pt].append(nb); q_n_vals[pt].append(nw)

    for pt in ("pos", "neg"):
        ql = q_items[pt]
        if not ql:
            continue
        blk = ref_index[pt]
        r_sids = blk["sids"]; r_precs = blk["precs"]; r_nms = blk["nms"]
        p_off = blk["p_off"]; p_mz = blk["p_mz"]; p_w = blk["p_w"]
        nq = len(ql)
        Qf = sparse.csr_matrix(
            (np.concatenate(q_f_vals[pt]) if q_f_vals[pt] else np.empty(0, np.float32),
             (np.concatenate(q_f_rows[pt]) if q_f_rows[pt] else np.empty(0, np.int32),
              np.concatenate(q_f_cols[pt]) if q_f_cols[pt] else np.empty(0, np.int32))),
            shape=(nq, N_FRAG_BINS),
        )
        Qn = sparse.csr_matrix(
            (np.concatenate(q_n_vals[pt]) if q_n_vals[pt] else np.empty(0, np.float32),
             (np.concatenate(q_n_rows[pt]) if q_n_rows[pt] else np.empty(0, np.int32),
              np.concatenate(q_n_cols[pt]) if q_n_cols[pt] else np.empty(0, np.int32))),
            shape=(nq, N_NL_BINS),
        )
        Xt_f = blk["X_frag"].T.tocsr()
        Xt_n = blk["X_nl"].T.tocsr()
        for b0 in range(0, nq, 64):
            b1 = min(nq, b0 + 64)
            Sf = (Qf[b0:b1] @ Xt_f).toarray()
            Sn = (Qn[b0:b1] @ Xt_n).toarray()
            Scomb = np.maximum(Sf, Sn) + 0.35 * np.minimum(Sf, Sn)
            del Sf, Sn
            for li in range(b1 - b0):
                mid, q_prec, q_nm, q_pm, q_pw = ql[b0 + li]
                row_s = Scomb[li]
                # Vectorized exact 21-rule ΔM mask (ppm <= 20 ppm, |d_prec| >= 0.05, |d_nm| >= 0.05)!
                dm_arr = q_nm - r_nms
                # Quick coarse bounding before exact check
                ok = (np.abs(r_precs - q_prec) >= 0.05) & (np.abs(dm_arr) >= 0.05) & (np.abs(dm_arr) <= 250.0) & (row_s >= 0.12)
                c_idx = np.flatnonzero(ok)
                if len(c_idx) == 0:
                    continue
                # Filter to exact 21-rule ΔM (<= 20 ppm)
                dms_c = dm_arr[c_idx][:, None]  # (K, 1)
                tol_da = max(q_nm * 20e-6, 0.015)
                rule_hit = np.any(np.abs(dms_c - RULE_DMS[None, :]) <= tol_da, axis=1)
                c_idx = c_idx[rule_hit]
                if len(c_idx) == 0:
                    continue
                if len(c_idx) > 96:
                    c_idx = c_idx[np.argpartition(-row_s[c_idx], 96)[:96]]
                ex_ik = excl_by_mid[mid]
                bmap = best_by_mid[mid]
                for ri in c_idx:
                    ri_i = int(ri)
                    sid = int(r_sids[ri_i])
                    ik = sid_to_ik14.get(sid, "")
                    if not ik or (ex_ik and ik == ex_ik):
                        continue
                    smi = sid_to_smi.get(sid, "")
                    if not smi:
                        continue
                    s0, s1 = int(p_off[ri_i]), int(p_off[ri_i + 1])
                    sm, sd, sn = _exact_greedy_cosine(q_pm, q_pw, q_prec, p_mz[s0:s1], p_w[s0:s1], float(r_precs[ri_i]))
                    sc_v = max(sm, sn, sd)
                    if sc_v < 0.18:
                        continue
                    if ik not in bmap or sc_v > bmap[ik][0]:
                        bmap[ik] = (sc_v, smi, ik)
            del Scomb

    return {mid: sorted(bm.values(), key=lambda x: -x[0])[:top_k_parents] for mid, bm in best_by_mid.items()}


def propose_21rule_4lock(parent_list: list[tuple[float, str, str]], raw_specs: list, max_sa: float = 6.0, ppm_tol: float = 10.0) -> list[dict]:
    parsed = [p for r in raw_specs if (p := _parse_spec_row_standalone(r)) is not None]
    nms = [nm for p in parsed if (nm := adduct_to_neutral_mass(p[2], p[3])) is not None]
    if not nms:
        return []
    q_nm = float(np.median(nms))
    nl_hits = {r.name: (_has_diagnostic_nl(parsed, r.nl_mass, r.nl_tol_da, r.nl_min_rel) if r.nl_mass is not None else (False, 0.0)) for r in ALL_RULES_21}

    seen_iks = set()
    props = []
    for bt4_cos, p_smi, p_ik in parent_list:
        p_mol = Chem.MolFromSmiles(p_smi)
        if p_mol is None:
            continue
        p_mass = float(rdMolDescriptors.CalcExactMolWt(p_mol))
        dm_need = q_nm - p_mass
        matched = [r for r in ALL_RULES_21 if abs(dm_need - r.delta_mass) / max(q_nm, 1.0) * 1e6 <= (ppm_tol + 3.0)]
        if not matched:
            continue
        p_sa = float(sascorer.calculateScore(p_mol))
        p_alerts = _alert_names(p_mol)
        p_prods = []
        for r in matched:
            has_nl, nl_rel = nl_hits[r.name]
            if r.require_nl and not has_nl:
                continue
            try:
                raw_p = ALL_RXNS_21[r.name].RunReactants((p_mol,))
            except Exception:
                continue
            loc_seen = set()
            for tup in raw_p[:12]:
                if not tup:
                    continue
                cm = tup[0]
                try:
                    Chem.SanitizeMol(cm)
                    c_ik = Chem.MolToInchiKey(cm)[:14]
                    c_smi = Chem.MolToSmiles(cm, canonical=True)
                except Exception:
                    continue
                if c_ik in seen_iks or c_ik in loc_seen or c_ik == p_ik:
                    continue
                cmass = float(rdMolDescriptors.CalcExactMolWt(cm))
                ppm = abs(cmass - q_nm) / max(q_nm, 1.0) * 1e6
                if ppm > ppm_tol:
                    continue
                c_sa = float(sascorer.calculateScore(cm))
                if c_sa > max_sa or (c_sa - p_sa) > 2.0:
                    continue
                if _alert_names(cm) - p_alerts:
                    continue
                c_cov, _ = _fast_2bond_cov(cm, parsed)
                loc_seen.add(c_ik)
                p_prods.append(dict(
                    smiles=c_smi, ik14=c_ik, rule=r.name, bt4_cos=round(bt4_cos, 3),
                    ppm=round(ppm, 2), sa=round(c_sa, 2), cov=round(c_cov, 3),
                    score=round(bt4_cos + 0.6 * c_cov + 0.3 * nl_rel, 4),
                ))
        p_prods.sort(key=lambda x: (-x["score"], x["ppm"]))
        for x in p_prods[:3]:
            if x["ik14"] not in seen_iks:
                seen_iks.add(x["ik14"])
                props.append(x)
    props.sort(key=lambda x: (-x["score"], x["ppm"]))
    return props[:12]


def eval_query_set(name: str, q_rows: list[tuple[str, list, str, str]], ref: dict, sid_to_smi: dict, sid_to_ik14: dict, extra_relay_parents: dict[str, list[tuple[float, str, str]]] | None = None) -> dict:
    # Real + Shuffled control!
    real_q = [(mid, specs, tik) for mid, specs, tik, _ in q_rows]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(q_rows))
    for i in range(len(q_rows)):
        if perm[i] == i and len(q_rows) > 1:
            perm[i] = (i + 1) % len(q_rows)
    shuf_q = [(q_rows[i][0], q_rows[int(perm[i])][1], q_rows[i][2]) for i in range(len(q_rows))]

    p_real = retrieve_bt4_bio_parents_batch(real_q, ref, sid_to_smi, sid_to_ik14, top_k_parents=24)
    p_shuf = retrieve_bt4_bio_parents_batch(shuf_q, ref, sid_to_smi, sid_to_ik14, top_k_parents=24)

    res = {}
    for sa_lim in (4.5, 6.0):
        hits3, hits12, shuf3, n_p, n_prop = 0, 0, 0, 0, 0
        by_tag = Counter(); h3_by_tag = Counter(); rules = Counter(); hits_detail = []
        for idx, (mid, specs, tik, tag) in enumerate(q_rows):
            by_tag[tag] += 1
            plist = list(p_real.get(mid, []))
            if extra_relay_parents and mid in extra_relay_parents:
                plist.extend(extra_relay_parents[mid])
                plist.sort(key=lambda x: -x[0])
            if plist:
                n_p += 1
            props = propose_21rule_4lock(plist, specs, max_sa=sa_lim, ppm_tol=10.0)
            if props:
                n_prop += 1
            iks = [x["ik14"] for x in props]
            if tik in iks[:3]:
                hits3 += 1; h3_by_tag[tag] += 1
                h = props[iks.index(tik)]
                rules[h["rule"]] += 1
                hits_detail.append(dict(mid=mid, tag=tag, rank=iks.index(tik) + 1, **h))
            if tik in iks:
                hits12 += 1
            # Shuffled control
            s_specs = q_rows[int(perm[idx])][1]
            s_props = propose_21rule_4lock(p_shuf.get(mid, []), s_specs, max_sa=sa_lim, ppm_tol=10.0)
            if tik in [x["ik14"] for x in s_props[:3]]:
                shuf3 += 1

        print(
            f"  [{name} | SA<={sa_lim}] n={len(q_rows)} parents_found={n_p} proposed={n_prop} | "
            f"Rec@3={hits3}/{len(q_rows)} ({100*hits3/max(len(q_rows),1):.2f}%) Rec@12={hits12} | "
            f"Shuf@3={shuf3} | by_tag={dict(h3_by_tag)}/{dict(by_tag)} | rules={dict(rules)}",
            flush=True,
        )
        res[f"sa_{sa_lim}"] = dict(
            n=len(q_rows), parents_found=n_p, proposed=n_prop,
            rec3=hits3, rec12=hits12, shuf3=shuf3,
            by_tag=dict(by_tag), h3_by_tag=dict(h3_by_tag),
            rules=dict(rules), hits=hits_detail[:15],
        )
    return res


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    ref = build_molnet_ref_index(
        SPEC_WORK_DIR, TRAIN_STRUCTS,
        cache_path=ROOT / "experiments/s32_research/features_v2/molnet_ref_v2_mixed.npz",
        prefer_timstof=False, verify_sha=True,
    )
    ts = pd.read_parquet(TRAIN_STRUCTS, columns=["sid", "smiles", "inchikey14"])
    sid_to_smi = dict(zip(ts["sid"].astype(int), ts["smiles"].astype(str)))
    sid_to_ik14 = dict(zip(ts["sid"].astype(int), ts["inchikey14"].astype(str).str[:14]))

    # 1) np246 missing-from-blend25 (19 miss25-in-100 + 16 true Class-3b absent from Top-100)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    np_id = pd.read_parquet(ROOT / "experiments/cv42_ruler/np250_identity_map.parquet")
    ik_map = dict(zip(np_id["molecule_id"].astype(str), np_id["stored_inchikey14"].astype(str).str[:14]))
    smap_np = pa.load_np246_specs()

    # Build Test<->Test Top-1 high-confidence pool from np246 (purely zero-leakage predicted Top-1s!)
    test_top1 = []
    np_rows = []
    for mid, g in top100.groupby("molecule_id", sort=False):
        ms = str(mid)
        g_s = g.sort_values("blend_d2_05dnx", ascending=False)
        r0 = g_s.iloc[0]
        r1 = g_s.iloc[1] if len(g_s) > 1 else r0
        margin = float(r0["blend_d2_05dnx"] - r1["blend_d2_05dnx"])
        smi0 = str(r0["smiles"])
        m0 = Chem.MolFromSmiles(smi0)
        if m0 is not None and margin >= 0.10:
            test_top1.append((ms, smi0, Chem.MolToInchiKey(m0)[:14], float(rdMolDescriptors.CalcExactMolWt(m0)), smap_np.get(ms, [])))
        in25 = g_s.iloc[:25]["is_truth"].sum() > 0
        in100 = g["is_truth"].sum() > 0
        if not in25:
            tag = "true_c3b" if not in100 else "miss25_in100"
            np_rows.append((ms, smap_np.get(ms, []), ik_map.get(ms, ""), tag))

    # Build Test<->Test relay parents for np_rows (using exact modified cosine against test_top1!)
    np_relay: dict[str, list[tuple[float, str, str]]] = {}
    parsed_top1 = []
    for t_mid, t_smi, t_ik, t_mass, t_specs in test_top1:
        ps = [p for r in t_specs if (p := _parse_spec_row_standalone(r)) is not None]
        if ps:
            parsed_top1.append((t_mid, t_smi, t_ik, t_mass, _select_diverse_query_specs(ps, max_specs=2)))
    for ms, q_specs, q_tik, _ in np_rows:
        ps = [p for r in q_specs if (p := _parse_spec_row_standalone(r)) is not None]
        nms = [nm for p in ps if (nm := adduct_to_neutral_mass(p[2], p[3])) is not None]
        if not nms:
            continue
        q_nm = float(np.median(nms))
        q_sel = _select_diverse_query_specs(ps, max_specs=2)
        cands = []
        for t_mid, t_smi, t_ik, t_mass, t_sel in parsed_top1:
            if t_mid == ms or t_ik == q_tik:
                continue
            dm = q_nm - t_mass
            if not np.any(np.abs(dm - RULE_DMS) <= max(q_nm * 20e-6, 0.015)):
                continue
            best_c = 0.0
            for qm, qi, qp, _, qpol, _ in q_sel:
                q_pm, q_pw, *_ = _bin_spectrum_peaks(qm, qi, qp, top_k=36)
                if len(q_pm) == 0: continue
                for tm, ti, tp, _, tpol, _ in t_sel:
                    if qpol != tpol: continue
                    t_pm, t_pw, *_ = _bin_spectrum_peaks(tm, ti, tp, top_k=36)
                    if len(t_pm) == 0: continue
                    sm, sd, sn = _exact_greedy_cosine(q_pm, q_pw, qp, t_pm, t_pw, tp)
                    best_c = max(best_c, sm, sd, sn)
            if best_c >= 0.30:
                cands.append((best_c, t_smi, t_ik))
        if cands:
            np_relay[ms] = sorted(cands, key=lambda x: -x[0])[:6]

    print(f"[np246] Testing {len(np_rows)} missing-25 mols (Test<->Test relay parents found for {len(np_relay)} mols)...", flush=True)
    res_np_bt4 = eval_query_set("np246_BT4_only", np_rows, ref, sid_to_smi, sid_to_ik14, extra_relay_parents=None)
    res_np_both = eval_query_set("np246_BT4+TestRelay", np_rows, ref, sid_to_smi, sid_to_ik14, extra_relay_parents=np_relay)

    # 2) CV5.0 absent from v2-pool top-25 slates!
    print("[CV5.0] Loading S31SlateStore + full timsTOF specs...", flush=True)
    store = pa.S31SlateStore(tier="S")
    raw_cv_specs = pa.build_full_cv50_specs(store)
    cv_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    mid_to_tsmi = dict(zip(cv_mols["molecule_id"].astype(str), cv_mols["truth_smiles"].astype(str)))

    cv_rows = []
    for it, sp_list in zip(store.cv50_items, raw_cv_specs):
        lbl = np.asarray(it["labels"])
        if lbl.sum() > 0:
            continue
        ms = str(it["molecule_id"])
        tsmi = mid_to_tsmi.get(ms, "")
        m = Chem.MolFromSmiles(tsmi) if tsmi else None
        if m is None:
            continue
        tik = Chem.MolToInchiKey(m)[:14]
        ns_specs = [
            SimpleNamespace(
                ms2_mzs=np.asarray(s["ms2_mzs"], dtype=np.float64),
                ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], dtype=np.float32),
                precursor_mz=float(s["precursor_mz"]),
                adduct=str(s["adduct"]),
                ionization_mode=str(s["ionization_mode"]),
                collision_energy_ev=s["collision_energy_ev"],
            )
            for s in sp_list
        ]
        cv_rows.append((ms, ns_specs, tik, "cv50_absent"))

    print(f"[CV5.0] Testing {len(cv_rows)} absent mols (real timsTOF spectra)...", flush=True)
    res_cv50 = eval_query_set("CV50_absent_BT4", cv_rows, ref, sid_to_smi, sid_to_ik14, extra_relay_parents=None)

    rep = dict(
        elapsed_s=round(time.time() - t0, 2),
        np246_bt4_only=res_np_bt4,
        np246_bt4_plus_relay=res_np_both,
        cv50_absent_bt4=res_cv50,
    )
    OUT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE in {rep['elapsed_s']}s] Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
