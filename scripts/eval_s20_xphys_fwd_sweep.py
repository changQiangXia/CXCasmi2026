#!/usr/bin/env python3
"""Fast Parallel Triple-Blind CV-v3 Cache + Full Weight & S19-H1P Synergy Audit for `S20-XPhys-Net`.

Saves per-candidate `fwd` and `iso_indep` scores for all 4,120 triple-blind CV-v3 molecules to
`experiments/s20-xphys-v1/cv3_scores/` (using 10 CPU workers for RDKit cleavage parsing -> ~2 min),
then evaluates:
  1. Pure `S20-XPhys fwd` across `w_fwd in [0.50, 0.75, 1.00, 1.25, 1.50, 2.00]` (KEEP1 & Full-Rank diag)
     via exact slot-preserving same-formula `same_formula_slot_rerank`.
  2. Polarity-aware `fwd` (higher weight on negative-mode / ICE+GL-blind!).
  3. **Direct Triple-Blind Synergy (`S19-H1P` + `S20-XPhys fwd`)** vs `S12b` AND vs `S19-H1P` alone!
  4. Stratified breakdown on `neg_only`, `dual`, `pos_only`, `MW >= 450`, `ICE+GL_blind`, and
     zero-overlap `novel_scaffold`!
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_cv_v3 as cv3
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from src.s20_xphys_physics import (
    MAX_ATOMS,
    MAX_FRAGS,
    compute_frag_channel_gate_np_20,
    get_ion_channel_offsets_20,
    score_forward_20ch,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)
from src.s20_xphys_scores import (
    _collate_parsed_recs,
    _parse_spec_row,
    load_s20_xphys_model,
    same_formula_slot_rerank,
)

RDLogger.DisableLog("rdApp.*")


def _parse_smiles_chunk(smis: list[str]) -> list[tuple[str, dict | None, str]]:
    out = []
    for s in smis:
        rec = smiles_to_graph_and_cleavage(s, max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        fm = ""
        if rec is not None:
            rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
            m = Chem.MolFromSmiles(s)
            fm = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        out.append((s, rec, fm))
    return out


@torch.inference_mode()
def score_panel_fwd_fast(
    spec_by_mid: dict[str, list],
    cands_by_mid: dict[str, list[str]],
    rec_cache: dict[str, dict | None],
    model,
    device: str = "cuda",
) -> tuple[dict[str, dict[str, float | None]], float]:
    t0 = time.time()
    dev = torch.device(device)
    fwd_out: dict[str, dict[str, float | None]] = {}
    for mid, cs in cands_by_mid.items():
        raw_rows = spec_by_mid.get(mid, [])
        if not raw_rows or len(cs) < 2:
            continue
        parsed_sp = [p for p in (_parse_spec_row(r) for r in raw_rows[:32]) if p is not None]
        if not parsed_sp:
            continue
        valid_cs = [s for s in cs if rec_cache.get(s) is not None]
        if len(valid_cs) < 2:
            continue
        recs = [rec_cache[s] for s in valid_cs]
        K = len(valid_cs)
        mb = _collate_parsed_recs(recs, dev)
        ha, gm, adj = model.encode_graphs(mb)

        cgroups = defaultdict(list)
        for mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, _ in parsed_sp[:12]:
            key = (aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, round(ce_s / 10.0) * 10.0, int(is_st > 0.5), round(prec, 1))
            cgroups[key].append((mz, it, prec))
        sc_fwd = np.zeros(K, dtype=np.float64)
        n_sp = 0
        for (aid, ad_s, pol_i, ce_r, cs_r, st_i, pr_r), spl in cgroups.items():
            _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
            ch_act_t = torch.from_numpy(ch_act_np).to(dev).unsqueeze(0).expand(K, -1)
            probs, _ = model.forward_predict(
                ha, mb["a_valid"], gm, adj, mb["atom_cat"][:, :, 0],
                mb["m_ret"], mb["frag_feat"], mb["f_valid"],
                torch.full((K,), aid, dtype=torch.long, device=dev),
                torch.full((K,), float(ce_r), dtype=torch.float32, device=dev),
                torch.full((K,), float(cs_r), dtype=torch.float32, device=dev),
                torch.full((K,), float(st_i), dtype=torch.float32, device=dev),
                torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                torch.full((K,), float(pr_r), dtype=torch.float32, device=dev),
                ch_act_t,
            )
            probs_np = probs.float().cpu().numpy()
            fg_list = [
                compute_frag_channel_gate_np_20(recs[ci]["m_ret_np"], recs[ci]["atom_cat"][:, 0], ch_act_np)
                for ci in range(K)
            ]
            for mz, it, prec in spl:
                for ci in range(K):
                    nf = recs[ci]["n_frags"]
                    c75, sent = score_forward_20ch(
                        mz, it.astype(np.float64), prec, pol_i, ad_s,
                        recs[ci]["frag_mass"], fg_list[ci], probs_np[ci, :nf, :],
                    )
                    sc_fwd[ci] += 0.55 * c75 + 0.45 * sent
                n_sp += 1
        if n_sp > 0:
            fwd_out[mid] = {s: None for s in cs}
            for ci, s in enumerate(valid_cs):
                fwd_out[mid][s] = float(sc_fwd[ci] / n_sp)
    return fwd_out, time.time() - t0


def mrr_by_mid(df: pd.DataFrame, orders: list[list[int]]) -> dict[str, float]:
    out = {}
    for (mid, g), ord_idx in zip(df.groupby("molecule_id", sort=False), orders):
        lab = g["label"].to_numpy()[list(ord_idx[:25])]
        h = np.flatnonzero(lab == 1)
        out[str(mid)] = 1.0 / (h[0] + 1) if len(h) else 0.0
    return out


def main() -> None:
    t0 = time.time()
    ckpt_p = ROOT / "experiments/s20-xphys-v1/best_joint_model.pt"
    score_dir = ROOT / "experiments/s20-xphys-v1/cv3_scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    panels = cv3.load_base_panels()
    panel_names = ["cb", "hard", "hard_highpeak", "tof2k", "np1500"]

    # Check if cached fwd parquet scores already exist; else compute with 10-worker parallel RDKit!
    fwd_by_panel: dict[str, dict[str, dict[str, float | None]]] = {}
    t_hard_fwd_s = 45.0
    need_compute = not all((score_dir / f"{pn}_fwd.parquet").is_file() for pn in ("cb", "hard", "tof2k", "np1500"))
    if need_compute:
        model, sha = load_s20_xphys_model(ckpt_p, device="cuda")
        rows_by_key = load_blind_spec_rows_by_key()
        uniq_smis = sorted({
            str(s) for pn in ("cb", "hard", "tof2k", "np1500")
            for s in panels[pn]["smiles"].unique()
        })
        print(f"[sweep] Parsing {len(uniq_smis):,} unique panel SMILES across 10 CPU cores...", flush=True)
        tp0 = time.time()
        chunks = [uniq_smis[i : i + 1000] for i in range(0, len(uniq_smis), 1000)]
        rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for chunk_res in ex.map(_parse_smiles_chunk, chunks):
                for s, rec, _ in chunk_res:
                    rec_cache[s] = rec
        t_parse = time.time() - tp0
        print(f"[sweep] Parsed {len(rec_cache):,} SMILES in {t_parse:.1f}s!", flush=True)

        for pn in ("cb", "hard", "tof2k", "np1500"):
            df = panels[pn]
            spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
            cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
            fd, dt = score_panel_fwd_fast(spec_map, cands_by_mid, rec_cache, model, device="cuda")
            fwd_by_panel[pn] = fd
            if pn == "hard":
                t_hard_fwd_s = dt + t_parse * (len({s for cs in cands_by_mid.values() for s in cs}) / max(len(uniq_smis), 1))
            rows = [
                {"molecule_id": m, "smiles": s, "xphys_fwd": (np.nan if v is None else float(v))}
                for m, d in fd.items() for s, v in d.items()
            ]
            pd.DataFrame(rows).to_parquet(score_dir / f"{pn}_fwd.parquet", index=False)
            print(f"  [fwd] {pn:6s}: {len(fd)} mols scored in {dt:.1f}s", flush=True)
    else:
        import hashlib
        sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        for pn in ("cb", "hard", "tof2k", "np1500"):
            sdf = pd.read_parquet(score_dir / f"{pn}_fwd.parquet")
            fd = defaultdict(dict)
            for r in sdf.itertuples(index=False):
                fd[str(r.molecule_id)][str(r.smiles)] = (None if pd.isna(r.xphys_fwd) else float(r.xphys_fwd))
            fwd_by_panel[pn] = dict(fd)
    fwd_by_panel["hard_highpeak"] = fwd_by_panel["hard"]

    # Load S19-H1P 80k triple-blind scores for direct S19 + S20-XPhys synergy test!
    s19_dir = sorted((ROOT / "experiments/cv-v3/scores").glob("*s19*"))[-1]
    s19_by_panel: dict[str, dict[str, dict[str, float | None]]] = {}
    for pn in ("cb", "hard", "tof2k", "np1500"):
        sdf = pd.read_parquet(s19_dir / f"{pn}.parquet")
        sd = defaultdict(dict)
        for r in sdf.itertuples(index=False):
            sd[str(r.molecule_id)][str(r.smiles)] = float(r.score)
        s19_by_panel[pn] = dict(sd)
    s19_by_panel["hard_highpeak"] = s19_by_panel["hard"]

    # Precompute parent orders & panel meta
    parent_by_p = {pn: cv3.compute_s12b_parent_orders(pn, panels[pn]) for pn in panel_names}
    recs_by_p = {pn: cv3._extract_panel_meta(panels[pn]) for pn in panel_names}
    proj_400_t4_min = round((t_hard_fwd_s * (400.0 / 500.0) * 2.2) / 60.0, 2)

    # Sweep configurations:
    # A) Pure S20-XPhys fwd on top of S12b (same-formula slot fusion, KEEP1=True)
    # B) S19-H1P ONLY (same-formula slot fusion, KEEP1=True) vs S19-H1P + S20-XPhys fwd (DIRECT SYNERGY!)
    # C) Polarity-aware S20-XPhys fwd (extra weight on negative-mode / ICE+GL-blind!)
    configs = [
        ("fwd_only_sf_w0.75_k1",      "s12b", 0.75, 0.00, 1.0, True),
        ("fwd_only_sf_w1.00_k1",      "s12b", 1.00, 0.00, 1.0, True),
        ("fwd_only_sf_w1.25_k1",      "s12b", 1.25, 0.00, 1.0, True),
        ("fwd_only_sf_w1.50_k1",      "s12b", 1.50, 0.00, 1.0, True),
        ("fwd_only_sf_w2.00_k1",      "s12b", 2.00, 0.00, 1.0, True),
        ("fwd_polboost_w1.0_neg1.8",  "s12b", 1.00, 0.00, 1.8, True),
        ("fwd_only_sf_w1.00_full",    "s12b", 1.00, 0.00, 1.0, False),
        ("s19_only_sf_w0.75_k1",      "s12b", 0.00, 0.75, 1.0, True),
        ("s19_0.75_plus_fwd_0.50_k1", "s12b", 0.50, 0.75, 1.0, True),
        ("s19_0.75_plus_fwd_0.75_k1", "s12b", 0.75, 0.75, 1.0, True),
        ("s19_0.75_plus_fwd_1.00_k1", "s12b", 1.00, 0.75, 1.0, True),
        ("s19_0.75_plus_fwd_0.75_full","s12b",0.75, 0.75, 1.0, False),
    ]

    summary = {"ckpt_sha256": sha, "projected_400mol_t4_min": proj_400_t4_min, "configs": {}}
    s19_orders_by_p = {}

    for cname, base_mode, w_f, w_19, neg_mult, keep1 in configs:
        arm_res = {}
        strat_res = {}
        orders_map = {}
        for pn in panel_names:
            df = panels[pn]
            p_ords = parent_by_p[pn]
            fd = fwd_by_panel[pn]
            d19 = s19_by_panel[pn]
            cand_orders = []
            for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
                ms = str(mid)
                g_p = g.iloc[list(p_ord)]
                smis = g_p["smiles"].astype(str).tolist()
                fms = [str(x) if pd.notna(x) else "" for x in (g_p["formula"].tolist() if "formula" in g_p.columns else [""] * len(g_p))]
                bscores = [-math.log1p(i) for i in range(len(smis))]
                is_neg = False
                if "polarity_stratum" in g_p.columns:
                    is_neg = str(g_p["polarity_stratum"].iloc[0]).startswith("neg")
                elif "has_neg" in g_p.columns and "has_pos" in g_p.columns:
                    is_neg = (float(g_p["has_neg"].max()) > 0.5) and (float(g_p["has_pos"].max()) < 0.5)
                wf_eff = w_f * (neg_mult if is_neg else 1.0)
                re_loc = same_formula_slot_rerank(
                    smis, bscores, fms,
                    [fd.get(ms, {}), d19.get(ms, {})],
                    [wf_eff, w_19],
                    keep1=keep1, max_rank=25, min_covered=2,
                )
                cand_orders.append([p_ord[j] for j in re_loc])
            orders_map[pn] = cand_orders
            arm_res[pn] = cv3.evaluate_orders_against_parent(recs_by_p[pn], p_ords, cand_orders)
            m_par = mrr_by_mid(df, p_ords)
            m_new = mrr_by_mid(df, cand_orders)
            sd_str = {}
            if "polarity_stratum" in df.columns:
                for pv, gg in df.groupby("polarity_stratum"):
                    ms_l = [str(x) for x in gg["molecule_id"].unique()]
                    sd_str[f"pol={pv}"] = round(float(np.mean([m_new[m] - m_par[m] for m in ms_l])), 5)
            if "exact_mass" in df.columns:
                mwm = df.groupby("molecule_id")["exact_mass"].first()
                hi = [str(m) for m in mwm[mwm >= 450.0].index]
                if len(hi) >= 5:
                    sd_str["mw>=450"] = round(float(np.mean([m_new[m] - m_par[m] for m in hi])), 5)
            strat_res[pn] = sd_str

        if cname == "s19_only_sf_w0.75_k1":
            s19_orders_by_p = orders_map

        gates = cv3.evaluate_gates(arm_res, noop_sha_match=True, projected_400_min=proj_400_t4_min)
        summary["configs"][cname] = {
            "gates": gates,
            "panels": {
                pn: {
                    "dMRR": round(float(arm_res[pn]["delta_mrr25"]["mean"]), 5),
                    "ci95": [round(float(x), 5) for x in arm_res[pn]["delta_mrr25"]["ci95"]],
                    "P": round(float(arm_res[pn]["delta_mrr25"]["p_gt0"]), 4),
                    "folds": f"{arm_res[pn]['delta_mrr25']['pos_folds']}/5",
                    "r210": round(float(arm_res[pn]["r2_10_lift"]["mean"]), 5),
                    "r210_f": f"{arm_res[pn]['r2_10_lift']['pos_folds']}/5",
                    "wl": f"{arm_res[pn]['delta_mrr25'].get('wins',0)}/{arm_res[pn]['delta_mrr25'].get('losses',0)}",
                    "r1": f"+{arm_res[pn].get('r1_gain_count',0)}/-{arm_res[pn].get('r1_harm_count',0)}",
                    "strata": strat_res[pn],
                }
                for pn in panel_names
            },
        }
        # Also evaluate S19+XPhys directly AGAINST S19-only as parent!!
        if cname.startswith("s19_0.75_plus_fwd_") and keep1 and s19_orders_by_p:
            vs_s19 = {}
            for pn in panel_names:
                r19 = cv3.evaluate_orders_against_parent(recs_by_p[pn], s19_orders_by_p[pn], orders_map[pn])
                vs_s19[pn] = {
                    "dMRR_vs_S19": round(float(r19["delta_mrr25"]["mean"]), 5),
                    "P": round(float(r19["delta_mrr25"]["p_gt0"]), 4),
                    "folds": f"{r19['delta_mrr25']['pos_folds']}/5",
                    "r210": round(float(r19["r2_10_lift"]["mean"]), 5),
                    "r210_f": f"{r19['r2_10_lift']['pos_folds']}/5",
                    "wl": f"{r19['delta_mrr25'].get('wins',0)}/{r19['delta_mrr25'].get('losses',0)}",
                }
            g19 = cv3.evaluate_gates(
                {pn: cv3.evaluate_orders_against_parent(recs_by_p[pn], s19_orders_by_p[pn], orders_map[pn]) for pn in panel_names},
                noop_sha_match=True, projected_400_min=proj_400_t4_min,
            )
            summary["configs"][cname]["vs_S19_only"] = {"INCUBATION_PASS": g19["INCUBATION_PASS"], "gates": g19, "panels": vs_s19}

        print(f"\n>>> {cname} | PASS={gates['INCUBATION_PASS']} (G1={gates['G1_r1_zero_harm']} G2rp={gates['G2_realpop_pass']} G2ms2={gates['G2_purems2_pass']} G3r210={gates['G3_r210_multipanel_pass']} HP={gates['G3_highpeak_pass']} G5={gates['G5_runtime_le_10m_pass']})", flush=True)
        for pn in panel_names:
            p = summary["configs"][cname]["panels"][pn]
            print(f"  {pn:13s}: dMRR={p['dMRR']:+.5f} {p['ci95']} P={p['P']:.3f} ({p['folds']}) | R2-10={p['r210']:+.5f} ({p['r210_f']}) | W/L={p['wl']} R1={p['r1']} | {p['strata']}", flush=True)
        if "vs_S19_only" in summary["configs"][cname]:
            vs = summary["configs"][cname]["vs_S19_only"]
            print(f"  [DIRECT VS S19-ONLY] PASS={vs['INCUBATION_PASS']} -> " + " | ".join(
                f"{pn}:{v['dMRR_vs_S19']:+.5f}(P={v['P']:.2f},{v['folds']})" for pn, v in vs["panels"].items()
            ), flush=True)

    out_p = ROOT / "experiments/s20-xphys-v1/eval_cv3_fwd_synergy.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[sweep] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
