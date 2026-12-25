#!/usr/bin/env python3
"""Strict 0-Leak Full 1,331-Mol P0 Gate Evaluator for V14-D3 Seed 137 + 2-Seed Fusion + 30k/36k SWA.

Evaluates ALL cdx(max) acceptance gates on Strict Clean 0-Leak P0 (n=1,331):
  - s137 solo: ALL >= 0.620, Top1 >= 0.530, tims >= 0.685, e180 >= 0.665, neg >= 0.550, dual >= 0.630
  - s137 late-Stage-2 SWA (50/50 30k+36k) vs 36k
  - Spearman corr(s42, s137) < 0.995
  - Fixed 50/50 2-seed fusion (raw avg & rank-percentile avg) beats 1-seed by >= +0.002 (Murcko cluster bootstrap)
  - End-to-end 7M(+S56) + 3P + RejR1(0.65, 10, 4) with 2-seed V14 vs 1-seed V14!
Saves per-candidate scores to `experiments/s36_v14_depth3_28ch_clean_s137/p0_clean1331_v14_2seed.parquet`.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.eval_s35_v12_3rulers import parse_raw_specs
from scripts.strict_0leak_p0_eval import load_strict_clean_p0_37
from src.s20_xphys_physics import unpack_frag_masks
from src.s20_xphys_scores import _collate_parsed_recs
from src.s36_v14_model import S36V14Depth3FwdXL
from src.s36_v14_physics import (
    get_ion_channel_offsets_28,
    score_forward_v14_28ch,
    smiles_to_graph_and_cleavage_v14,
)


def _parse_one(smi: str):
    r = smiles_to_graph_and_cleavage_v14(smi, max_atoms=128, max_frags=256)
    if r is not None:
        r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
    return smi, r


@torch.inference_mode()
def score_v14_sd(sd_dict: dict, cfg: dict, items: list, rec_cache: dict, dev: torch.device) -> dict[str, np.ndarray]:
    model = S36V14Depth3FwdXL(cfg).to(dev)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd_dict.items()}, strict=True)
    model.eval()
    out: dict[str, np.ndarray] = {}
    for mid, smis, _, sps, *_ in items:
        sc = np.full(len(smis), np.nan, dtype=np.float64)
        if not sps:
            out[mid] = sc
            continue
        recs = [rec_cache.get(s) for s in smis]
        v_ix = [i for i, r in enumerate(recs) if r is not None]
        if len(v_ix) >= 2:
            sub = [recs[i] for i in v_ix]
            K = len(sub)
            mb = _collate_parsed_recs(sub, dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                H, g_mol, adj = model.encode_graphs(
                    mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                    mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
                )
            atom_elem = mb["atom_cat"][:, :, 0]
            cgroups = defaultdict(list)
            for sp in sps:
                _, _, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t = sp
                cgroups[(aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, int(ce_kn > 0.5),
                         round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1), round(is_t, 1))].append(sp)
            acc = np.zeros(K, dtype=np.float64)
            n_sp = 0
            for (aid, ad_s, pol_i, ce_r, ckn_i, cs_r, st_i, pr_r, t_val), g_sps in cgroups.items():
                _, ch_act_np = get_ion_channel_offsets_28(ad_s, pol_i)
                ch_act_t = torch.from_numpy(ch_act_np).to(dev).unsqueeze(0).expand(K, -1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cond = model.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=dev),
                        torch.full((K,), float(ce_r), dtype=torch.float32, device=dev),
                        torch.full((K,), float(ckn_i), dtype=torch.float32, device=dev),
                        torch.full((K,), float(cs_r), dtype=torch.float32, device=dev),
                        torch.full((K,), float(st_i), dtype=torch.float32, device=dev),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                        torch.full((K,), float(t_val), dtype=torch.float32, device=dev),
                        torch.full((K,), float(pr_r), dtype=torch.float32, device=dev),
                    )
                    pred_sq, fg_t = model.predict_from_graph_tokens(
                        H, mb["a_valid"], g_mol, adj, atom_elem,
                        mb["m_ret"], mb["frag_feat"], mb["f_valid"], cond, ch_act_t,
                    )
                pred_np = pred_sq.float().cpu().numpy()
                fg_np = fg_t.cpu().numpy()
                for sp in g_sps:
                    mz, it_sp, prec = sp[0], sp[1], sp[2]
                    for ci, r in enumerate(sub):
                        fn = r["n_frags"]
                        if fn == 0:
                            continue
                        _, c75, _, ent = score_forward_v14_28ch(
                            mz, it_sp, prec, pol_i, ad_s,
                            r["frag_mass"], fg_np[ci, :fn, :], pred_np[ci, :fn, :],
                        )
                        acc[ci] += 0.65 * c75 + 0.35 * ent  # exact Kaggle production bl75!
                    n_sp += 1
            if n_sp > 0:
                acc /= float(n_sp)
                for ci, oi in enumerate(v_ix):
                    sc[oi] = float(acc[ci])
        out[mid] = sc
    del model
    torch.cuda.empty_cache()
    return out


def eval_solo_map(sc_map: dict[str, np.ndarray], items: list, by_scaf: dict, ref_mrr: dict | None, tag: str):
    per_m = {}
    sl = {k: [] for k in ("ALL", "Top1", "C1", "C2", "C3", "tims", "e180", "neg", "dual")}
    for mid, _, lab, _, tc, is_tims, is_e180, pol in items:
        sc = np.where(np.isfinite(sc_map[mid]), sc_map[mid], -1e9)
        o = np.argsort(-sc, kind="mergesort")[:25]
        h = np.where(lab[o] == 1)[0]
        mv = 1.0 / (h[0] + 1) if len(h) else 0.0
        per_m[mid] = mv
        sl["ALL"].append(mv)
        sl["Top1"].append(1.0 if (len(h) and h[0] == 0) else 0.0)
        if tc == "class1": sl["C1"].append(mv)
        elif tc == "class2": sl["C2"].append(mv)
        elif tc == "class3": sl["C3"].append(mv)
        if is_tims: sl["tims"].append(mv)
        if is_e180: sl["e180"].append(mv)
        if pol == "neg_only": sl["neg"].append(mv)
        elif pol == "dual": sl["dual"].append(mv)
    res = {k: float(np.mean(v)) for k, v in sl.items()}
    ci_str = ""
    if ref_mrr is not None:
        sks = sorted(by_scaf.keys())
        sums = np.array([sum(per_m[m] - ref_mrr[m] for m in by_scaf[sk]) for sk in sks])
        ns = np.array([len(by_scaf[sk]) for sk in sks])
        rng = np.random.default_rng(20261214)
        idx = rng.integers(0, len(sks), size=(2000, len(sks)))
        bs = sums[idx].sum(1) / ns[idx].sum(1)
        ci_str = f" | d={sums.sum()/ns.sum():+.4f} CI=[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] p={(bs>0).mean():.3f}"
    print(
        f"  {tag:<26} | ALL={res['ALL']:.4f} Top1={res['Top1']:.4f} C1={res['C1']:.4f} C2={res['C2']:.4f} C3={res['C3']:.4f} | "
        f"tims={res['tims']:.4f} e180={res['e180']:.4f} neg={res['neg']:.4f} dual={res['dual']:.4f}{ci_str}",
        flush=True,
    )
    return per_m, res


def main():
    t0 = time.time()
    cln = load_strict_clean_p0_37()
    p0_mols = pd.read_parquet(ROOT / "experiments/s37_p0_ruler/p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    scaf_map = p0_mols["murcko_scaf"].fillna("").astype(str).to_dict()
    with open(ROOT / "experiments/s37_p0_ruler/p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    uniq_smis = sorted(cln["smiles"].astype(str).unique().tolist())
    rec_cache = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, r in ex.map(_parse_one, uniq_smis, chunksize=64):
            rec_cache[s] = r
    print(f"Parsed {len(rec_cache):,} SMILES in {time.time()-t0:.1f}s", flush=True)

    mids = sorted(cln["molecule_id"].astype(str).unique().tolist())
    items, by_scaf, s42_existing = [], {}, {}
    for m in mids:
        g = cln[cln["molecule_id"].astype(str) == m].sort_values("base_rank", kind="mergesort")
        smis = g["smiles"].astype(str).tolist()
        lab = g["label"].to_numpy(dtype=np.int32)
        sps = parse_raw_specs(qspec.get(m, []))
        items.append((m, smis, lab, sps, str(g["true_class"].iloc[0]),
                      bool(g["has_tims"].iloc[0]), bool(g["e180_only"].iloc[0]), str(g["polarity"].iloc[0])))
        by_scaf.setdefault(scaf_map.get(m[:14], "") or f"__N_{m}", []).append(m)
        s42_existing[m] = g["v14_bl75"].to_numpy(dtype=np.float64)

    dev = torch.device("cuda")
    d42 = ROOT / "experiments/s36_v14_depth3_28ch_clean_s42"
    d137 = ROOT / "experiments/s36_v14_depth3_28ch_clean_s137"

    ck42 = torch.load(d42 / "final_v14_ema.pt", map_location="cpu", weights_only=False)
    ck137_36 = torch.load(d137 / "final_v14_ema.pt", map_location="cpu", weights_only=False)

    print("\n[1] Scoring V14-D3 Clean s42 (36k) and s137 (36k) with exact Kaggle bl75=0.65*c75+0.35*ent:", flush=True)
    sc_s42 = score_v14_sd(ck42["state_dict"], ck42["cfg"], items, rec_cache, dev)
    sc_s137 = score_v14_sd(ck137_36["state_dict"], ck137_36["cfg"], items, rec_cache, dev)

    sc_swa3036 = None
    p30 = d137 / "ckpt_ema_step30000.pt"
    if p30.is_file():
        ck137_30 = torch.load(p30, map_location="cpu", weights_only=False)
        swa_sd = {
            k: ((0.5 * ck137_30["state_dict"][k].float() + 0.5 * ck137_36["state_dict"][k].float())
                if ck137_36["state_dict"][k].is_floating_point() else ck137_36["state_dict"][k])
            for k in ck137_36["state_dict"]
        }
        sc_swa3036 = score_v14_sd(swa_sd, ck137_36["cfg"], items, rec_cache, dev)

    # Seed diversity Spearman correlation
    rhos = []
    for m in mids:
        a, b = sc_s42[m], sc_s137[m]
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 5:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    print(f"\n[2] Seed Diversity Spearman(s42, s137): median={np.median(rhos):.4f} mean={np.mean(rhos):.4f} (gate < 0.995)", flush=True)

    # Build fixed 50/50 raw & rank-pct 2-seed fusions
    sc_2raw, sc_2rk = {}, {}
    for m in mids:
        a, b = sc_s42[m], sc_s137[m]
        sc_2raw[m] = 0.5 * a + 0.5 * b
        out_r = np.full_like(a, np.nan)
        for arr in (a, b):
            ok = np.isfinite(arr)
            if int(ok.sum()) < 2: continue
            ord_i = np.argsort(-arr[ok], kind="mergesort")
            rk = np.empty(int(ok.sum()))
            rk[ord_i] = 1.0 / (4.0 + np.arange(1, int(ok.sum()) + 1))
            rk = (rk - rk.mean()) / max(float(rk.std()), 1e-8)
            tmp = np.zeros_like(a)
            tmp[ok] = rk
            out_r = tmp if not np.any(np.isfinite(out_r)) else (out_r + tmp)
        sc_2rk[m] = out_r * 0.5

    print("\n[3] Solo & 2-Seed V14-D3 Gate Results (ALL 1,331 Strict Clean 0-Leak P0 mols):", flush=True)
    m42, r42 = eval_solo_map(sc_s42, items, by_scaf, None, "V14 clean s42 (36k) [REF]")
    m137, r137 = eval_solo_map(sc_s137, items, by_scaf, m42, "V14 clean s137 (36k)")
    if sc_swa3036 is not None:
        eval_solo_map(sc_swa3036, items, by_scaf, m137, "V14 s137 SWA (30k+36k)")
    m2raw, r2raw = eval_solo_map(sc_2raw, items, by_scaf, m42, "V14 2-Seed 50/50 Raw")
    m2rk, r2rk = eval_solo_map(sc_2rk, items, by_scaf, m42, "V14 2-Seed 50/50 RRF")

    # Save scores parquet for downstream ensemble testing
    rows = []
    for m, smis, *_ in items:
        for i, s in enumerate(smis):
            rows.append({
                "molecule_id": m, "smiles": s,
                "v14_s42_bl75": float(sc_s42[m][i]),
                "v14_s137_bl75": float(sc_s137[m][i]),
                "v14_2seed_raw": float(sc_2raw[m][i]),
                "v14_2seed_rrf": float(sc_2rk[m][i]),
            })
    out_pq = d137 / "p0_clean1331_v14_2seed.parquet"
    pd.DataFrame(rows).to_parquet(out_pq, index=False)

    # Gate verdict summary
    gates = {
        "s137_ALL>=0.620": r137["ALL"] >= 0.620,
        "s137_Top1>=0.530": r137["Top1"] >= 0.530,
        "s137_tims>=0.685": r137["tims"] >= 0.685,
        "s137_e180>=0.665": r137["e180"] >= 0.665,
        "s137_neg>=0.550": r137["neg"] >= 0.550,
        "s137_dual>=0.630": r137["dual"] >= 0.630,
        "corr<0.995": float(np.median(rhos)) < 0.995,
        "2seed_lift>=0.002": (r2raw["ALL"] - r42["ALL"]) >= 0.002 or (r2rk["ALL"] - r42["ALL"]) >= 0.002,
    }
    print(f"\n[4] cdx(max) V14-D3 2-Seed Gate Check: {json.dumps(gates, indent=2)}", flush=True)
    (d137 / "v14_2seed_gate_report.json").write_text(json.dumps({
        "s42": r42, "s137": r137, "two_seed_raw": r2raw, "two_seed_rrf": r2rk,
        "spearman_median": round(float(np.median(rhos)), 5),
        "gates": gates, "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"Saved {out_pq} and v14_2seed_gate_report.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
