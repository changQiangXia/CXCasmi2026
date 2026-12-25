#!/usr/bin/env python3
"""Diagnostic on STRICT Fold-1 `P_2K_f1 (N=400)` for Host-Approved (#751373)
Transductive Test-Set Cross-Molecule Spectral Propagation (Molecular Networking).

Tests:
  1. Pairwise Modified Cosine (GNPS greedy 1-to-1 peak matching, direct + Δm-shifted)
     between all 400 Fold-1 timsTOF molecules (same polarity, excluding self).
  2. Correlation between Modified Cosine edge weight and TRUE structure Morgan Tanimoto.
  3. Zero-label Transductive Belief Propagation:
       For each unknown molecule i and candidate c:
         net_score(i, c) = sum_{j != i, mod_cos(i,j) >= tau} W(i,j) * conf(j) * sum_{k in topK(j)} p(j,k) * Tanimoto(c, cand_{j,k})
     Measured strictly via paired molecule bootstrap against Base_5fam (FPNet + FLARE-v1 + FLARE-v2 + FIORA-OS)
     on Fold-1 `P_2K_f1` ONLY (ZERO Fold-0 / NP250 / P_CB touching!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.eval_fiora_timstof_gates import load_panel_with_base_families

BENCH_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_PATH = ROOT / "experiments/transductive_net_fold1_bench.json"


def prep_spec(qmz: np.ndarray, qit: np.ndarray, top_k: int = 60) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(qmz, dtype=np.float64)
    it = np.asarray(qit, dtype=np.float64)
    if len(mz) == 0:
        return np.empty(0), np.empty(0)
    mx = float(it.max())
    if mx <= 0:
        return np.empty(0), np.empty(0)
    it = it / mx
    keep = it >= 0.005
    if not np.any(keep):
        keep = np.ones_like(it, dtype=bool)
    mz, it = mz[keep], it[keep]
    if len(mz) > top_k:
        idx = np.argsort(-it)[:top_k]
        mz, it = mz[idx], it[idx]
    # Standard GNPS sqrt(intensity) L2-normalized vector
    w = np.sqrt(it)
    norm = float(np.linalg.norm(w))
    if norm <= 0:
        return np.empty(0), np.empty(0)
    return mz, w / norm


def modified_cosine(
    mz1: np.ndarray,
    w1: np.ndarray,
    p1: float,
    mz2: np.ndarray,
    w2: np.ndarray,
    p2: float,
    tol: float = 0.015,
) -> tuple[float, int]:
    """Exact greedy 1-to-1 GNPS Modified Cosine (direct + Δm-shifted peaks)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0
    dm = p1 - p2
    # Candidate pairs: |mz1[i] - mz2[j]| <= tol OR |(mz1[i] - mz2[j]) - dm| <= tol
    diff = mz1[:, None] - mz2[None, :]
    m_dir = np.abs(diff) <= tol
    m_shf = np.abs(diff - dm) <= tol
    mask = m_dir | m_shf
    ii, jj = np.where(mask)
    if len(ii) == 0:
        return 0.0, 0
    prods = w1[ii] * w2[jj]
    order = np.argsort(-prods)
    used1 = np.zeros(len(mz1), dtype=bool)
    used2 = np.zeros(len(mz2), dtype=bool)
    score = 0.0
    n_match = 0
    for idx in order:
        a = int(ii[idx])
        b = int(jj[idx])
        if (not used1[a]) and (not used2[b]):
            used1[a] = True
            used2[b] = True
            score += float(prods[idx])
            n_match += 1
    return min(1.0, score), n_match


def z_within_mol(df: pd.DataFrame, col: str) -> np.ndarray:
    vals = df[col].to_numpy(dtype=np.float64)
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("molecule_id", sort=False).groups.items():
        arr = vals[idx]
        m = np.isfinite(arr)
        if int(m.sum()) >= 2:
            s = float(np.std(arr[m]))
            if s > 1e-8:
                out[idx[m]] = np.clip((arr[m] - float(np.mean(arr[m]))) / s, -3.0, 3.0)
    return out


def eval_mrr_map(df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    rr: dict[str, float] = {}
    labels = df["label"].to_numpy(dtype=np.int8)
    for mid, idx in df.groupby("molecule_id", sort=False).groups.items():
        sc = np.nan_to_num(score[idx], nan=-1e9)
        lb = labels[idx]
        order = np.argsort(-sc, kind="mergesort")
        pos = np.where(lb[order] == 1)[0]
        rr[str(mid)] = 1.0 / float(pos[0] + 1) if (len(pos) > 0 and pos[0] < 25) else 0.0
    return rr


def paired_boot(base_rr: dict[str, float], new_rr: dict[str, float], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    keys = sorted(base_rr.keys())
    b = np.array([base_rr[k] for k in keys], dtype=np.float64)
    n = np.array([new_rr[k] for k in keys], dtype=np.float64)
    d = n - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = d[idx].mean(axis=1)
    return dict(
        base_mrr=float(b.mean()),
        new_mrr=float(n.mean()),
        delta=float(d.mean()),
        ci_lo=float(np.percentile(boots, 2.5)),
        ci_hi=float(np.percentile(boots, 97.5)),
        p_pos=float(np.mean(boots > 0)),
        n_win=int(np.sum(d > 1e-12)),
        n_loss=int(np.sum(d < -1e-12)),
    )


def main() -> None:
    t0 = time.perf_counter()
    print("=== Loading STRICT Fold-1 P_2K_f1 (N=400) ===", flush=True)
    df, specs_by_mid = load_panel_with_base_families("P_2K", fold=1)
    fiora_df = pd.read_parquet(BENCH_DIR / "p2k_fiora_preds.parquet")[["molecule_id", "smiles", "fiora"]].drop_duplicates(["molecule_id", "smiles"])
    df = df.merge(fiora_df, on=["molecule_id", "smiles"], how="left")

    sp = pd.read_parquet(ROOT / "experiments/clean-eval-v3/cohort_timstof2000_spec_idx.parquet")
    mids = sorted(df["molecule_id"].astype(str).unique())
    sp = sp[sp["molecule_id"].astype(str).isin(set(mids))]
    prec_by_mid_ad: dict[tuple[str, str], float] = {}
    for r in sp.itertuples(index=False):
        prec_by_mid_ad[(str(r.molecule_id), str(r.adduct))] = float(r.precursor_mz)

    # Pick representative stepped/highest-peak spectrum per (mid, adduct)
    rep_spec: dict[str, dict[str, tuple[np.ndarray, np.ndarray, float]]] = {m: {} for m in mids}
    for m in mids:
        for ad, ev, steps, qmz, qit in specs_by_mid.get(m, []):
            pmz = prec_by_mid_ad.get((m, ad))
            if pmz is None:
                continue
            pmz_a, w_a = prep_spec(qmz, qit)
            if len(pmz_a) < 3:
                continue
            # Prefer stepped (len(steps)>1) or larger peak count
            cur = rep_spec[m].get(ad)
            if cur is None or len(pmz_a) > len(cur[0]):
                rep_spec[m][ad] = (pmz_a, w_a, pmz)

    # Compute Morgan fingerprints (r=2, 2048) for all unique SMILES
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache = {}
    for smi in df["smiles"].astype(str).unique():
        mol = Chem.MolFromSmiles(smi)
        fp_cache[smi] = mgen.GetFingerprint(mol) if mol is not None else None

    # True SMILES per molecule (ONLY for diagnostic correlation — NEVER used in propagation!)
    true_smi_by_mid = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        trows = grp[grp["label"] == 1]
        if len(trows) > 0:
            true_smi_by_mid[str(mid)] = str(trows["smiles"].iloc[0])

    # Compute pairwise Modified Cosine graph across all 400 Fold-1 molecules
    n = len(mids)
    mid_to_i = {m: i for i, m in enumerate(mids)}
    edges: list[tuple[int, int, float, int, float]] = []  # (i, j, mod_cos, n_match, true_tan)
    adj: dict[int, list[tuple[int, float, int]]] = {i: [] for i in range(n)}

    t_g = time.perf_counter()
    for i in range(n):
        mi = mids[i]
        for j in range(i + 1, n):
            mj = mids[j]
            best_s = 0.0
            best_m = 0
            for ad in ("[M+H]+", "[M-H]-"):
                if ad in rep_spec[mi] and ad in rep_spec[mj]:
                    mz1, w1, p1 = rep_spec[mi][ad]
                    mz2, w2, p2 = rep_spec[mj][ad]
                    # Skip pairs with huge >250 Da mass diff to focus on realistic biotransformations/analogs
                    if abs(p1 - p2) > 250.0:
                        continue
                    sc, nm = modified_cosine(mz1, w1, p1, mz2, w2, p2, tol=0.015)
                    if sc > best_s:
                        best_s = sc
                        best_m = nm
            if best_s >= 0.45 and best_m >= 3:
                fp_i = fp_cache.get(true_smi_by_mid.get(mi, ""))
                fp_j = fp_cache.get(true_smi_by_mid.get(mj, ""))
                tt = float(DataStructs.TanimotoSimilarity(fp_i, fp_j)) if (fp_i is not None and fp_j is not None) else np.nan
                edges.append((i, j, best_s, best_m, tt))
                adj[i].append((j, best_s, best_m))
                adj[j].append((i, best_s, best_m))
    dt_g = time.perf_counter() - t_g

    print(f"Pairwise 400x400 Modified Cosine graph built in {dt_g:.2f}s | edges(>=0.45, >=3 peaks)={len(edges)}", flush=True)
    # Report edge density & true-Tanimoto enrichment by threshold
    rng = np.random.default_rng(42)
    rand_tans = []
    for _ in range(2000):
        a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
        if a != b:
            fa, fb = fp_cache.get(true_smi_by_mid.get(mids[a], "")), fp_cache.get(true_smi_by_mid.get(mids[b], ""))
            if fa is not None and fb is not None:
                rand_tans.append(DataStructs.TanimotoSimilarity(fa, fb))
    print(f"  Random pair baseline true Tanimoto: mean={np.mean(rand_tans):.4f} median={np.median(rand_tans):.4f}", flush=True)

    thresh_stats = {}
    for tau, min_m in [(0.50, 3), (0.60, 4), (0.70, 5), (0.80, 5)]:
        sub = [e for e in edges if e[2] >= tau and e[3] >= min_m]
        mols_cov = len({e[0] for e in sub} | {e[1] for e in sub})
        tans = [e[4] for e in sub if np.isfinite(e[4])]
        frac_gt04 = float(np.mean([t >= 0.40 for t in tans])) if tans else 0.0
        frac_gt06 = float(np.mean([t >= 0.60 for t in tans])) if tans else 0.0
        thresh_stats[f"tau={tau}_m>={min_m}"] = dict(
            n_edges=len(sub),
            mols_with_nbr=mols_cov,
            mean_true_tan=round(float(np.mean(tans)), 4) if tans else None,
            frac_tan_ge_04=round(frac_gt04, 4),
            frac_tan_ge_06=round(frac_gt06, 4),
        )
        print(
            f"  tau>={tau:.2f} (match>={min_m}): edges={len(sub):4d} | mols_covered={mols_cov:3d}/{n} ({mols_cov/n:.1%}) | "
            f"mean_true_Tan={np.mean(tans) if tans else 0:.4f} | Tan>=0.40: {frac_gt04:.1%} | Tan>=0.60: {frac_gt06:.1%}",
            flush=True,
        )

    # Zero-label Transductive Belief Propagation on top of Base_4fam (FPNet + FLARE-v1 + FLARE-v2 + FIORA-OS)
    z_fp = z_within_mol(df, "fr_score")
    z_fl1 = z_within_mol(df, "rawpeak_flare")
    z_fl2 = z_within_mol(df, "rawpeak_flare_v2")
    z_fi = z_within_mol(df, "fiora")
    base_sc = (z_fp + z_fl1 + z_fl2 + z_fi) / 4.0
    base_rr = eval_mrr_map(df, base_sc)
    print(f"\nBase_4fam P_2K_f1 (N=400) MRR={np.mean(list(base_rr.values())):.5f}", flush=True)

    # Compute per-molecule predicted top-3 candidate distribution (softmax temp=0.5) + margin confidence
    mol_top: dict[int, tuple[float, list[tuple[float, Any]]]] = {}
    groups = df.groupby("molecule_id", sort=False).groups
    for m, idx in groups.items():
        i = mid_to_i[str(m)]
        sc = base_sc[idx]
        smis = df["smiles"].iloc[idx].astype(str).tolist()
        ord_i = np.argsort(-sc, kind="mergesort")
        top_k = ord_i[:3]
        logits = (sc[top_k] - sc[top_k[0]]) / 0.5
        probs = np.exp(logits)
        probs /= probs.sum()
        margin = float(sc[ord_i[0]] - sc[ord_i[1]]) if len(ord_i) >= 2 else 1.0
        conf = float(1.0 / (1.0 + np.exp(-2.0 * (margin - 0.3))))  # smooth margin confidence in (0,1)
        mol_top[i] = (conf, [(float(p), fp_cache[smis[int(k)]]) for p, k in zip(probs, top_k) if fp_cache[smis[int(k)]] is not None])

    prop_results = {}
    for tau, min_m in [(0.55, 4), (0.65, 4), (0.75, 5)]:
        net_raw = np.zeros(len(df), dtype=np.float64)
        n_active_mols = 0
        for m, idx in groups.items():
            i = mid_to_i[str(m)]
            nbrs = [(j, w) for j, w, nm in adj[i] if w >= tau and nm >= min_m]
            if not nbrs:
                continue
            n_active_mols += 1
            # Top 5 neighbors by edge weight
            nbrs = sorted(nbrs, key=lambda x: -x[1])[:5]
            smis = df["smiles"].iloc[idx].astype(str).tolist()
            w_sum = 0.0
            acc = np.zeros(len(idx), dtype=np.float64)
            for j, w_ij in nbrs:
                conf_j, top_j = mol_top[j]
                if not top_j:
                    continue
                eff_w = (w_ij ** 2) * conf_j
                w_sum += eff_w
                for ci, smi in enumerate(smis):
                    fpc = fp_cache.get(smi)
                    if fpc is None:
                        continue
                    t_exp = sum(pj * DataStructs.TanimotoSimilarity(fpc, fpj) for pj, fpj in top_j)
                    acc[ci] += eff_w * t_exp
            if w_sum > 0:
                net_raw[idx] = acc / w_sum

        # Only z-score active molecules; inactive stay 0.0!
        df["_net_tmp"] = net_raw
        z_net = z_within_mol(df, "_net_tmp")
        for alpha in (0.10, 0.20, 0.35):
            new_rr = eval_mrr_map(df, base_sc + alpha * z_net)
            res = paired_boot(base_rr, new_rr)
            key = f"tau={tau}_m={min_m}_a={alpha}"
            prop_results[key] = dict(active_mols=n_active_mols, **res)
            print(
                f"  [Transductive tau>={tau:.2f} m>={min_m} alpha={alpha:.2f}] active={n_active_mols:3d}/400 | "
                f"MRR {res['base_mrr']:.5f} -> {res['new_mrr']:.5f} ({res['delta']:+.5f}, CI [{res['ci_lo']:+.5f}, {res['ci_hi']:+.5f}], "
                f"p={res['p_pos']:.3f}, W/L={res['n_win']}/{res['n_loss']})",
                flush=True,
            )

    OUT_PATH.write_text(
        json.dumps(
            dict(
                total_s=round(time.perf_counter() - t0, 2),
                n_mols=n,
                rand_tan_mean=round(float(np.mean(rand_tans)), 4),
                thresh_stats=thresh_stats,
                propagation=prop_results,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print(f"Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
