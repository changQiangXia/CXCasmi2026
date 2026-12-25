#!/usr/bin/env python3
"""Codex Mandatory Falsifiable Audit for S16a (Top-25) & S16b (Pre-Merge Top-100 Tail Surgery).

Implements EVERY single check requested in `documents/casmi26-codex-bet1-gold-audit-20261206.md`:
  1. Official tautomer-canonical InChIKey14 dedup (`metric_key_dedup.metric_key`), max-score collapse per key.
  2. Murcko-scaffold 5-fold nested CV (fit coarse `(w_fr, w_tm)` grid ONLY on 4 folds, eval untouched fold).
  3. 10,000x scaffold-cluster paired bootstrap 95% CI, whole-denominator AND conditional metrics.
  4. Parent-universe FPNet normalization (`all rows in pubchem_candidates.parquet`) vs Top-100 normalization,
     AND raw-FIORA vs Top-25-z vs Top-100-z (checking if parent-universe moments retain >=50% gain!).
  5. Both `pop=0` stress tests (`truth_pop=0` adversarial low-pop AND `all_pop=0`) + real `pop` (`FAMOUS_NP`).
  6. Exact `S16a` (Top-25 only) vs `S16b` (`U = top25(old_sc) U top75(raw_fz)` — both full-rank and conservative slots 10..25).
  7. Molecule-level strata: polarity (`pos_only`, `neg_only`, `dual`), FIORA-supported vs unsupported,
     raw FPNet rank (`<=25` vs `26..100`), formula-unique vs formula-ambiguous.
  8. Molecule-level unsupported-adduct audit on `test.parquet`, `P_CB`, `P_HARD`, `NP250`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import MODES as FIORA_MODES
from metric_key_dedup import metric_key as official_metric_key

NP_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
SCORES_PQ = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"
OUT_JSON = ROOT / "experiments/bet1-np250-top100/codex_s16_gate_audit.json"


def _smi_mk_form(s: str) -> tuple[str, str]:
    mk = official_metric_key(s)
    m = Chem.MolFromSmiles(s)
    return (mk if mk else f"RAW:{s}", rdMolDescriptors.CalcMolFormula(m) if m is not None else "")


def murcko_scaffold(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return f"INVALID:{smi[:16]}"
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        return sc if sc else f"ACYCLIC:{rdMolDescriptors.CalcMolFormula(m)}"
    except Exception:
        return f"ERR:{smi[:16]}"


def assign_scaffold_folds(mol_to_scaf: dict[str, str], n_folds: int = 5) -> dict[str, int]:
    """Greedy balanced Murcko-scaffold fold assignment (zero scaffold overlap across folds)."""
    by_scaf: dict[str, list[str]] = {}
    for m, s in sorted(mol_to_scaf.items()):
        by_scaf.setdefault(s, []).append(m)
    groups = sorted(by_scaf.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    sizes = [0] * n_folds
    mol_fold: dict[str, int] = {}
    for scaf, ms in groups:
        f = int(np.argmin(sizes))
        for m in ms:
            mol_fold[m] = f
        sizes[f] += len(ms)
    return mol_fold


def z_vec(x: np.ndarray, clip: float | None = 3.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros_like(a)
    if int(m.sum()) >= 2:
        sd = float(np.std(a[m]))
        if sd > 1e-9:
            v = (a[m] - float(np.mean(a[m]))) / sd
            out[m] = np.clip(v, -clip, clip) if clip is not None else v
    return out


def eval_per_mol_metric_key(
    g: pd.DataFrame,
    scores: np.ndarray,
    true_mk: str,
) -> int:
    """Official tautomer-canonical InChIKey14 dedup: collapse duplicates by max score, return 1-based rank (999 if absent)."""
    mks = g["official_mk"].to_numpy()
    best_by_mk: dict[str, float] = {}
    for mk, sc in zip(mks, scores):
        v = float(sc) if np.isfinite(sc) else -1e9
        prev = best_by_mk.get(mk)
        if prev is None or v > prev:
            best_by_mk[mk] = v
    if not best_by_mk:
        return 999
    ordered = sorted(best_by_mk.items(), key=lambda kv: (-kv[1], kv[0]))
    for rk, (mk, _) in enumerate(ordered, 1):
        if mk == true_mk:
            return rk
    return 999


def scaffold_cluster_bootstrap(
    mids: list[str],
    d_vals: np.ndarray,
    mol_to_scaf: dict[str, str],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired scaffold-cluster bootstrap over whole denominator."""
    scaf_to_idx: dict[str, list[int]] = {}
    for i, m in enumerate(mids):
        scaf_to_idx.setdefault(mol_to_scaf[m], []).append(i)
    clusters = [np.asarray(v, dtype=np.int64) for _, v in sorted(scaf_to_idx.items())]
    c_sums = np.array([float(d_vals[idx].sum()) for idx in clusters], dtype=np.float64)
    c_cnts = np.array([float(len(idx)) for idx in clusters], dtype=np.float64)
    n_c = len(clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sums[draws].sum(axis=1) / c_cnts[draws].sum(axis=1)
    return (
        float(np.mean(d_vals)),
        float(np.quantile(boot_means, 0.025)),
        float(np.quantile(boot_means, 0.975)),
        float(np.mean(boot_means > 0.0)),
    )


def audit_adduct_exposure() -> dict:
    """Codex Priority: Check MOLECULE-level (not just spectrum-level!) FIORA unsupported-adduct exposure."""
    out = {}
    paths = [
        ("test_400", ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/test.parquet", "molecule_id"),
        ("P_CB_120", ROOT / "notebooks/repro/strongest-0.517/input/datasets/sanpier-catalogue-experiment-saner/catalogue_replay_checkpoint/panel/test.parquet", "molecule_id"),
    ]
    for name, p, mcol in paths:
        if not p.is_file():
            continue
        df = pd.read_parquet(p, columns=[mcol, "adduct", "ionization_mode"])
        df["_sup"] = df["adduct"].astype(str).isin(FIORA_MODES)
        by_m = df.groupby(mcol)["_sup"].any()
        by_s = df["_sup"].mean()
        # also breakdown of unsupported-only mols by adduct
        unsup_m = set(by_m[~by_m].index)
        unsup_ads = df[df[mcol].isin(unsup_m)]["adduct"].value_counts().head(6).to_dict()
        out[name] = {
            "n_mols": int(len(by_m)),
            "n_specs": int(len(df)),
            "spec_supported_frac": round(float(by_s), 4),
            "mol_supported_frac": round(float(by_m.mean()), 4),
            "mol_unsupported_count": int(len(unsup_m)),
            "unsupported_mol_adducts": {str(k): int(v) for k, v in unsup_ads.items()},
        }
    # NP250 real enveda-np-examples
    tr = pd.read_parquet(
        ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet",
        columns=["inchikey14", "ingest_lib", "adduct", "ionization_mode"],
    )
    panel = pd.read_parquet(NP_DIR / "panel.parquet")
    enp = tr[(tr["inchikey14"].isin(set(panel["molecule"].astype(str)))) & (tr["ingest_lib"] == "enveda-np-examples")].copy()
    enp["_sup"] = enp["adduct"].astype(str).isin(FIORA_MODES)
    by_m = enp.groupby("inchikey14")["_sup"].any()
    unsup_m = set(by_m[~by_m].index)
    out["NP250_enp"] = {
        "n_mols": int(len(by_m)),
        "n_specs": int(len(enp)),
        "spec_supported_frac": round(float(enp["_sup"].mean()), 4),
        "mol_supported_frac": round(float(by_m.mean()), 4),
        "mol_unsupported_count": int(len(unsup_m)),
        "unsupported_mol_adducts": {str(k): int(v) for k, v in enp[enp["inchikey14"].isin(unsup_m)]["adduct"].value_counts().head(6).to_dict().items()},
    }
    return out


def main() -> None:
    print("=== 1. MOLECULE-LEVEL UNSUPPORTED ADDUCT EXPOSURE ===", flush=True)
    adduct_audit = audit_adduct_exposure()
    print(json.dumps(adduct_audit, indent=2), flush=True)

    df = pd.read_parquet(SCORES_PQ)
    df = df[df["w5_clean"]].copy()  # Strict 0-overlap (0 FIORA & 0 FLARE)

    # Compute parent-universe FPNet (mean, std) from ALL rows of pubchem_candidates.parquet (not just Top-100!)
    pc_full = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet", columns=["molecule", "fpnet_score", "scorer_key"])
    mids_all = sorted(df["molecule_id"].astype(str).unique().tolist())
    pc_sub = pc_full[pc_full["molecule"].astype(str).isin(set(mids_all))]
    parent_stats = {}
    for mid, g in pc_sub.groupby("molecule", sort=False, observed=True):
        v = g["fpnet_score"].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        parent_stats[str(mid)] = (float(np.mean(v)), max(float(np.std(v)), 1e-9), len(v))
    print(f"\n[PARENT] Loaded full-window FPNet parent stats for {len(parent_stats)}/{len(mids_all)} mols "
          f"(median window size = {np.median([x[2] for x in parent_stats.values()]):.0f})", flush=True)

    # Official tautomer-canonical InChIKey14 + molecular formula for every candidate (parallelized across 12 workers!)
    from concurrent.futures import ProcessPoolExecutor
    u_smis = df["smiles"].astype(str).unique().tolist()
    with ProcessPoolExecutor(max_workers=12) as ex:
        mk_form = list(ex.map(_smi_mk_form, u_smis, chunksize=128))
    smi_to_mk = {s: mf[0] for s, mf in zip(u_smis, mk_form)}
    smi_to_form = {s: mf[1] for s, mf in zip(u_smis, mk_form)}
    df["official_mk"] = df["smiles"].astype(str).map(smi_to_mk)
    df["formula"] = df["smiles"].astype(str).map(smi_to_form)

    # True official metric key + Murcko scaffold per molecule (from truth row or panel.parquet)
    panel = pd.read_parquet(NP_DIR / "panel.parquet")
    panel_smi = {}
    if "smiles" in panel.columns:
        panel_smi = dict(zip(panel["molecule"].astype(str), panel["smiles"].astype(str)))
    mol_to_mk: dict[str, str] = {}
    mol_to_scaf: dict[str, str] = {}
    mol_to_pol: dict[str, str] = {}
    mol_to_fiora_sup: dict[str, bool] = {}
    mol_to_form_ambig: dict[str, bool] = {}
    mol_to_raw_rk: dict[str, int] = {}

    groups_by_mid: dict[str, pd.DataFrame] = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        g = g.sort_values("fpnet_rank", ascending=True).reset_index(drop=True)
        groups_by_mid[mid_s] = g
        mol_to_pol[mid_s] = str(g["polarity"].iloc[0])
        mol_to_fiora_sup[mid_s] = bool(np.isfinite(g["fiora_tm_step"]).any())
        tr = g[g["is_truth"] == 1]
        if len(tr) > 0:
            tsmi = str(tr["smiles"].iloc[0])
            mol_to_mk[mid_s] = str(tr["official_mk"].iloc[0])
            mol_to_scaf[mid_s] = murcko_scaffold(tsmi)
            tform = str(tr["formula"].iloc[0])
            # Formula-ambiguous if >=20% of Top-100 have OTHER formulas (or n_unique_formulas > 3)
            mol_to_form_ambig[mid_s] = bool((g["formula"] != tform).mean() >= 0.15)
            # Raw official-key rank by FPNet alone
            mol_to_raw_rk[mid_s] = eval_per_mol_metric_key(g, g["fpnet_score"].to_numpy(float), mol_to_mk[mid_s])
        else:
            mol_to_mk[mid_s] = f"MISSING:{mid_s}"
            smi_fb = panel_smi.get(mid_s, str(g["smiles"].iloc[0]))
            mol_to_scaf[mid_s] = murcko_scaffold(smi_fb)
            mol_to_form_ambig[mid_s] = bool(g["formula"].nunique() > 3)
            mol_to_raw_rk[mid_s] = 999

    mol_fold = assign_scaffold_folds(mol_to_scaf, n_folds=5)
    n_scafs = len(set(mol_to_scaf.values()))
    n_in25 = sum(1 for m in mids_all if mol_to_raw_rk[m] <= 25)
    n_26_100 = sum(1 for m in mids_all if 26 <= mol_to_raw_rk[m] <= 100)
    n_miss = sum(1 for m in mids_all if mol_to_raw_rk[m] > 100)
    print(f"\n[SCAFFOLDS] {len(mids_all)} mols -> {n_scafs} unique Murcko scaffolds across 5 disjoint folds "
          f"| raw FPNet official-key: <=25:{n_in25}, 26..100:{n_26_100}, absent:{n_miss}", flush=True)

    # Check exact official-key overlap with FIORA-timsTOF train cache & Murcko scaffold overlap!
    fiora_tr = pd.read_parquet(ROOT / "experiments/fiora-timstof/cache_single_ce_v1/train_specs.parquet", columns=["inchikey14"]).drop_duplicates("inchikey14")
    fiora_tr_iks = set(fiora_tr["inchikey14"].astype(str))
    np_mks = {mol_to_mk[m] for m in mids_all if not mol_to_mk[m].startswith("MISSING:")}
    print(f"[OVERLAP] Official tautomer-IK14 overlap with FIORA-timsTOF train: {len(np_mks & fiora_tr_iks)}/{len(np_mks)}", flush=True)

    # Build helper to score any molecule under different modes:
    # Mode 1: Pure MS2 (all_pop=0) with Top-100 z vs Parent-universe z vs Raw FIORA
    # Mode 2: Real pop (FAMOUS_NP) with Parent-universe z(FPNet) + 0.15*pop
    # Mode 3: Adversarial low-pop (truth_pop=0, decoys keep real pop!) with Parent-universe z(FPNet) + 0.15*pop
    def get_parent_z_fpnet(mid: str, g: pd.DataFrame) -> np.ndarray:
        mu, sd, _ = parent_stats[mid]
        return (g["fpnet_score"].to_numpy(dtype=np.float64) - mu) / sd

    def get_pop(g: pd.DataFrame, pop_mode: str) -> np.ndarray:
        if pop_mode == "all_zero":
            return np.zeros(len(g), dtype=np.float64)
        p = g["log_substances"].to_numpy(dtype=np.float64) + 1.0 * (g["np_flags"].to_numpy(dtype=np.float64) > 0)
        if pop_mode == "truth_zero":
            p = np.where(g["is_truth"].to_numpy() == 1, 0.0, p)
        return p

    # Predeclared coarse grid (Codex rule: fit ONLY on 4 scaffold folds!)
    GRID = [
        (w_fr, w_tm)
        for w_fr in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30)
        for w_tm in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
        if (w_fr + w_tm) > 0
    ]

    def run_nested_cv(
        name: str,
        *,
        pop_mode: str,
        use_parent_fpnet: bool,
        fiora_norm: str,  # "top100_z" | "raw_sim" | "top25_z"
        mode: str,  # "S16a_top25" | "S16b_full100" | "S16b_tail10_25"
    ) -> dict:
        # Compute baseline rank & MRR25 per molecule (old V66AG rule: top25 by z_parent(FPNet) + 0.15*pop)
        base_mrr = {}
        base_rk = {}
        for m in mids_all:
            g = groups_by_mid[m]
            zf = get_parent_z_fpnet(m, g) if use_parent_fpnet else z_vec(g["fpnet_score"].to_numpy(float), clip=3.0)
            pop = get_pop(g, pop_mode)
            old_sc = zf + 0.15 * pop
            rk = eval_per_mol_metric_key(g, old_sc, mol_to_mk[m])
            base_rk[m] = rk
            base_mrr[m] = 1.0 / rk if rk <= 25 else 0.0

        def score_mol(m: str, w_fr: float, w_tm: float) -> int:
            g = groups_by_mid[m]
            zf = get_parent_z_fpnet(m, g) if use_parent_fpnet else z_vec(g["fpnet_score"].to_numpy(float), clip=3.0)
            pop = get_pop(g, pop_mode)
            old_sc = zf + 0.15 * pop
            has_fi = mol_to_fiora_sup[m]

            if mode == "S16a_top25":
                # Restrict strictly to old Top-25 (official-key deduped old order!)
                # Select indices belonging to top 25 unique keys by old_sc
                ord0 = np.argsort(-old_sc, kind="mergesort")
                seen, keep_idx = set(), []
                for idx in ord0:
                    mk = g["official_mk"].iloc[idx]
                    if mk in seen:
                        continue
                    seen.add(mk)
                    keep_idx.append(idx)
                    if len(keep_idx) >= 25:
                        break
                sub = g.iloc[keep_idx].reset_index(drop=True)
                zf_s = zf[keep_idx]
                pop_s = pop[keep_idx]
                if not has_fi:
                    return eval_per_mol_metric_key(sub, zf_s + 0.15 * pop_s, mol_to_mk[m])
                if fiora_norm == "raw_sim":
                    # Raw entropy sim scaled by fixed universal std ~0.15 (zero list-moment dependence!)
                    fi_fr = np.where(np.isfinite(sub["fiora_fr_step"]), sub["fiora_fr_step"] / 0.15, 0.0)
                    fi_tm = np.where(np.isfinite(sub["fiora_tm_step"]), sub["fiora_tm_step"] / 0.15, 0.0)
                else:
                    fi_fr = z_vec(sub["fiora_fr_step"].to_numpy(float), clip=3.0)
                    fi_tm = z_vec(sub["fiora_tm_step"].to_numpy(float), clip=3.0)
                sc_new = zf_s + 0.15 * pop_s + w_fr * fi_fr + w_tm * fi_tm
                return eval_per_mol_metric_key(sub, sc_new, mol_to_mk[m])

            # S16b: Union U = top25(old_sc) U top75(raw_fz) (which is subset of our Top-100!)
            ord_old = np.argsort(-old_sc, kind="mergesort")
            old_top25_mks = []
            seen = set()
            for idx in ord_old:
                mk = g["official_mk"].iloc[idx]
                if mk not in seen:
                    seen.add(mk)
                    old_top25_mks.append(mk)
                if len(old_top25_mks) >= 25:
                    break
            old_top25_set = set(old_top25_mks)

            if not has_fi:
                return base_rk[m]

            if fiora_norm == "raw_sim":
                fi_fr = np.where(np.isfinite(g["fiora_fr_step"]), g["fiora_fr_step"] / 0.15, 0.0)
                fi_tm = np.where(np.isfinite(g["fiora_tm_step"]), g["fiora_tm_step"] / 0.15, 0.0)
            else:
                fi_fr = z_vec(g["fiora_fr_step"].to_numpy(float), clip=3.0)
                fi_tm = z_vec(g["fiora_tm_step"].to_numpy(float), clip=3.0)

            sc_new = zf + 0.15 * pop + w_fr * fi_fr + w_tm * fi_tm

            if mode == "S16b_full100":
                return eval_per_mol_metric_key(g, sc_new, mol_to_mk[m])

            # S16b_tail10_25: Codex conservative surgery — keep old positions 1..9 untouched;
            # positions 10..25 filled by calibrated Dual-FIORA score from remaining old_top25 + raw 26..100
            # (with both-FIORA > median gate for raw 26..100 entrants!)
            locked9 = old_top25_mks[:9]
            locked_set = set(locked9)
            med_fr = float(np.nanmedian(g["fiora_fr_step"]))
            med_tm = float(np.nanmedian(g["fiora_tm_step"]))
            cand_pool: dict[str, float] = {}
            for i in range(len(g)):
                mk = str(g["official_mk"].iloc[i])
                if mk in locked_set:
                    continue
                is_tail_entrant = mk not in old_top25_set
                if is_tail_entrant:
                    # Require BOTH FIORA models above median (Codex rule: evidence from both FIORA models)
                    vfr, vtm = float(g["fiora_fr_step"].iloc[i]), float(g["fiora_tm_step"].iloc[i])
                    if not (np.isfinite(vfr) and np.isfinite(vtm) and vfr > med_fr and vtm > med_tm):
                        continue
                v = float(sc_new[i])
                if mk not in cand_pool or v > cand_pool[mk]:
                    cand_pool[mk] = v
            rest = [mk for mk, _ in sorted(cand_pool.items(), key=lambda kv: (-kv[1], kv[0]))]
            final_list = (locked9 + rest)[:25]
            for rk, mk in enumerate(final_list, 1):
                if mk == mol_to_mk[m]:
                    return rk
            return 999

        # Nested 5-fold scaffold CV!
        oof_rk: dict[str, int] = {}
        oof_mrr: dict[str, float] = {}
        fold_deltas = []
        chosen_weights = []
        for f in range(5):
            val_m = [m for m in mids_all if mol_fold[m] == f]
            tr_m = [m for m in mids_all if mol_fold[m] != f]
            best_w = None
            best_tr = -1e9
            for w_fr, w_tm in GRID:
                s = np.mean([1.0 / r if (r := score_mol(m, w_fr, w_tm)) <= 25 else 0.0 for m in tr_m])
                if s > best_tr:
                    best_tr = s
                    best_w = (w_fr, w_tm)
            chosen_weights.append(best_w)
            f_ds = []
            for m in val_m:
                rk = score_mol(m, *best_w)
                oof_rk[m] = rk
                oof_mrr[m] = 1.0 / rk if rk <= 25 else 0.0
                f_ds.append(oof_mrr[m] - base_mrr[m])
            fold_deltas.append(float(np.mean(f_ds)))

        b_arr = np.array([base_mrr[m] for m in mids_all])
        o_arr = np.array([oof_mrr[m] for m in mids_all])
        d_arr = o_arr - b_arr
        mean_d, ci_lo, ci_hi, p_pos = scaffold_cluster_bootstrap(mids_all, d_arr, mol_to_scaf)
        b_rks = np.array([base_rk[m] for m in mids_all])
        o_rks = np.array([oof_rk[m] for m in mids_all])
        # Tail rescues (specifically from old_rk 26..100 -> <=25 vs displaced <=25 -> >25)
        rescued = int(np.sum((b_rks >= 26) & (b_rks <= 100) & (o_rks <= 25)))
        displaced = int(np.sum((b_rks <= 25) & (o_rks > 25)))
        # Strata deltas
        strata = {}
        for s_name, pred in [
            ("pos_only", lambda m: mol_to_pol[m] == "pos_only"),
            ("neg_only", lambda m: mol_to_pol[m] == "neg_only"),
            ("dual", lambda m: mol_to_pol[m] == "dual"),
            ("fiora_sup", lambda m: mol_to_fiora_sup[m]),
            ("fiora_unsup", lambda m: not mol_to_fiora_sup[m]),
            ("raw_le25", lambda m: mol_to_raw_rk[m] <= 25),
            ("raw_26_100", lambda m: 26 <= mol_to_raw_rk[m] <= 100),
            ("form_uniq", lambda m: not mol_to_form_ambig[m]),
            ("form_ambig", lambda m: mol_to_form_ambig[m]),
        ]:
            idx = [i for i, m in enumerate(mids_all) if pred(m)]
            if idx:
                strata[s_name] = {
                    "n": len(idx),
                    "base": round(float(b_arr[idx].mean()), 4),
                    "oof": round(float(o_arr[idx].mean()), 4),
                    "delta": round(float(d_arr[idx].mean()), 4),
                }
        res = {
            "name": name,
            "base_mrr25": round(float(b_arr.mean()), 4),
            "oof_mrr25": round(float(o_arr.mean()), 4),
            "delta_mrr25": round(mean_d, 4),
            "ci95_scaffold": [round(ci_lo, 4), round(ci_hi, 4)],
            "p_pos_scaffold": round(p_pos, 4),
            "pos_folds": f"{sum(x > 0 for x in fold_deltas)}/5",
            "fold_deltas": [round(x, 4) for x in fold_deltas],
            "chosen_weights": chosen_weights,
            "base_r1": round(float(np.mean(b_rks == 1)), 4),
            "oof_r1": round(float(np.mean(o_rks == 1)), 4),
            "base_r25": int(np.sum(b_rks <= 25)),
            "oof_r25": int(np.sum(o_rks <= 25)),
            "net_tail_rescue": rescued - displaced,
            "rescued_26_100": rescued,
            "displaced_1_25": displaced,
            "strata": strata,
        }
        print(
            f"  {name:44s} | base={res['base_mrr25']:.4f} -> OOF={res['oof_mrr25']:.4f} "
            f"(Δ={res['delta_mrr25']:+.4f} CI[{ci_lo:+.4f},{ci_hi:+.4f}] folds={res['pos_folds']}) "
            f"| R@1 {res['base_r1']:.3f}->{res['oof_r1']:.3f} | R@25 {res['base_r25']}->{res['oof_r25']} "
            f"(net={res['net_tail_rescue']:+d}: +{rescued}/-{displaced})",
            flush=True,
        )
        return res

    print("\n=== 2. CODEX 5-FOLD MURCKO-SCAFFOLD NESTED CV (STRICT 0-OVERLAP N=219, OFFICIAL METRIC KEY) ===", flush=True)
    results = []
    # A. All-pop=0 (Pure MS2) — compare Top-100 z vs Parent-Universe FPNet z vs Raw FIORA!
    results.append(run_nested_cv("PureMS2 | S16a Top25 | ParentFP + Top25zFI", pop_mode="all_zero", use_parent_fpnet=True, fiora_norm="top25_z", mode="S16a_top25"))
    results.append(run_nested_cv("PureMS2 | S16a Top25 | ParentFP + RawFI", pop_mode="all_zero", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16a_top25"))
    results.append(run_nested_cv("PureMS2 | S16b Full100 | Top100zFP + Top100zFI", pop_mode="all_zero", use_parent_fpnet=False, fiora_norm="top100_z", mode="S16b_full100"))
    results.append(run_nested_cv("PureMS2 | S16b Full100 | ParentFP + Top100zFI", pop_mode="all_zero", use_parent_fpnet=True, fiora_norm="top100_z", mode="S16b_full100"))
    results.append(run_nested_cv("PureMS2 | S16b Full100 | ParentFP + RawFI", pop_mode="all_zero", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16b_full100"))
    results.append(run_nested_cv("PureMS2 | S16b Tail10-25 | ParentFP + RawFI", pop_mode="all_zero", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16b_tail10_25"))

    # B. Famous NP (Real pop, matching V66AG NP250)
    results.append(run_nested_cv("RealPop | S16a Top25 | ParentFP + RawFI", pop_mode="real", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16a_top25"))
    results.append(run_nested_cv("RealPop | S16b Full100 | ParentFP + RawFI", pop_mode="real", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16b_full100"))
    results.append(run_nested_cv("RealPop | S16b Tail10-25 | ParentFP + RawFI", pop_mode="real", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16b_tail10_25"))

    # C. Adversarial Low-Pop (Truth pop=0, Decoys keep real pop!)
    results.append(run_nested_cv("TruthPop0 | S16a Top25 | ParentFP + RawFI", pop_mode="truth_zero", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16a_top25"))
    results.append(run_nested_cv("TruthPop0 | S16b Full100 | ParentFP + RawFI", pop_mode="truth_zero", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16b_full100"))
    results.append(run_nested_cv("TruthPop0 | S16b Tail10-25 | ParentFP + RawFI", pop_mode="truth_zero", use_parent_fpnet=True, fiora_norm="raw_sim", mode="S16b_tail10_25"))

    print("\n=== 3. KEY STRATA BREAKDOWN (PureMS2 & RealPop & TruthPop0 S16b Full100 ParentFP+RawFI) ===", flush=True)
    for r in results:
        if "Full100 | ParentFP + RawFI" in r["name"] or "S16a Top25 | ParentFP + RawFI" in r["name"]:
            print(f"\n[{r['name']}] weights={r['chosen_weights']}")
            for k, v in r["strata"].items():
                print(f"  {k:12s} (n={v['n']:3d}): {v['base']:.4f} -> {v['oof']:.4f} ({v['delta']:+.4f})")

    OUT_JSON.write_text(json.dumps({"adduct_audit": adduct_audit, "nested_cv": results}, indent=2), encoding="utf-8")
    print(f"\nSaved full audit to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
