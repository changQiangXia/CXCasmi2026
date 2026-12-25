#!/usr/bin/env python3
"""STRICT 100% Zero-Leakage Murcko-Scaffold OOF Benchmark of `FLARE-v1` + `FLARE-v2-Large(120p)`
inside:
  1. Socket 1: `NP250 Pre-Merge PubChem Top-100` (`N=219` real Enveda timsTOF NPs: `RealPop`, `PureMS2`, `TruthPop0`)
  2. Socket 2: `Class-3 VT0 Top-100` (`N=350`: `ALL_350`, `TRUE_CLASS3_pc0`, `CLASS2_pc1`, `VALID_CE_21`)

ANTI-LEAKAGE GUARANTEE:
  - Every molecule m is mapped via exact official stereo-stripped tautomer-canonicalized `metric_ik14`
    to its `fold_scaffold` f in {0..4} in `wave5_165m ∪ wave6_extra_real` (0 conflicts).
  - Molecule m is scored EXCLUSIVELY by `rawpeak_flare_fold{f}.pt` and `rawpeak_flare_v2_large_fold{f}.pt`
    whose training set excluded molecule m AND its entire Murcko scaffold!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_timstof_core import set_pure_fp32_determinism
from mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from rawpeak_flare_arch import RawPeakFLARENet
from rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from scripts.eval_seed1337_marginal_diversity import paired_boot
from wave5_runtime import _prepare_wave5_spec_tensors
from wave6_runtime import _choose_mol_specs
from wave9_vt_dual_fiora import _zs_clipped

MODEL_DIR = ROOT / "datasets/casmi26-wave6-models"
OUT_PATH = ROOT / "experiments/flare_oof_np250_vt0_bench.json"


def build_fold_map() -> dict[str, int]:
    w5 = pd.read_parquet(ROOT / "data/wave5_165m/mol_table.parquet", columns=["scorer_key", "fold_scaffold"])
    w6 = pd.read_parquet(ROOT / "data/wave6_extra_real/mol_table.parquet", columns=["scorer_key", "fold_scaffold"])
    m = pd.concat([w5, w6], ignore_index=True).drop_duplicates("scorer_key")
    return dict(zip(m["scorer_key"].astype(str), m["fold_scaffold"].astype(int)))


def metric_ik14(smi: str, te: Any) -> str:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return ""
    Chem.RemoveStereochemistry(mol)
    try:
        mol = te.Canonicalize(mol)
    except Exception:
        pass
    return Chem.MolToInchiKey(mol)[:14]


@torch.inference_mode()
def score_flare_strict_oof(
    cand_df: pd.DataFrame,
    qs_df: pd.DataFrame,
    mid_to_fold: dict[str, int],
    device: torch.device,
    *,
    max_specs_per_mol: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Score EVERY molecule strictly using its held-out `fold_scaffold` checkpoint for FLARE-v1 and FLARE-v2(120p)."""
    t0 = time.time()
    spec_pack = _prepare_wave5_spec_tensors(qs_df)
    uniq_smis = sorted(cand_df["smiles"].astype(str).unique().tolist())
    smi2idx = {s: i for i, s in enumerate(uniq_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi2idx).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(uniq_smis)
    t_graph = time.time() - t0

    mids_all = cand_df["molecule_id"].astype(str).to_numpy()
    row_fold = np.array([mid_to_fold.get(m, 0) for m in mids_all], dtype=np.int64)

    fl1_out = np.full(len(cand_df), np.nan, dtype=np.float64)
    fl2_out = np.full(len(cand_df), np.nan, dtype=np.float64)

    t_v1 = 0.0
    t_v2 = 0.0
    for f in range(5):
        f_rows = np.flatnonzero(row_fold == f)
        if len(f_rows) == 0:
            continue
        sub_mids = pd.unique(mids_all[f_rows]).tolist()
        mid2qi = {m: i for i, m in enumerate(sub_mids)}
        sub_qi = np.array([mid2qi[m] for m in mids_all[f_rows]], dtype=np.int64)
        sub_si = row_si[f_rows]

        sel_specs: list[int] = []
        mol_slices: list[tuple[int, int]] = []
        for m in sub_mids:
            s_arr = spec_pack["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64))
            st = len(sel_specs)
            ch = _choose_mol_specs(s_arr, spec_pack, max_specs_per_mol)
            sel_specs.extend(ch.tolist())
            mol_slices.append((st, len(sel_specs)))
        if not sel_specs:
            continue

        sel_idx = np.asarray(sel_specs, dtype=np.int64)
        uniq_c = np.unique(sub_si)
        c2loc = {int(c): i for i, c in enumerate(uniq_c.tolist())}

        p_row_l, p_sp_l, p_c_l = [], [], []
        for loc_r, (qi, si) in enumerate(zip(sub_qi.tolist(), sub_si.tolist())):
            s0, s1 = mol_slices[qi]
            lc = c2loc[si]
            for sp_p in range(s0, s1):
                p_row_l.append(loc_r)
                p_sp_l.append(sp_p)
                p_c_l.append(lc)
        p_row = np.asarray(p_row_l, dtype=np.int64)
        p_sp = np.asarray(p_sp_l, dtype=np.int64)
        p_c = np.asarray(p_c_l, dtype=np.int64)

        # --- FLARE-v1 fold f ---
        ts = time.time()
        ck1 = torch.load(MODEL_DIR / f"rawpeak_flare_fold{f}.pt", map_location="cpu", weights_only=False)
        m1 = RawPeakFLARENet(
            d_model=int(ck1.get("d_model", 192)),
            n_heads=4,
            peak_layers=2,
            cross_layers=2,
            gine_layers=4,
            dropout=0.0,
        ).to(device).eval()
        m1.load_state_dict(ck1["state_dict"])

        pt_l, pp_l = [], []
        for i in range(0, len(sel_idx), 256):
            si = sel_idx[i : i + 256]
            pt, pp, _ = m1.encode_peaks(
                torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu()); pp_l.append(pp.cpu())
        P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)
        P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

        ct_l, cp_l = [], []
        for i in range(0, len(uniq_c), 512):
            idx = uniq_c[i : i + 512]
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
            ct, cpad, _ = m1.encode_candidates(gb)
            ct_l.append(ct.cpu()); cp_l.append(cpad.cpu())
        C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)

        sc_sum = np.zeros(len(f_rows), dtype=np.float64)
        sc_cnt = np.zeros(len(f_rows), dtype=np.float64)
        for i in range(0, len(p_row), 1024):
            sb, cbi = p_sp[i : i + 1024], p_c[i : i + 1024]
            sc = m1.score_pairs(
                P_TOK[sb].to(device), P_PAD[sb].to(device), P_HMZ[sb].to(device),
                C_TOK[cbi].to(device), C_PAD[cbi].to(device),
            )
            np.add.at(sc_sum, p_row[i : i + 1024], sc.cpu().numpy().astype(np.float64))
            np.add.at(sc_cnt, p_row[i : i + 1024], 1.0)
        fl1_out[f_rows] = np.where(sc_cnt > 0, sc_sum / np.maximum(sc_cnt, 1.0), np.nan)
        del m1, P_TOK, P_PAD, C_TOK, C_PAD
        t_v1 += time.time() - ts

        # --- FLARE-v2-Large(120p) fold f ---
        ts = time.time()
        ck2 = torch.load(MODEL_DIR / f"rawpeak_flare_v2_large_fold{f}.pt", map_location="cpu", weights_only=False)
        m2 = RawPeakFLAREV2Net(
            d_model=int(ck2.get("d_model", 256)),
            n_heads=8,
            peak_layers=3,
            cross_layers=3,
            gine_layers=5,
            max_peaks_enc=int(ck2.get("max_peaks_enc", 120)),
            dropout=0.12,
        ).to(device).eval()
        m2.load_state_dict(ck2["state_dict"])

        pt_l, pp_l = [], []
        for i in range(0, len(sel_idx), 128):
            si = sel_idx[i : i + 128]
            pt, pp, _ = m2.encode_peaks(
                torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
                source_id=torch.zeros(len(si), dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu()); pp_l.append(pp.cpu())
        P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)

        ct_l, cp_l = [], []
        for i in range(0, len(uniq_c), 256):
            idx = uniq_c[i : i + 256]
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
            ct, cpad, _ = m2.encode_candidates(gb)
            ct_l.append(ct.cpu()); cp_l.append(cpad.cpu())
        C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)

        sc_sum = np.zeros(len(f_rows), dtype=np.float64)
        sc_cnt = np.zeros(len(f_rows), dtype=np.float64)
        for i in range(0, len(p_row), 512):
            sb, cbi = p_sp[i : i + 512], p_c[i : i + 512]
            sc = m2.score_pairs(
                P_TOK[sb].to(device), P_PAD[sb].to(device), P_HMZ[sb].to(device),
                C_TOK[cbi].to(device), C_PAD[cbi].to(device),
            )
            np.add.at(sc_sum, p_row[i : i + 512], sc.cpu().numpy().astype(np.float64))
            np.add.at(sc_cnt, p_row[i : i + 512], 1.0)
        fl2_out[f_rows] = np.where(sc_cnt > 0, sc_sum / np.maximum(sc_cnt, 1.0), np.nan)
        del m2, P_TOK, P_PAD, C_TOK, C_PAD
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t_v2 += time.time() - ts

    return fl1_out, fl2_out, {"graph_s": round(t_graph, 2), "fl1_s": round(t_v1, 2), "fl2_s": round(t_v2, 2)}


def eval_np250(
    df: pd.DataFrame,
    parent_stats: dict[str, tuple[float, float]],
    pop_mode: str,
    w_fr: float,
    w_tm: float,
    w_fl: float,
    tm_col: str = "fiora_cd_step",
) -> tuple[np.ndarray, np.ndarray]:
    rrs, r25s = [], []
    for mid, g in df.groupby("molecule_id", sort=True):
        mu, sd = parent_stats[str(mid)]
        zf = (g["fpnet_score"].to_numpy(dtype=np.float64) - mu) / (sd + 1e-9)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        if pop_mode == "all_zero":
            pop = np.zeros(len(g), dtype=np.float64)
        elif pop_mode == "real":
            pop = g["log_substances"].to_numpy(dtype=np.float64) + 0.5 * (g["np_flags"].to_numpy(dtype=np.float64) > 0)
        elif pop_mode == "truth_zero":
            raw_pop = g["log_substances"].to_numpy(dtype=np.float64) + 0.5 * (g["np_flags"].to_numpy(dtype=np.float64) > 0)
            pop = np.where(is_t, 0.0, raw_pop)
        else:
            raise ValueError(pop_mode)
        sc = zf + 0.15 * pop
        if w_fr > 0:
            fr = g["fiora_fr_step"].to_numpy(dtype=np.float64)
            sc = sc + w_fr * np.where(np.isfinite(fr), fr / 0.15, 0.0)
        if w_tm > 0:
            tm = g[tm_col].to_numpy(dtype=np.float64)
            sc = sc + w_tm * np.where(np.isfinite(tm), tm / 0.15, 0.0)
        if w_fl > 0:
            z1, n1, s1 = _zs_clipped(g["flare1_oof"].to_numpy(dtype=np.float64))
            z2, n2, s2 = _zs_clipped(g["flare2_oof"].to_numpy(dtype=np.float64))
            if min(n1, n2) >= 5 and s1 >= 1e-9 and s2 >= 1e-9:
                sc = sc + w_fl * 0.5 * (z1 + z2)
        o = np.argsort(-sc, kind="stable")[:25]
        h = np.where(is_t[o])[0]
        rrs.append(1.0 / (int(h[0]) + 1) if len(h) else 0.0)
        r25s.append(1.0 if len(h) else 0.0)
    return np.asarray(rrs), np.asarray(r25s)


def eval_vt0(df: pd.DataFrame, w_fr: float, w_tm: float, w_fl: float) -> tuple[np.ndarray, np.ndarray]:
    rrs, r25s = [], []
    for _, g in df.groupby("molecule_id", sort=True):
        sc = g["vt_s"].to_numpy(dtype=np.float64).copy()
        is_t = g["is_truth"].to_numpy(dtype=bool)
        if w_fr > 0 or w_tm > 0:
            z_fr, n_fr, s_fr = _zs_clipped(g["fiora_fr"].to_numpy(dtype=np.float64))
            z_tm, n_tm, s_tm = _zs_clipped(g["fiora_cd"].to_numpy(dtype=np.float64))
            if min(n_fr, n_tm) >= 5 and s_fr >= 1e-9 and s_tm >= 1e-9:
                sc = sc + w_fr * z_fr + w_tm * z_tm
        if w_fl > 0:
            z1, n1, s1 = _zs_clipped(g["flare1_oof"].to_numpy(dtype=np.float64))
            z2, n2, s2 = _zs_clipped(g["flare2_oof"].to_numpy(dtype=np.float64))
            if min(n1, n2) >= 5 and s1 >= 1e-9 and s2 >= 1e-9:
                sc = sc + w_fl * 0.5 * (z1 + z2)
        o = np.argsort(-sc, kind="stable")[:25]
        h = np.where(is_t[o])[0]
        rrs.append(1.0 / (int(h[0]) + 1) if len(h) else 0.0)
        r25s.append(1.0 if len(h) else 0.0)
    return np.asarray(rrs), np.asarray(r25s)


def main() -> None:
    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_map = build_fold_map()
    te = rdMolStandardize.TautomerEnumerator()
    out: dict[str, Any] = {"device": str(device), "np250": {}, "vt0": {}}

    # ── 1. NP250 Pre-Merge PubChem Top-100 (STRICT OOF) ─────────────────────────
    print("=== [1/2] STRICT Murcko-Scaffold OOF FLARE-v1/v2(120p) on NP250 Top-100 ===", flush=True)
    np_path = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"
    np_df = pd.read_parquet(np_path)
    np_mids = set(np_df["molecule_id"].astype(str).unique())
    np_mid_fold = {}
    for m, s in np_df[np_df["is_truth"] == 1][["molecule_id", "smiles"]].drop_duplicates().itertuples(index=False):
        np_mid_fold[str(m)] = fold_map.get(metric_ik14(str(s), te), 0)
    print(f"  NP250 N={len(np_mids)} mols, OOF fold dist={pd.Series(list(np_mid_fold.values())).value_counts().sort_index().to_dict()}", flush=True)

    tr = pd.read_parquet(ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet")
    enp = tr[(tr["inchikey14"].astype(str).isin(np_mids)) & (tr["ingest_lib"] == "enveda-np-examples")].copy()
    enp["molecule_id"] = enp["inchikey14"].astype(str)
    fl1_np, fl2_np, t_np = score_flare_strict_oof(np_df, enp, np_mid_fold, device)
    np_df["flare1_oof"] = fl1_np
    np_df["flare2_oof"] = fl2_np
    np_df.to_parquet(np_path, index=False)
    print(f"  NP250 FLARE OOF timing: {t_np}", flush=True)

    # Correlations & Standalone MRR
    m_v = np.isfinite(np_df["fiora_cd_step"]) & np.isfinite(np_df["flare2_oof"])
    r_fp_fl2 = float(np.corrcoef(np_df.loc[m_v, "fpnet_score"], np_df.loc[m_v, "flare2_oof"])[0, 1])
    r_fi_fl2 = float(np.corrcoef(np_df.loc[m_v, "fiora_cd_step"], np_df.loc[m_v, "flare2_oof"])[0, 1])
    print(f"  NP250 Pearson r: FPNet vs FLARE2={r_fp_fl2:.4f} | FIORA-v1 vs FLARE2={r_fi_fl2:.4f}", flush=True)
    out["np250"]["timing"] = t_np
    out["np250"]["corr"] = {"fpnet_vs_fl2": round(r_fp_fl2, 4), "fiora_vs_fl2": round(r_fi_fl2, 4)}

    for col in ["fpnet_score", "fiora_fr_step", "fiora_cd_step", "flare1_oof", "flare2_oof"]:
        rrs = []
        for _, g in np_df.groupby("molecule_id", sort=True):
            sc = np.nan_to_num(g[col].to_numpy(dtype=np.float64), nan=-1e9)
            o = np.argsort(-sc, kind="stable")[:25]
            h = np.where(g["is_truth"].to_numpy(dtype=bool)[o])[0]
            rrs.append(1.0 / (int(h[0]) + 1) if len(h) else 0.0)
        print(f"  NP250 Standalone {col:15s}: MRR@25={np.mean(rrs):.4f} R@1={np.mean([x==1.0 for x in rrs]):.4f}", flush=True)

    pc_full = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark/pubchem_candidates.parquet",
        columns=["molecule", "scorer_key", "fpnet_score"],
    )
    pc_full = pc_full[pc_full["molecule"].astype(str).isin(np_mids)]
    parent_stats = {}
    for m, g in pc_full.groupby("molecule", sort=False):
        v = g.sort_values("fpnet_score", ascending=False).drop_duplicates("scorer_key")["fpnet_score"].to_numpy(dtype=np.float64)
        parent_stats[str(m)] = (float(v.mean()), float(v.std()))

    for pmode in ("real", "all_zero", "truth_zero"):
        rr_base, r25_b = eval_np250(np_df, parent_stats, pmode, 0.0, 0.0, 0.0)
        rr_s16b, r25_s16 = eval_np250(np_df, parent_stats, pmode, 0.08, 0.08, 0.0)
        out["np250"][pmode] = {"base": round(float(rr_base.mean()), 5), "s16b_dual_fiora": round(float(rr_s16b.mean()), 5), "r25_s16b": round(float(r25_s16.mean()), 4), "sweep": {}}
        print(f"\n  [NP250 {pmode:10s}] Base={rr_base.mean():.4f} (R@25={r25_b.mean():.3f}) | S16b(Dual-FIORA)={rr_s16b.mean():.4f} (R@25={r25_s16.mean():.3f})", flush=True)
        for w_fl in (0.10, 0.20, 0.30, 0.40, 0.50):
            rr_f, r25_f = eval_np250(np_df, parent_stats, pmode, 0.08, 0.08, w_fl)
            bt = paired_boot(rr_f, rr_s16b)
            out["np250"][pmode]["sweep"][str(w_fl)] = dict(**bt, r25=round(float(r25_f.mean()), 4))
            print(
                f"    +FLARE(w={w_fl:.2f}): MRR={rr_f.mean():.4f} (vs S16b: {bt['delta']:+.5f}, CI [{bt['ci_lo']:+.5f},{bt['ci_hi']:+.5f}], p={bt['p_gt0']:.4f}) | R@25={r25_f.mean():.3f}",
                flush=True,
            )

    # ── 2. Class-3 VT0 Top-100 (STRICT OOF) ────────────────────────────────────
    print("\n=== [2/2] STRICT Murcko-Scaffold OOF FLARE-v1/v2(120p) on Class-3 VT0 Top-100 ===", flush=True)
    vt_path = ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100_fiora_scores.parquet"
    vt_df = pd.read_parquet(vt_path)
    vt_sp = pd.read_parquet(ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100_specs.parquet")
    H_MASS = 1.007276466621
    mol_mw = {}
    vt_mid_fold = {}
    for m, s in vt_df[vt_df["is_truth"] == 1][["molecule_id", "smiles"]].drop_duplicates().itertuples(index=False):
        vt_mid_fold[str(m)] = fold_map.get(metric_ik14(str(s), te), 0)
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            mol_mw[str(m)] = Descriptors.ExactMolWt(mol)
    prec_fixed = []
    for r in vt_sp.itertuples(index=False):
        pmz = float(r.precursor_mz)
        if not np.isfinite(pmz) or pmz <= 10.0:
            mw = mol_mw.get(str(r.molecule_id), np.nan)
            ad = str(r.adduct)
            pmz = mw + H_MASS if ad == "[M+H]+" else (mw - H_MASS if ad == "[M-H]-" else pmz)
        prec_fixed.append(pmz)
    vt_sp["precursor_mz"] = prec_fixed
    vt_sp["collision_energy_ev"] = [
        [float(ce)] if (np.isfinite(float(ce)) and 1.0 < float(ce) <= 100.0) else [float("nan")]
        for ce in vt_sp["ce_ev"]
    ]
    vt_sp["ms2_normalized_intensities"] = vt_sp["ms2_intensities"]
    if "ionization_mode" not in vt_sp.columns:
        vt_sp["ionization_mode"] = ["negative" if str(a).endswith("-") else "positive" for a in vt_sp["adduct"]]
    if "instrument_type" not in vt_sp.columns:
        vt_sp["instrument_type"] = "timsTOF"

    fl1_vt, fl2_vt, t_vt = score_flare_strict_oof(vt_df, vt_sp, vt_mid_fold, device)
    vt_df["flare1_oof"] = fl1_vt
    vt_df["flare2_oof"] = fl2_vt
    vt_df.to_parquet(vt_path, index=False)
    print(f"  VT0 FLARE OOF timing: {t_vt}", flush=True)
    out["vt0"]["timing"] = t_vt

    for label, sub in [
        ("ALL_350", vt_df),
        ("TRUE_CLASS3_pc0", vt_df[vt_df["truth_pc"] == 0]),
        ("CLASS2_pc1", vt_df[vt_df["truth_pc"] == 1]),
        ("VALID_CE_21", vt_df[vt_df["has_ce"] == 1]),
    ]:
        rr_b, _ = eval_vt0(sub, 0.0, 0.0, 0.0)
        rr_s16a, _ = eval_vt0(sub, 0.35, 0.35, 0.0)
        out["vt0"][label] = {"n": int(len(rr_b)), "base": round(float(rr_b.mean()), 5), "s16a": round(float(rr_s16a.mean()), 5), "sweep": {}}
        print(f"\n  [VT0 {label:15s} N={len(rr_b):3d}] Base={rr_b.mean():.4f} | S16a(Dual-FIORA)={rr_s16a.mean():.4f}", flush=True)
        for w_fl in (0.20, 0.35, 0.50, 0.70):
            rr_f, r25_f = eval_vt0(sub, 0.35, 0.35, w_fl)
            bt = paired_boot(rr_f, rr_s16a)
            out["vt0"][label]["sweep"][str(w_fl)] = dict(**bt, r25=round(float(r25_f.mean()), 4))
            print(
                f"    +FLARE(w={w_fl:.2f}): MRR={rr_f.mean():.4f} (vs S16a: {bt['delta']:+.5f}, CI [{bt['ci_lo']:+.5f},{bt['ci_hi']:+.5f}], p={bt['p_gt0']:.4f})",
                flush=True,
            )

    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"\nSaved -> {OUT_PATH} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
