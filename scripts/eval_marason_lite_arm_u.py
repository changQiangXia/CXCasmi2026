#!/usr/bin/env python3
"""Day-6 Gate: `MARASON-lite` Phase-0 Strict `Arm U` (Unknown Molecule + Unknown Scaffold) Audit on `HardIso-timsTOF-500-v2`."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from scripts.build_hardiso_timstof500 import _prepare_spec_pack_from_store
from scripts.eval_wave7_hardiso120_v3_oof import _score_oof_hardiso
from src.mol_graph_cache import build_packed_graph_store
from src.wave5_debiased_fusion import compute_weighted_mrr, paired_bootstrap_delta, safe_group_z
from src.wave6_runtime import _choose_mol_specs

RDLogger.DisableLog("rdApp.*")

W5_DIR = ROOT / "data" / "wave5_165m"
HARDISO_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cand_df = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500.parquet")
    spec_df = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500_spec_idx.parquet")
    meta = pd.read_parquet(W5_DIR / "meta.parquet")
    mol_tbl = pd.read_parquet(W5_DIR / "mol_table.parquet")
    dreams_mm = np.load(W5_DIR / "dreams_embs_fp16.npy", mmap_mode="r")
    assert len(meta) == len(dreams_mm)

    msg_keys = set(pd.read_parquet(ROOT / "splits" / "massspecgym_metric_keys.parquet")["metric_key"].astype(str))
    cb_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet")["true_key"].astype(str))
    np_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500.parquet")["true_key"].astype(str))
    tof2k_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v3" / "cohort_timstof2000.parquet")["true_key"].astype(str))
    hard_keys = set(cand_df["true_key"].astype(str))
    blocked = msg_keys | cb_keys | np_keys | tof2k_keys | hard_keys

    key_to_smi = dict(zip(mol_tbl["scorer_key"].astype(str), mol_tbl["smiles"].astype(str)))
    meta_keys = meta["scorer_key"].astype(str).to_numpy()
    meta_folds = meta["fold_scaffold"].to_numpy(dtype=np.int64)
    allowed_base = (~meta["scorer_key"].astype(str).isin(blocked)).to_numpy()

    spec_pack, q_embs = _prepare_spec_pack_from_store(spec_df, meta)
    # Prepare Morgan2 FPs for candidate pool + reference molecules lazily
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _fp(smi: str):
        f = fp_cache.get(smi)
        if f is not None:
            return f
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        f = mgen.GetFingerprint(m)
        fp_cache[smi] = f
        return f

    m_soft = np.zeros(len(cand_df), dtype=np.float32)
    m_max = np.zeros(len(cand_df), dtype=np.float32)
    top1_sims: list[float] = []
    cov_ge055 = 0

    cand_mids = cand_df["molecule_id"].astype(str).to_numpy()
    cand_folds = cand_df["fold"].to_numpy(dtype=np.int64)
    cand_smis = cand_df["smiles"].astype(str).to_numpy()
    mol_meta_df = cand_df.drop_duplicates("molecule_id")[["molecule_id", "fold"]].reset_index(drop=True)

    for f in range(5):
        t_f = time.time()
        ref_idx = np.flatnonzero(allowed_base & (meta_folds != f))
        ref_keys = meta_keys[ref_idx]
        assert len(set(ref_keys) & hard_keys) == 0
        assert not np.any(meta_folds[ref_idx] == f)

        f_mids = mol_meta_df[mol_meta_df["fold"] == f]["molecule_id"].astype(str).tolist()
        q_vecs = []
        q_owner = []
        for qi, m in enumerate(f_mids):
            ch = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, 8)
            for sp_i in ch.tolist():
                v = q_embs[sp_i].astype(np.float32)
                v /= max(float(np.linalg.norm(v)), 1e-8)
                q_vecs.append(v)
                q_owner.append(qi)
        Q_t = torch.as_tensor(np.asarray(q_vecs, dtype=np.float16), device=device)  # [N_qspec, 1024]
        N_q = len(f_mids)
        q_owner_arr = np.asarray(q_owner, dtype=np.int64)

        # Streaming chunked GPU cosine search over ALL ~1.3M in-fold clean reference spectra!
        K_keep = 64
        best_sims = np.full((N_q, K_keep), -1.0, dtype=np.float32)
        best_ridx = np.full((N_q, K_keep), -1, dtype=np.int64)
        chunk = 180000
        for st in range(0, len(ref_idx), chunk):
            ed = min(st + chunk, len(ref_idx))
            r_sl = ref_idx[st:ed]
            R_raw = np.asarray(dreams_mm[r_sl], dtype=np.float32)
            R_raw /= np.maximum(np.linalg.norm(R_raw, axis=1, keepdims=True), 1e-6)
            R_t = torch.as_tensor(R_raw.astype(np.float16), device=device)
            S_mat = Q_t @ R_t.T  # [N_qspec, chunk]
            # Per query molecule: take max similarity across its spectra cleanly on GPU
            M_mat = torch.full((N_q, ed - st), -1.0, dtype=torch.float16, device=device)
            M_mat.index_reduce_(0, torch.as_tensor(q_owner_arr, device=device), S_mat, "amax")
            vals, inds = torch.topk(M_mat, k=min(K_keep, ed - st), dim=1)
            v_np = vals.float().cpu().numpy()
            i_np = r_sl[inds.cpu().numpy()]

            comb_v = np.concatenate([best_sims, v_np], axis=1)
            comb_i = np.concatenate([best_ridx, i_np], axis=1)
            ord_top = np.argsort(-comb_v, axis=1)[:, :K_keep]
            row_ar = np.arange(N_q)[:, None]
            best_sims = comb_v[row_ar, ord_top]
            best_ridx = comb_i[row_ar, ord_top]
            del R_t, S_mat, M_mat

        # Deduplicate top analogs by scorer_key per query molecule (keep top 32 >= 0.55)
        for qi, mid in enumerate(f_mids):
            seen_k: set[str] = set()
            analogs: list[tuple[float, Any]] = []
            for sim, rpos in zip(best_sims[qi].tolist(), best_ridx[qi].tolist()):
                if rpos < 0 or sim < 0.55:
                    continue
                rk = meta_keys[rpos]
                if rk in seen_k:
                    continue
                rsm = key_to_smi.get(rk)
                if not rsm:
                    continue
                rfp = _fp(rsm)
                if rfp is None:
                    continue
                seen_k.add(rk)
                analogs.append((float(sim), rfp))
                if len(analogs) >= 32:
                    break
            if analogs:
                cov_ge055 += 1
                top1_sims.append(analogs[0][0])
                sims_v = np.asarray([a[0] for a in analogs], dtype=np.float64)
                w_soft = np.exp((sims_v - sims_v.max()) / 0.05)
                w_soft /= w_soft.sum()
                a_fps = [a[1] for a in analogs]

                rows_m = np.flatnonzero(cand_mids == mid)
                for r_i in rows_m.tolist():
                    cfp = _fp(cand_smis[r_i])
                    if cfp is None:
                        continue
                    tans = np.asarray(DataStructs.BulkTanimotoSimilarity(cfp, a_fps), dtype=np.float64)
                    m_soft[r_i] = float(np.sum(w_soft * tans))
                    m_max[r_i] = float(np.max(sims_v * tans))
        print(f"  [MARASON-ArmU Fold {f}] done in {time.time()-t_f:.1f}s (cov={cov_ge055}/{(f+1)*100})", flush=True)

    # Compute FLARE-v2(120p) OOF scores to test incremental lift over exact 0.73647 3-family blend
    u_smis = cand_df["smiles"].astype(str).unique().tolist()
    smi2i = {s: i for i, s in enumerate(u_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi2i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
    mids_u = cand_df["molecule_id"].astype(str).unique().tolist()
    mid2qi = {m: i for i, m in enumerate(mids_u)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)
    sel_specs, mol_slices = [], []
    for m in mids_u:
        st = len(sel_specs)
        ch = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, 8)
        sel_specs.extend(ch.tolist())
        mol_slices.append((st, len(sel_specs)))
    v2_ckpts = [ROOT / "models" / "rawpeak_flare_v2_large" / f"rawpeak_flare_v2_large_fold{f}.pt" for f in range(5)]
    fl2_120 = _score_oof_hardiso(v2_ckpts, cand_df, spec_pack, gstore, row_si, np.asarray(sel_specs, dtype=np.int64), mol_slices, row_qi, 120, device)

    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    labels_arr = cand_df["label"].to_numpy(dtype=np.int64)
    hi_mask = (cand_df["max_peaks"] >= 150).to_numpy()
    neg_mask = (cand_df["polarity_stratum"] == "neg_only").to_numpy()

    def _ev(vals: np.ndarray):
        ma, rra = compute_weighted_mrr(mids_arr, labels_arr, vals.astype(np.float64))
        mh, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], vals[hi_mask].astype(np.float64))
        mn, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], vals[neg_mask].astype(np.float64))
        return {"mrr25": round(float(ma), 5), "top1": round(float((rra == 1.0).mean()), 4), "high_peak_mrr25": round(float(mh), 5), "neg_only_mrr25": round(float(mn), 5)}, rra

    rep_soft, rr_soft = _ev(m_soft)
    rep_max, rr_max = _ev(m_max)

    z1 = safe_group_z(cand_df["rawpeak_flare"].to_numpy(dtype=np.float64), mids_arr)
    z2 = safe_group_z(fl2_120.astype(np.float64), mids_arr)
    z4 = safe_group_z(cand_df["dreams_v4_cos"].to_numpy(dtype=np.float64), mids_arr)
    b3 = 0.35 * z1 + 0.35 * z2 + 0.30 * z4
    rep_b3, rr_b3 = _ev(b3)

    z_ms = safe_group_z(m_soft.astype(np.float64), mids_arr)
    z_mm = safe_group_z(m_max.astype(np.float64), mids_arr)
    blends = {}
    for nm, zm in [("marason_soft", z_ms), ("marason_max", z_mm)]:
        for w in (0.08, 0.12, 0.18):
            r_bl, rr_bl = _ev((1.0 - w) * b3 + w * zm)
            blends[f"{nm}_w{w:.2f}"] = {**r_bl, "boot_vs_3fam": paired_bootstrap_delta(rr_bl, rr_b3)}

    cand_df[["molecule_id", "smiles", "label"]].assign(marason_soft=m_soft, marason_max=m_max, fl2_120=fl2_120).to_parquet(
        HARDISO_DIR / "marason_arm_u_oof.parquet", index=False
    )
    res = {
        "coverage_ge055": f"{cov_ge055}/500",
        "mean_top1_analog_sim": round(float(np.mean(top1_sims)), 4) if top1_sims else 0.0,
        "standalone_marason_soft": rep_soft,
        "standalone_marason_max": rep_max,
        "baseline_3fam_blend": rep_b3,
        "blends_over_3fam": blends,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (HARDISO_DIR / "marason_lite_arm_u_gate.json").write_text(json.dumps(res, indent=2), encoding="utf8")
    print("[MARASON Arm U COMPLETE]\n" + json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
