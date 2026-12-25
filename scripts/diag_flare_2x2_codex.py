#!/usr/bin/env python3
"""Codex Mandatory 2x2 FLARE-v2 Diagnostic on the 10 `w5_IN_TRAIN` molecules (runs on CPU)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID
from mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from wave5_runtime import _prepare_wave5_spec_tensors


def main() -> None:
    w5_dir = ROOT / "data/wave5_165m"
    print("wave5_165m files:", [p.name for p in sorted(w5_dir.iterdir())], flush=True)
    meta = pd.read_parquet(w5_dir / "meta.parquet")
    df = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    w5_mols = sorted(df.loc[(~df["w5_clean"]) & (df["is_truth"] == 1), "molecule_id"].unique().tolist())
    print(f"Testing {len(w5_mols)} w5_IN_TRAIN mols with truth in Top-100: {w5_mols}", flush=True)

    # Check exact tensor parity between wave5_165m stored peaks & _prepare_wave5_spec_tensors(enp)!
    p_mz = np.load(w5_dir / "peaks_mz.npy", mmap_mode="r")
    p_it = np.load(w5_dir / "peaks_int.npy", mmap_mode="r")
    p_hi = np.load(w5_dir / "high_mz.npy", mmap_mode="r") if (w5_dir / "high_mz.npy").is_file() else None

    tr = pd.read_parquet(ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet")
    enp = tr[(tr["inchikey14"].isin(w5_mols)) & (tr["ingest_lib"] == "enveda-np-examples")].copy().reset_index(drop=True)
    enp["molecule_id"] = enp["inchikey14"].astype(str)
    sp_rt = _prepare_wave5_spec_tensors(enp)

    sub_m = meta[(meta["inchikey14"].isin(w5_mols)) & (meta["ingest_lib"] == "enveda-np-examples")].copy()
    print(f"Matched wave5_165m enveda-np-examples rows: {len(sub_m)} vs enp rows: {len(enp)}", flush=True)

    # Compare 1st matched spectrum
    r0 = sub_m.iloc[0]
    si0 = int(r0["spec_idx"])
    ik0 = str(r0["inchikey14"])
    pmz0 = float(r0["precursor_mz"])
    enp_hits = enp[(enp["inchikey14"] == ik0) & (np.abs(enp["precursor_mz"] - pmz0) < 1e-3)]
    if len(enp_hits):
        ei = int(enp_hits.index[0])
        mz_diff = float(np.max(np.abs(p_mz[si0] - sp_rt["peaks_mz"][ei])))
        it_diff = float(np.max(np.abs(p_it[si0] - sp_rt["peaks_int"][ei])))
        print(f"[PARITY] {ik0} spec_idx={si0} vs enp[{ei}]: max|mz_diff|={mz_diff:.6f}, max|it_diff|={it_diff:.6f}, "
              f"ce_stored={r0['ce_mean']:.2f} vs ce_rt={sp_rt['ce_ev'][ei]:.2f}, "
              f"fold_scaffold={r0['fold_scaffold']}", flush=True)
        if p_hi is not None:
            print(f"  high_mz max diff: {float(np.max(np.abs(p_hi[si0] - sp_rt['high_mz'][ei]))):.6f}", flush=True)

    # Load ALL 5 folds of FLARE-v2 on CPU (fast for 10 mols x 100 cands = 1000 pairs!)
    ckpts = sorted((ROOT / "datasets/casmi26-wave6-models").glob("rawpeak_flare_v2_large_fold*.pt"))
    models = []
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        m = RawPeakFLAREV2Net(
            d_model=int(ck.get("d_model", 256)),
            n_heads=8, peak_layers=3, cross_layers=3, gine_layers=5,
            max_peaks_enc=int(ck.get("max_peaks_enc", 120)), dropout=0.12,
        ).eval()
        m.load_state_dict(ck["state_dict"])
        models.append((cp.name, m))

    # Build Panel A/B/C/D!
    # Panel A: wave5 stored training spectra (enveda-np-examples rows from meta!) + wave5 training truth SMILES (rest pubchem)
    # Panel B: wave5 stored training spectra + pubchem truth SMILES
    # Panel C: runtime _prepare_wave5_spec_tensors(enp) + wave5 training truth SMILES
    # Panel D: runtime _prepare_wave5_spec_tensors(enp) + pubchem truth SMILES (also test canonical RDKit SMILES!)
    # PLUS Panel E: OOF fold ONLY vs IN-TRAIN folds ONLY!
    w5_truth_smi = sub_m.groupby("inchikey14")["smiles"].first().to_dict()
    w5_fold = sub_m.groupby("inchikey14")["fold_scaffold"].first().to_dict()

    def score_mol_models(spec_dict: dict, smis: list[str], oof_fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gstore = build_packed_graph_store(smis, num_workers=1, chunk_size=256)
        gb = collate_packed_graphs(gstore, np.arange(len(smis), dtype=np.int64), torch.device("cpu"), include_substructs=True)
        n_sp = len(spec_dict["prec"])
        fold_scores = []
        with torch.inference_mode():
            for fi, (_, model) in enumerate(models):
                pt, pp, _ = model.encode_peaks(
                    torch.as_tensor(spec_dict["peaks_mz"], dtype=torch.float32),
                    torch.as_tensor(spec_dict["peaks_int"], dtype=torch.float32),
                    torch.as_tensor(spec_dict["prec"], dtype=torch.float32),
                    torch.as_tensor(spec_dict["ce_ev"], dtype=torch.float32),
                    torch.as_tensor(spec_dict["ce_valid"], dtype=torch.float32),
                    torch.as_tensor(spec_dict["pol"], dtype=torch.long),
                    torch.as_tensor(spec_dict["ad"], dtype=torch.long),
                    torch.as_tensor(spec_dict["inst"], dtype=torch.long),
                    source_id=torch.zeros(n_sp, dtype=torch.long),
                )
                ph = torch.as_tensor(spec_dict["high_mz"], dtype=torch.float32)
                ct, cpad, _ = model.encode_candidates(gb)
                # score all (n_sp, n_cand)
                s_acc = np.zeros(len(smis), dtype=np.float64)
                for si in range(n_sp):
                    sc = model.score_pairs(
                        pt[si : si + 1].expand(len(smis), -1, -1),
                        pp[si : si + 1].expand(len(smis), -1),
                        ph[si : si + 1].expand(len(smis), -1),
                        ct, cpad,
                    )
                    s_acc += sc.numpy().astype(np.float64)
                fold_scores.append(s_acc / max(n_sp, 1))
        arr = np.stack(fold_scores, axis=0)  # (5, n_cand)
        all5 = arr.mean(axis=0)
        in_tr = np.mean([arr[i] for i in range(5) if i != oof_fold], axis=0)
        oof = arr[oof_fold] if 0 <= oof_fold < 5 else all5
        return all5, in_tr, oof

    print("\n=== CODEX 2x2 DIAGNOSTIC ON 10 w5_IN_TRAIN MOLS ===", flush=True)
    for mid in w5_mols:
        g = df[df["molecule_id"] == mid].sort_values("fpnet_rank").reset_index(drop=True)
        t_idx = int(np.where(g["is_truth"].to_numpy() == 1)[0][0])
        smis_pc = g["smiles"].astype(str).tolist()
        smis_w5 = list(smis_pc)
        smis_w5[t_idx] = str(w5_truth_smi[mid])

        # Also check canonical RDKit SMILES for all 100!
        smis_canon = [Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False) if Chem.MolFromSmiles(s) else s for s in smis_pc]

        # Build stored wave5 spec_dict for this mol
        ms = sub_m[sub_m["inchikey14"] == mid]
        sidx = ms["spec_idx"].to_numpy(dtype=np.int64)[:8]
        stored_sd = {
            "peaks_mz": p_mz[sidx].astype(np.float32),
            "peaks_int": p_it[sidx].astype(np.float32),
            "high_mz": p_hi[sidx].astype(np.float32) if p_hi is not None else np.zeros((len(sidx), 16), np.float32),
            "prec": ms["precursor_mz"].to_numpy(np.float32)[:8],
            "ce_ev": ms["ce_mean"].to_numpy(np.float32)[:8],
            "ce_valid": (ms["ce_n"].to_numpy(np.float32)[:8] > 0).astype(np.float32),
            "pol": np.array([1 if "neg" in str(x).lower() else 0 for x in ms["ionization_mode"].iloc[:8]], np.int64),
            "ad": np.array([ADDUCT_TO_ID_V5.get(str(x), ADDUCT_TO_ID_V5["OTHER"]) for x in ms["adduct"].iloc[:8]], np.int64),
            "inst": np.array([INSTRUMENT_TO_ID.get(str(x), INSTRUMENT_TO_ID["Other"]) for x in ms["instrument_group"].iloc[:8]], np.int64),
        }
        # Runtime spec_dict
        rt_idx = sp_rt["mid_to_specs"][mid][:8]
        rt_sd = {k: sp_rt[k][rt_idx] for k in ["peaks_mz", "peaks_int", "high_mz", "prec", "ce_ev", "ce_valid", "pol", "ad", "inst"]}

        of = int(w5_fold[mid])
        a_all, a_tr, a_oof = score_mol_models(stored_sd, smis_w5, of)
        b_all, b_tr, _ = score_mol_models(stored_sd, smis_pc, of)
        c_all, c_tr, _ = score_mol_models(rt_sd, smis_w5, of)
        d_all, d_tr, _ = score_mol_models(rt_sd, smis_pc, of)
        e_all, _, _ = score_mol_models(rt_sd, smis_canon, of)

        def rk_margin(sc: np.ndarray) -> tuple[int, float, int]:
            o = np.argsort(-sc, kind="mergesort")
            rk = int(np.where(o == t_idx)[0][0] + 1)
            best_dec = int(o[0] if o[0] != t_idx else o[1])
            return rk, float(sc[t_idx] - sc[best_dec]), best_dec

        ra, ma, bda = rk_margin(a_all)
        rb, mb, _ = rk_margin(b_all)
        rc, mc, _ = rk_margin(c_all)
        rd, md, bdd = rk_margin(d_all)
        re, me, _ = rk_margin(e_all)
        ra_tr, ma_tr, _ = rk_margin(a_tr)
        # Tanimoto of winner in Panel D to truth
        tm = Chem.MolFromSmiles(smis_pc[t_idx])
        dm = Chem.MolFromSmiles(smis_pc[bdd])
        tan = DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(tm, 2, 2048), AllChem.GetMorganFingerprintAsBitVect(dm, 2, 2048)) if (tm and dm) else -1.0
        print(
            f"  {mid} (fold={of}, nsp={len(sidx)}): "
            f"A(st+w5)={ra:2d}({ma:+.2f}) [inTr={ra_tr:2d}({ma_tr:+.2f})] | "
            f"B(st+pc)={rb:2d}({mb:+.2f}) | C(rt+w5)={rc:2d}({mc:+.2f}) | "
            f"D(rt+pc)={rd:2d}({md:+.2f}) | E(canon)={re:2d}({me:+.2f}) | "
            f"winTan={tan:.3f} | tr_sc_D={d_all[t_idx]:+.2f} win_sc_D={d_all[bdd]:+.2f}",
            flush=True,
        )
        print(f"    w5_smi={smis_w5[t_idx][:65]} | pc_smi={smis_pc[t_idx][:65]}", flush=True)


if __name__ == "__main__":
    main()
