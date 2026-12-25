"""S39 Dual-Retriever (S38-SpecBiEnc-NP4 + S39-DreaMS-NP4) + MetFrag-lite Whole-DB Postprocessor.

Locked configuration (cdx(max) + Fold-0 P0 + Fold-1 OOF verified):
  - Whole-DB Pool: BioNP (COCONUT 2.0 + ChEBI/LMSD) + PubChemLite CC0 (~911k keys, ZERO train-only, ZERO E180X Tier-A)
  - Window: ±15 ppm around query neutral mass with strictly unsupervised lib_max>=0.85 median ppm offset per polarity
  - Retrievers (Cross-Paradigm Dual):
      1. S38-SpecBiEnc-NP4 (2-seed full-train peak-transformer, Morgan-2048 slice [1024:3072])
      2. S39-DreaMS-NP4 (2-seed full-train Polarity-FiLM adapter over verified zero-NIST GeMS DreaMS SSL, MultiFP-3238)
  - G1 (KEEP1 R2..25): Hybrid Z-RRF, mg_g1=0.25, MFw=0.20 (MetFrag-lite frag_rescore), sym_bp=0.00, lib_max < 0.80
  - G6 (Conservative R1 Rescue, toggleable via enable_g6):
      d38_r1 > 1.2 AND d39_r1 > 1.2 AND d38_top5 > 0.2 AND d39_top5 > 0.2 AND MetFrag veto (mf_new >= mf_old - 0.05)
"""
from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

EXPECTED_DREAMS_SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
ADDUCT_DELTA = {
    "[M+H]+": 1.007276466812,
    "[M-H]-": -1.007276466812,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M+H-2H2O]+": -35.013853,
    "[M-2H2O+H]+": -35.013853,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O-H]-": -19.017841,
}


def compute_query_neutral_masses_and_spectra(test_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, str], dict[str, list[dict]]]:
    """Extract per-molecule median neutral mass, polarity bucket, and clean FP32 MS/MS spectra."""
    q_nms = defaultdict(list)
    q_ads = defaultdict(list)
    q_specs = defaultdict(list)

    for row in test_df.itertuples(index=False):
        mid = str(row.molecule_id)
        ad = str(getattr(row, "adduct", "") or "").strip()
        mode = str(getattr(row, "ionization_mode", "") or "").strip()
        ce = getattr(row, "collision_energy_ev", None)
        try:
            pmz = float(row.precursor_mz)
        except Exception:
            continue
        if not (math.isfinite(pmz) and pmz > 0.0):
            continue
        if ad in ADDUCT_DELTA:
            nm = pmz - ADDUCT_DELTA[ad]
            if nm > 10.0:
                q_nms[mid].append(nm)
        q_ads[mid].append(ad)
        try:
            mz = np.asarray(row.ms2_mzs, dtype=np.float32).reshape(-1)
            it = np.asarray(row.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
            keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
            mz, it = mz[keep], it[keep]
            if len(mz) >= 3:
                q_specs[mid].append(dict(mz=mz, it=it, prec=pmz, adduct=ad, mode=mode, ce=ce))
        except Exception:
            continue

    med_nm = {m: float(np.median(vs)) for m, vs in q_nms.items() if vs}
    pol_map = {}
    for m, ads in q_ads.items():
        hp = any(a.endswith("+") for a in ads)
        hn = any(a.endswith("-") for a in ads)
        pol_map[m] = "dual" if (hp and hn) else ("neg_only" if hn else "pos_only")
    return med_nm, pol_map, dict(q_specs)


class _RDKitFPHelper:
    def __init__(self):
        self.g1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
        self.g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.taut = rdMolStandardize.TautomerEnumerator()
        self.taut.SetMaxTautomers(64)
        self.taut.SetMaxTransforms(64)
        self.cache = {}

    def compute(self, smi: str) -> tuple[str, float, np.ndarray | None]:
        """Return (canon_ik14, exact_mass, packed_multifp3238_uint8[405])."""
        hit = self.cache.get(smi)
        if hit is not None:
            return hit
        try:
            m = Chem.MolFromSmiles(str(smi))
            if m is None:
                res = ("", -1.0, None)
            else:
                mass = float(Descriptors.ExactMolWt(m))
                Chem.RemoveStereochemistry(m)
                m = self.taut.Canonicalize(m)
                ik = Chem.MolToInchiKey(m)
                if not ik or len(ik) < 14:
                    res = ("", -1.0, None)
                else:
                    fp1 = self.g1.GetFingerprintAsNumPy(m).astype(np.uint8)
                    fp2 = self.g2.GetFingerprintAsNumPy(m).astype(np.uint8)
                    mc = np.zeros(167, dtype=np.uint8)
                    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), mc)
                    mfp = np.concatenate([fp1, fp2, mc[1:167]], axis=0).astype(np.uint8)
                    res = (ik[:14], mass, np.packbits(mfp))
        except Exception:
            res = ("", -1.0, None)
        self.cache[smi] = res
        return res


def _to_frag_specs(specs: list[dict]) -> list[dict]:
    out = []
    for sp in specs:
        ad = str(sp.get("adduct", ""))
        mode_s = str(sp.get("mode", "")).lower()
        mode = -1 if ("neg" in mode_s or ad.endswith("-")) else 1
        mz = np.asarray(sp["mz"], dtype=np.float64)
        it = np.asarray(sp["it"], dtype=np.float64)
        if len(mz) == 0 or float(it.max()) <= 0:
            continue
        out.append({"mz": mz, "it": it / float(it.max()), "adduct": ad, "prec": float(sp["prec"]), "mode": mode})
    return out


def run_s39_dual_whole_db_overlay(
    sub_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lib_max_map: dict[str, float],
    bundle_dir: Path,
    enable_g6: bool = True,
    ppm_window: float = 15.0,
    mg_g1: float = 0.25,
    mf_w: float = 0.20,
    g6_mg: float = 1.2,
    g6_top5_mg: float = 0.2,
    g6_mf_veto: float = -0.05,
    lib_lock_thr: float = 0.80,
    bit_verify_n: int = 1000,
    device: str | None = None,
    deadline: float = float("inf"),
) -> tuple[pd.DataFrame, dict]:
    """Apply locked S38+S39 Dual-Retriever + MetFrag-lite Whole-DB Overlay to base submission DataFrame."""
    import sys
    bundle_dir = Path(bundle_dir)
    src_dir = bundle_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    if str(bundle_dir) not in sys.path:
        sys.path.insert(0, str(bundle_dir))

    import frag_rescore
    from s38_specbienc_features import encode_metadata, encode_peaks
    from s38_specbienc_model import SpectrumCandidateModel
    from s39_dreams_backbone import (
        DreaMS,
        S39DreaMSAdapterModel,
        deserialize_ssl_args,
        encode_dreams_spectrum,
        extract_dreams_h_prec_h_frag,
    )

    t0 = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Load precomputed 911k BioNP+PCL pool + run mandatory bit-identity gate
    pool_dir = bundle_dir / "pool_911k"
    pool_meta = pd.read_parquet(pool_dir / "pool_meta.parquet")
    pool_fp_mm = np.load(pool_dir / "pool_multifp3238_packed.npy", mmap_mode="r")
    n_pool = len(pool_meta)
    assert pool_fp_mm.shape == (n_pool, 405), f"Unexpected pool FP shape: {pool_fp_mm.shape}"
    pool_masses = pool_meta["mass"].values.astype(np.float64)
    assert np.all(pool_masses[:-1] <= pool_masses[1:]), "Pool masses must be sorted ascending!"
    pool_ik14 = pool_meta["ik14"].astype(str).values
    pool_cik14 = pool_meta["canon_ik14"].astype(str).values
    pool_smis = pool_meta["smiles"].astype(str).values
    pool_src = pool_meta["src"].values.astype(np.int8)

    fp_helper = _RDKitFPHelper()
    t_ver = time.time()
    if bit_verify_n > 0:
        rng = np.random.default_rng(20261211)
        v_idx = rng.choice(n_pool, size=min(bit_verify_n, n_pool), replace=False)
        for vi in v_idx:
            _, _, pk_re = fp_helper.compute(pool_smis[vi])
            assert pk_re is not None and np.array_equal(pk_re, pool_fp_mm[vi]), f"Bit-identity mismatch at pool row {vi}!"
    bit_verify_s = round(time.time() - t_ver, 2)

    # 2. Extract query neutral masses, polarities, and raw FP32 spectra
    q_nm_map, q_pol_map, q_specs_map = compute_query_neutral_masses_and_spectra(test_df)
    ids = [str(m) for m in sub_df["molecule_id"].tolist()]
    base_smis = {m: [t for t in str(s).split(";") if t][:25] for m, s in zip(ids, sub_df["smiles"].tolist())}

    # Compute strictly unsupervised median ppm offset from lib_max >= 0.85 R1 hits
    ppm_res = {"pos_only": [], "neg_only": [], "dual": []}
    for m in ids:
        if float(lib_max_map.get(m, 0.0)) >= 0.85 and base_smis[m] and m in q_nm_map:
            _, r1_mass, _ = fp_helper.compute(base_smis[m][0])
            q_nm = q_nm_map[m]
            if r1_mass > 10.0 and q_nm > 10.0:
                ppm = (r1_mass - q_nm) / q_nm * 1e6
                if abs(ppm) <= 25.0:
                    ppm_res[q_pol_map.get(m, "pos_only")].append(ppm)
    med_off = {k: float(np.median(v)) if len(v) >= 5 else 0.0 for k, v in ppm_res.items()}

    # 3. Collect all unlocked molecules & their ±15 ppm pool windows + base-slate FPs
    unlocked = [m for m in ids if float(lib_max_map.get(m, 0.0)) < lib_lock_thr and len(base_smis[m]) >= 1 and m in q_nm_map and m in q_specs_map]

    # Map every unique canon_ik14 needed across all unlocked molecules to a packed FP row!
    # Pool candidates come directly from pool_fp_mm (ZERO RDKit computation!); base-slate SMILES use fp_helper.
    need_pool_rows = set()
    mol_win_rows = {}
    for m in unlocked:
        nm = q_nm_map[m]
        off = med_off.get(q_pol_map.get(m, "pos_only"), 0.0)
        lo = int(np.searchsorted(pool_masses, nm * (1.0 + (off - ppm_window) * 1e-6), "left"))
        hi = int(np.searchsorted(pool_masses, nm * (1.0 + (off + ppm_window) * 1e-6), "right"))
        rows = np.arange(lo, hi, dtype=np.int64)
        mol_win_rows[m] = rows
        need_pool_rows.update(rows.tolist())

    need_pool_rows_sorted = np.array(sorted(need_pool_rows), dtype=np.int64)
    pool_row_to_local = {int(r): i for i, r in enumerate(need_pool_rows_sorted)}

    # Also compute FPs for base-slate SMILES of unlocked molecules (at most ~25 * len(unlocked))
    extra_packed = []
    extra_smi_to_local = {}
    base_canon_keys = {}
    n_pool_used = len(need_pool_rows_sorted)
    for m in unlocked:
        ckeys = []
        for s in base_smis[m]:
            cik, _, pk = fp_helper.compute(s)
            ckeys.append(cik)
            if pk is not None and s not in extra_smi_to_local:
                extra_smi_to_local[s] = n_pool_used + len(extra_packed)
                extra_packed.append(pk)
        base_canon_keys[m] = ckeys

    # Build unified packed matrix -> unpack on CPU in chunks -> encode on GPU
    if n_pool_used > 0 and extra_packed:
        all_packed = np.concatenate([np.array(pool_fp_mm[need_pool_rows_sorted], copy=True), np.stack(extra_packed, axis=0)], axis=0)
    elif n_pool_used > 0:
        all_packed = np.array(pool_fp_mm[need_pool_rows_sorted], copy=True)
    elif extra_packed:
        all_packed = np.stack(extra_packed, axis=0)
    else:
        all_packed = np.zeros((0, 405), dtype=np.uint8)
    n_cands_tot = len(all_packed)

    # 4. Load verified Zero-NIST models & pre-encode candidate embeddings in chunks (low VRAM!)
    models_dir = bundle_dir / "models"
    dck = torch.load(models_dir / "dreams_backbone_fp16.pt", map_location="cpu", weights_only=True)
    assert dck.get("source_sha256") == EXPECTED_DREAMS_SSL_SHA256, f"Forbidden/unexpected DreaMS SSL SHA256: {dck.get('source_sha256')}"

    s38_paths = sorted(models_dir.glob("s38_*.pt"))
    s39_paths = sorted(models_dir.glob("s39_*.pt"))
    assert len(s38_paths) >= 1 and len(s39_paths) >= 1, f"Missing S38/S39 weights in {models_dir}"

    # Pre-encode all candidate molecule embeddings for S38 & S39, then free molecule-encoder inputs!
    # Also store unpacked Morgan-2048 packed bytes on CPU (only needed for S38 aux FP dot product)
    s38_embs_cpu = []
    s38_cfgs = []
    s38_models = []
    for p in s38_paths:
        ck = torch.load(p, map_location=dev, weights_only=True)
        m = SpectrumCandidateModel(ck["cfg"]).to(dev).eval()
        m.load_state_dict(ck["state_dict"])
        s38_models.append(m)
        s38_cfgs.append(ck["cfg"])
        embs = []
        with torch.inference_mode():
            for s in range(0, n_cands_tot, 4096):
                bits = np.unpackbits(all_packed[s : s + 4096], axis=1)[:, 1024:3072]
                ft = torch.from_numpy(bits).to(device=dev, dtype=torch.float32)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        embs.append(m.encode_molecules(ft).float().cpu())
                else:
                    embs.append(m.encode_molecules(ft).float().cpu())
        s38_embs_cpu.append(torch.cat(embs, dim=0) if embs else torch.zeros((0, ck["cfg"]["embedding"])))

    s39_embs_cpu = []
    s39_cfgs = []
    s39_models = []
    for p in s39_paths:
        ck = torch.load(p, map_location=dev, weights_only=True)
        m = S39DreaMSAdapterModel(ck["cfg"]).to(dev).eval()
        m.load_state_dict(ck["state_dict"])
        s39_models.append(m)
        s39_cfgs.append(ck["cfg"])
        embs = []
        with torch.inference_mode():
            for s in range(0, n_cands_tot, 4096):
                bits = np.unpackbits(all_packed[s : s + 4096], axis=1)[:, :3238]
                ft = torch.from_numpy(bits).to(device=dev, dtype=torch.float32)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        embs.append(m.encode_molecules(ft).float().cpu())
                else:
                    embs.append(m.encode_molecules(ft).float().cpu())
        s39_embs_cpu.append(torch.cat(embs, dim=0) if embs else torch.zeros((0, ck["cfg"]["embedding"])))

    # Load DreaMS SSL backbone
    dreams_bb = DreaMS(deserialize_ssl_args(dck["ssl_args"]), include_ssl_heads=False)
    dreams_bb.load_state_dict({k: v.float() for k, v in dck["state_dict"].items()}, strict=True)
    dreams_bb = dreams_bb.to(dev).eval()

    # 5. Score every unlocked molecule (exact multi-spectrum mean(z) parity!) and apply G1 + optional G6
    out_smis_map = {m: list(base_smis[m]) for m in ids}
    frag_cache = {}
    stats = dict(
        molecules=len(ids),
        unlocked=len(unlocked),
        pool_n=n_pool,
        cands_scored_unique=n_cands_tot,
        bit_verify_n=bit_verify_n,
        bit_verify_s=bit_verify_s,
        med_ppm_offset=med_off,
        g1_changed=0,
        g1_admitted_total=0,
        g6_enabled=bool(enable_g6),
        g6_fired=0,
        g6_vetoed_mf=0,
        timed_out=False,
    )
    g6_records = []

    t_inf = time.time()
    with torch.inference_mode():
        for mid in unlocked:
            if time.time() > deadline:
                stats["timed_out"] = True
                break
            specs = q_specs_map.get(mid) or []
            pks38, lens38, mts, aids, specs_dr = [], [], [], [], []
            for sp in specs:
                try:
                    pmz = float(sp["prec"])
                    pk, ln = encode_peaks(sp["mz"], sp["it"], pmz, 96)
                    if ln < 3:
                        continue
                    mt, ai = encode_metadata(pmz, sp["adduct"], sp["mode"], sp["ce"])
                    sdr = encode_dreams_spectrum(sp["mz"], sp["it"], pmz, max_peaks=128)
                    pks38.append(pk); lens38.append(ln); mts.append(mt); aids.append(ai); specs_dr.append(sdr)
                except Exception:
                    continue
            if not pks38:
                continue

            xt = torch.tensor(np.stack(pks38), device=dev)
            lt = torch.tensor(lens38, device=dev)
            mtt = torch.tensor(np.stack(mts), device=dev)
            ait = torch.tensor(aids, device=dev)
            xdr = torch.tensor(np.stack(specs_dr), device=dev)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    hp, hf = extract_dreams_h_prec_h_frag(dreams_bb, xdr)
            else:
                hp, hf = extract_dreams_h_prec_h_frag(dreams_bb, xdr)

            # Query spectrum embeddings (exact mean across spectra of this molecule!)
            q38_vecs = []
            for m_net, cfg in zip(s38_models, s38_cfgs):
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        z_v, p_v = m_net.encode_spectra(xt, lt, mtt, ait)
                else:
                    z_v, p_v = m_net.encode_spectra(xt, lt, mtt, ait)
                q38_vecs.append((z_v.float().mean(0).cpu(), p_v.float().mean(0).cpu(), float(cfg["temperature"]), float(cfg["fp_score_weight"]), float(cfg["fp_bits"])))

            q39_vecs = []
            for m_net, cfg in zip(s39_models, s39_cfgs):
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        z_v, _ = m_net.encode_spectra_from_dreams(hp, hf, mtt, ait)
                else:
                    z_v, _ = m_net.encode_spectra_from_dreams(hp, hf, mtt, ait)
                q39_vecs.append((z_v.float().mean(0).cpu(), float(cfg["temperature"])))

            # Build deduplicated candidate union (by canon_ik14!) for this molecule
            orig = base_smis[mid]
            orig_cks = base_canon_keys[mid]
            # Track canon_ik14 -> (local_fp_idx, smiles, is_orig, orig_rank_0based, src_tag)
            cand_order = []  # list of canon_ik14
            cand_info = {}
            orig_ck_set = set()
            for r0, (s, ck) in enumerate(zip(orig, orig_cks)):
                key = ck if ck else f"__ORIG_{r0}__"
                orig_ck_set.add(key)
                if key not in cand_info and s in extra_smi_to_local:
                    cand_info[key] = (extra_smi_to_local[s], s, True, r0, 0)
                    cand_order.append(key)

            for pr in mol_win_rows[mid]:
                pr_i = int(pr)
                ck = str(pool_cik14[pr_i])
                if not ck or ck in cand_info:
                    continue
                cand_info[ck] = (pool_row_to_local[pr_i], str(pool_smis[pr_i]), False, -1, int(pool_src[pr_i]))
                cand_order.append(ck)

            if len(cand_order) < 2:
                continue

            loc_idx = np.array([cand_info[k][0] for k in cand_order], dtype=np.int64)
            loc_t = torch.from_numpy(loc_idx)
            fpc2_np = np.unpackbits(all_packed[loc_idx], axis=1)[:, 1024:3072].astype(np.float32)
            fpc2_t = torch.from_numpy(fpc2_np)

            # S38 z-score over deduplicated candidate union
            a38 = np.zeros(len(cand_order), dtype=np.float64)
            for (zm, pm_v, temp, fsw, fbits), emb in zip(q38_vecs, s38_embs_cpu):
                sc = ((emb[loc_t] @ zm) / temp + fsw * (fpc2_t @ pm_v) / fbits).numpy()
                sd = float(np.std(sc))
                a38 += ((sc - float(np.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q38_vecs)

            # S39 z-score over deduplicated candidate union
            a39 = np.zeros(len(cand_order), dtype=np.float64)
            for (zm, temp), emb in zip(q39_vecs, s39_embs_cpu):
                sc = ((emb[loc_t] @ zm) / temp).numpy()
                sd = float(np.std(sc))
                a39 += ((sc - float(np.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q39_vecs)

            m38 = {k: float(v) for k, v in zip(cand_order, a38)}
            m39 = {k: float(v) for k, v in zip(cand_order, a39)}
            mdu = {k: 0.5 * m38[k] + 0.5 * m39[k] for k in cand_order}

            # Separate orig keys (preserving original order!) and novel pool keys
            orig_keys_ordered = [ck if ck else f"__ORIG_{r0}__" for r0, ck in enumerate(orig_cks)]
            nov = [(mdu[k], k) for k in cand_order if not cand_info[k][2]]
            nov.sort(key=lambda x: -x[0])

            # G1 (KEEP1 R2..25): Hybrid Z-RRF + MetFrag-lite (MFw = 0.20)
            cur_smis = list(orig)
            if len(orig) >= 2:
                top_ex = max([mdu.get(x, -9.0) for x in orig_keys_ordered[1:6]] or [-9.0])
                admitted = [k for sc, k in nov[:10] if sc > top_ex + mg_g1]
                stats["g1_admitted_total"] += len(admitted)

                # Build pool_r: deduped orig[1:] + admitted novel keys
                pool_r_keys = []
                pool_r_smis = []
                pool_r_orig_idx = []  # >=0 for orig[1:], -1 for novel
                seen_r = {orig_keys_ordered[0]}
                seen_smis = {orig[0]}
                for r0 in range(1, len(orig)):
                    k = orig_keys_ordered[r0]
                    s_r = orig[r0]
                    if k not in seen_r and s_r not in seen_smis:
                        seen_r.add(k)
                        seen_smis.add(s_r)
                        pool_r_keys.append(k)
                        pool_r_smis.append(s_r)
                        pool_r_orig_idx.append(r0)
                for k in admitted:
                    s_k = cand_info[k][1]
                    if k not in seen_r and s_k not in seen_smis:
                        seen_r.add(k)
                        seen_smis.add(s_k)
                        pool_r_keys.append(k)
                        pool_r_smis.append(s_k)
                        pool_r_orig_idx.append(-1)

                mf_z = {}
                if mf_w > 0.0 and pool_r_smis:
                    fsp = _to_frag_specs(specs)
                    raw_mf = frag_rescore.score_molecule(fsp, pool_r_smis, cache=frag_cache) if fsp else [None] * len(pool_r_smis)
                    vals = [float(v) for v in raw_mf if v is not None]
                    mu, sd = (float(np.mean(vals)), float(np.std(vals))) if len(vals) > 1 else (0.0, 1.0)
                    for k, v in zip(pool_r_keys, raw_mf):
                        mf_z[k] = ((float(v) - mu) / sd) if (v is not None and sd > 1e-6) else 0.0

                r38 = {k: i + 1 for i, k in enumerate(sorted(pool_r_keys, key=lambda x: -m38.get(x, -9.0)))}
                r39 = {k: i + 1 for i, k in enumerate(sorted(pool_r_keys, key=lambda x: -m39.get(x, -9.0)))}
                scored = []
                for k, smi_k, o_r0 in zip(pool_r_keys, pool_r_smis, pool_r_orig_idx):
                    prior = (0.35 / math.log2(o_r0 + 2)) if o_r0 >= 1 else (-mg_g1)
                    base_s = 0.75 * mdu.get(k, -9.0) + 8.0 * (1.0 / (10.0 + r38[k]) + 1.0 / (10.0 + r39[k]))
                    scored.append((base_s + mf_w * mf_z.get(k, 0.0) + prior, k, smi_k))
                scored.sort(key=lambda x: -x[0])
                cur_smis = ([orig[0]] + [s for _, _, s in scored])[:25]
                if cur_smis != orig[:25]:
                    stats["g1_changed"] += 1

            # G6 (Conservative Top-5 Guarded Cross-Paradigm Quorum R1 Rescue)
            if enable_g6 and nov:
                top_k = nov[0][1]
                r1_key = orig_keys_ordered[0]
                d38_r1 = m38[top_k] - m38.get(r1_key, -9.0)
                d39_r1 = m39[top_k] - m39.get(r1_key, -9.0)
                max38_5 = max(m38.get(x, -9.0) for x in orig_keys_ordered[:5])
                max39_5 = max(m39.get(x, -9.0) for x in orig_keys_ordered[:5])
                if (
                    d38_r1 > g6_mg
                    and d39_r1 > g6_mg
                    and (m38[top_k] - max38_5 > g6_top5_mg)
                    and (m39[top_k] - max39_5 > g6_top5_mg)
                ):
                    fsp = _to_frag_specs(specs)
                    top_smi = cand_info[top_k][1]
                    mf2 = frag_rescore.score_molecule(fsp, [orig[0], top_smi], cache=frag_cache) if fsp else [None, None]
                    if mf2[0] is not None and mf2[1] is not None and float(mf2[1]) < float(mf2[0]) + g6_mf_veto:
                        stats["g6_vetoed_mf"] += 1
                    else:
                        # Promote top_smi to Rank 1, keeping strictly deduped top-24
                        cur_smis = [top_smi] + [s for s in cur_smis if s != top_smi][:24]
                        stats["g6_fired"] += 1
                        g6_records.append(dict(
                            mid=mid, top_ck=top_k, src=int(cand_info[top_k][4]),
                            d38=round(d38_r1, 3), d39=round(d39_r1, 3),
                            mf_old=round(float(mf2[0]), 3) if mf2[0] is not None else None,
                            mf_new=round(float(mf2[1]), 3) if mf2[1] is not None else None,
                        ))

            out_smis_map[mid] = cur_smis[:25]

    # Cleanup GPU memory cleanly
    del dreams_bb, s38_models, s39_models
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    new_smiles_col = [";".join(out_smis_map[m]) for m in ids]
    out_df = sub_df.assign(smiles=new_smiles_col)
    # Hard submission invariants
    assert len(out_df) == len(sub_df) and list(out_df["molecule_id"]) == ids
    for s_old, s_new in zip(sub_df["smiles"], out_df["smiles"]):
        parts = s_new.split(";")
        assert 1 <= len(parts) <= 25 and all(len(t) > 0 for t in parts)
        if s_new != s_old:
            assert len(set(parts)) == len(parts), "Duplicate SMILES introduced in modified output row!"
    if not enable_g6:
        for a, b in zip(sub_df["smiles"], out_df["smiles"]):
            assert a.split(";")[0] == b.split(";")[0], "KEEP1 invariant violated when enable_g6=False!"

    stats["inference_s"] = round(time.time() - t_inf, 2)
    stats["total_s"] = round(time.time() - t0, 2)
    stats["g6_records"] = g6_records
    return out_df, stats
