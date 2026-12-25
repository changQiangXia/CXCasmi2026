"""S32 Black-Tech #4: Hardened Zero-Leakage Biosynthetic Spectral Molecular Networking (Codex Binding Spec v2).

100% [CLEAN-INTERNAL]: consumes ONLY `/kaggle/working/work/spec_{meta.parquet,off.npy,mz.npy,it.npy}`
and `train_structs.parquet` (SHA-verified: `f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656`).

Hardened Spec Guarantees (Section F & H):
  1. Validates `spec_meta.parquet` row count (2,539,608), finite `sid`, `mode in {-1, 1}`, finite
     positive `precursor_mz` and `nm`, and `n_clean >= 4` — strictly rejects the 36 NaN-`nm` rows so
     ZERO NaNs ever enter the reference index.
  2. Strict dual mass-shift analog window:
       `0.05 <= |precursor_mz_q - precursor_mz_ref| <= 250.0`
       AND `0.05 <= |nm_q - nm_ref| <= 250.0`
     Strictly excludes exact-mass library hits and cross-adduct same-neutral-mass collisions!
  3. Exact adduct neutral-mass table — unsupported/unknown query adducts are cleanly rejected for
     that spectrum (NEVER silently defaulted to `[M+H]+` / `[M-H]-`).
  4. Biosynthetic mass-shift flag `is_bio` computed strictly from finite **neutral-mass** difference
     `|nm_q - nm_ref|`, NEVER precursor m/z difference.
  5. Sparse matmul chunk size `BT4_SPARSE_CHUNK = 128` to cap peak RSS well below 8 GB.
  6. Fresh in-memory build on Kaggle (`cache_path=None`); local cache requires exact provenance
     header match (`builder_version`, `train_structs_sha`, `prefer_timstof`, `top_k_peaks`).
"""
from __future__ import annotations

import gc
import hashlib
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

BUILDER_VERSION = "bt4_molnet_v2_cdx_spec"
EXPECTED_TRAIN_STRUCTS_SHA = "f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656"
EXPECTED_SPEC_META_ROWS = 2_539_608
BT4_SPARSE_CHUNK = 128

MN_FEAT_NAMES: tuple[str, ...] = (
    "mn_mod_w_tan",
    "mn_mod_top3_tan",
    "mn_mod_max_tan",
    "mn_nl_w_tan",
    "mn_dir_w_tan",
    "mn_bio_w_tan",
    "mn_bio_max_tan",
    "mn_scaf_hit",
    "mn_best_nbr_sim",
    "mn_log_n_good",
)

# Exact monoisotopic adduct mass offsets (prec_mz = neutral_mass + offset) for singly charged ESI adducts
# Covers 100% of competition test adducts + standard metabolomics ESI adducts; unknown adducts are REJECTED!
ADDUCT_NM_OFFSET: dict[str, float] = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O-H]-": -19.017841,
    "[M-H-H2O]-": -19.017841,
    "[M+CH3OH+H]+": 33.033491,
    "[M+ACN+H]+": 42.033825,
    "[M+C2H3N+H]+": 42.033825,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+Hac-H]-": 59.013851,
    "[M+CH3COO]-": 59.013851,
    "[M+Li]+": 7.015455,
    "[M+Br]-": 78.918885,
    "[M]+": -0.000549,
    "[M]-": 0.000549,
}

# Curated biosynthetic / metabolic neutral-mass shifts (Da) in Natural Products & metabolomics
BIO_DELTA_MASSES: np.ndarray = np.array(
    [
        2.01565,    # H2 (desaturation / hydrogenation)
        14.01565,   # CH2 (methylation)
        15.01090,   # NH (amination)
        15.99491,   # O (hydroxylation / epoxidation)
        18.01056,   # H2O (hydration / dehydration)
        26.01565,   # C2H2
        27.99491,   # CO (formylation)
        28.03130,   # C2H4 (ethylation / dimethylation)
        30.01056,   # CH2O (methoxylation - H2 / hydroxymethyl)
        31.97207,   # S
        31.98983,   # O2 (dihydroxylation)
        42.01056,   # C2H2O (acetylation)
        42.04695,   # C3H6 (propylation)
        43.98983,   # CO2 (carboxylation)
        44.02621,   # C2H4O (hydroxyethyl)
        56.06260,   # C4H8 (isobutene)
        58.00548,   # C2H2O2 (glycolyl)
        58.04186,   # C3H6O
        68.06260,   # C5H8 (prenylation / isoprene)
        70.00548,   # C3H2O2
        79.95681,   # SO3 (sulfation)
        79.96633,   # HPO3 (phosphorylation)
        84.05751,   # C5H8O (hydroxyprenyl)
        86.00039,   # C3H2O3 (malonylation)
        132.04226,  # C5H8O4 (pentoside)
        146.03678,  # C9H6O2 (coumaroyl)
        146.05791,  # C6H10O4 (deoxyhexoside / rhamnoside)
        162.03169,  # C9H6O3 (caffeoyl)
        162.05282,  # C6H10O5 (hexoside)
        176.03209,  # C6H8O6 (glucuronide)
        176.04734,  # C10H8O3 (feruloyl)
    ],
    dtype=np.float64,
)

FRAG_MIN_MZ = 40.0
FRAG_MAX_MZ = 1000.0
BIN_SIZE = 0.10
N_FRAG_BINS = int(round((FRAG_MAX_MZ - FRAG_MIN_MZ) / BIN_SIZE))  # 9600
NL_MIN = 12.0
NL_MAX = 512.0
N_NL_BINS = int(round((NL_MAX - NL_MIN) / BIN_SIZE))  # 5000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def adduct_to_neutral_mass(prec_mz: float, adduct: str) -> float | None:
    """Strictly convert precursor m/z + adduct string to neutral mass; returns None for unsupported adducts."""
    if not (isinstance(prec_mz, (int, float)) and math.isfinite(prec_mz) and prec_mz > 0.0):
        return None
    ad = str(adduct).strip() if adduct is not None else ""
    off = ADDUCT_NM_OFFSET.get(ad)
    if off is None:
        return None
    nm = float(prec_mz) - off
    if not (math.isfinite(nm) and nm > 10.0):
        return None
    return nm


def is_biosynthetic_dm(abs_nm_dm: float, tol_da: float = 0.015) -> bool:
    """Check if a finite neutral-mass difference matches a curated biosynthetic transformation."""
    if not math.isfinite(abs_nm_dm):
        return False
    return bool(np.min(np.abs(BIO_DELTA_MASSES - abs_nm_dm)) <= tol_da)


def _bin_spectrum_peaks(
    mz: np.ndarray,
    it: np.ndarray,
    prec_mz: float,
    top_k: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean a single spectrum -> top-K fragment peaks + L2-normalized fragment & NL bin indices/values."""
    if len(mz) == 0 or not math.isfinite(prec_mz):
        e_i = np.empty(0, dtype=np.int32)
        e_f = np.empty(0, dtype=np.float32)
        return e_f, e_f, e_i, e_f, e_i, e_f
    keep = (mz >= FRAG_MIN_MZ) & (mz < prec_mz - 1.5) & (it > 0.0) & np.isfinite(mz) & np.isfinite(it)
    if not np.any(keep):
        e_i = np.empty(0, dtype=np.int32)
        e_f = np.empty(0, dtype=np.float32)
        return e_f, e_f, e_i, e_f, e_i, e_f
    m = mz[keep].astype(np.float32)
    v = it[keep].astype(np.float32)
    mx = float(v.max())
    if mx <= 0.0:
        e_i = np.empty(0, dtype=np.int32)
        e_f = np.empty(0, dtype=np.float32)
        return e_f, e_f, e_i, e_f, e_i, e_f
    km = v >= mx * 0.005
    if np.any(km):
        m = m[km]
        v = v[km]
    w = np.sqrt(v / mx) * np.power(np.clip(m / 100.0, 0.25, 10.0), 0.25)
    if len(m) > top_k:
        idx = np.argpartition(-w, top_k)[:top_k]
        m = m[idx]
        w = w[idx]
    ord_m = np.argsort(m)
    m = m[ord_m]
    w = w[ord_m]
    wn = float(np.linalg.norm(w))
    if wn > 0.0:
        w = (w / wn).astype(np.float32)

    in_f = (m >= FRAG_MIN_MZ) & (m < FRAG_MAX_MZ)
    if np.any(in_f):
        fb = np.clip(np.floor((m[in_f] - FRAG_MIN_MZ) / BIN_SIZE).astype(np.int32), 0, N_FRAG_BINS - 1)
        fw = w[in_f]
        u_fb, inv = np.unique(fb, return_inverse=True)
        u_fw = np.zeros(len(u_fb), dtype=np.float32)
        np.add.at(u_fw, inv, fw)
        nrm = float(np.linalg.norm(u_fw))
        if nrm > 0.0:
            u_fw /= nrm
    else:
        u_fb = np.empty(0, dtype=np.int32)
        u_fw = np.empty(0, dtype=np.float32)

    nl = prec_mz - m
    in_nl = (nl >= NL_MIN) & (nl < NL_MAX)
    if np.any(in_nl):
        nb = np.clip(np.floor((nl[in_nl] - NL_MIN) / BIN_SIZE).astype(np.int32), 0, N_NL_BINS - 1)
        nw = w[in_nl]
        u_nb, inv = np.unique(nb, return_inverse=True)
        u_nw = np.zeros(len(u_nb), dtype=np.float32)
        np.add.at(u_nw, inv, nw)
        nrm = float(np.linalg.norm(u_nw))
        if nrm > 0.0:
            u_nw /= nrm
    else:
        u_nb = np.empty(0, dtype=np.int32)
        u_nw = np.empty(0, dtype=np.float32)

    return m, w, u_fb, u_fw, u_nb, u_nw


def _validate_ref_arrays(out: dict[str, Any]) -> None:
    for pol_tag in ("pos", "neg"):
        d = out[pol_tag]
        n = len(d["sids"])
        assert n > 0, f"Empty {pol_tag} reference index"
        assert len(d["precs"]) == n and len(d["nms"]) == n
        assert np.all(np.isfinite(d["precs"])) and np.all(d["precs"] > 0.0), f"Invalid precs in {pol_tag}"
        assert np.all(np.isfinite(d["nms"])) and np.all(d["nms"] > 0.0), f"Invalid nms (NaN/<=0) in {pol_tag}"
        assert len(d["p_off"]) == n + 1 and int(d["p_off"][-1]) == len(d["p_mz"]) == len(d["p_w"])
        assert d["X_frag"].shape == (n, N_FRAG_BINS) and d["X_nl"].shape == (n, N_NL_BINS)


def build_molnet_ref_index(
    work_dir: Path,
    train_structs_path: Path,
    cache_path: Path | None = None,
    top_k_peaks: int = 36,
    prefer_timstof: bool = False,
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Build (fresh in memory when cache_path=None) or load provenance-verified BT-4 reference index."""
    t0 = time.time()
    work_dir = Path(work_dir)
    train_structs_path = Path(train_structs_path)
    ts_sha = _sha256_file(train_structs_path)
    if verify_sha:
        assert ts_sha == EXPECTED_TRAIN_STRUCTS_SHA, (
            f"train_structs.parquet SHA mismatch: got {ts_sha}, expected {EXPECTED_TRAIN_STRUCTS_SHA}"
        )

    ts = pd.read_parquet(train_structs_path, columns=["sid", "inchikey14", "smiles", "mass"])
    sid_to_ik14 = ts.set_index("sid")["inchikey14"].astype(str).to_dict()
    sid_to_smi = ts.set_index("sid")["smiles"].astype(str).to_dict()
    valid_sids = set(int(x) for x in ts["sid"].to_numpy())

    prov_key = f"{BUILDER_VERSION}|ts={ts_sha}|k={top_k_peaks}|tims={int(prefer_timstof)}"
    if cache_path is not None and Path(cache_path).is_file():
        z = np.load(cache_path, allow_pickle=False)
        cached_prov = str(z["provenance"].item()) if "provenance" in z.files else ""
        if cached_prov == prov_key:
            out: dict[str, Any] = {
                "sid_to_ik14": sid_to_ik14,
                "sid_to_smi": sid_to_smi,
                "provenance": prov_key,
                "train_structs_sha": ts_sha,
                "n_rejected_invalid_rows": int(z["n_rejected_invalid_rows"].item()),
            }
            for pol_tag in ("pos", "neg"):
                out[pol_tag] = {
                    "sids": z[f"{pol_tag}_sids"],
                    "precs": z[f"{pol_tag}_precs"],
                    "nms": z[f"{pol_tag}_nms"],
                    "p_off": z[f"{pol_tag}_p_off"],
                    "p_mz": z[f"{pol_tag}_p_mz"],
                    "p_w": z[f"{pol_tag}_p_w"],
                    "X_frag": sparse.csr_matrix(
                        (z[f"{pol_tag}_f_data"], z[f"{pol_tag}_f_idx"], z[f"{pol_tag}_f_indptr"]),
                        shape=(len(z[f"{pol_tag}_sids"]), N_FRAG_BINS),
                    ),
                    "X_nl": sparse.csr_matrix(
                        (z[f"{pol_tag}_n_data"], z[f"{pol_tag}_n_idx"], z[f"{pol_tag}_n_indptr"]),
                        shape=(len(z[f"{pol_tag}_sids"]), N_NL_BINS),
                    ),
                }
            _validate_ref_arrays(out)
            print(
                f"  [BT-4 v2 index loaded (verified cache) in {time.time()-t0:.1f}s] "
                f"pos={len(out['pos']['sids']):,} neg={len(out['neg']['sids']):,} "
                f"rejected={out['n_rejected_invalid_rows']} tims={prefer_timstof}",
                flush=True,
            )
            return out

    cols_req = ["sid", "mode", "precursor_mz", "nm", "ce_mean", "n_clean"]
    if prefer_timstof:
        cols_req.append("instr")
    meta = pd.read_parquet(work_dir / "spec_meta.parquet", columns=cols_req)
    assert len(meta) == EXPECTED_SPEC_META_ROWS, (
        f"spec_meta.parquet row count mismatch: got {len(meta)}, expected {EXPECTED_SPEC_META_ROWS}"
    )
    off = np.load(work_dir / "spec_off.npy", mmap_mode="r")
    mz_all = np.load(work_dir / "spec_mz.npy", mmap_mode="r")
    it_all = np.load(work_dir / "spec_it.npy", mmap_mode="r")
    assert len(off) == len(meta) + 1

    # Strict validity filter: reject non-finite / non-positive precursor_mz, nm, invalid sid/mode, n_clean < 4
    sid_arr = meta["sid"].to_numpy()
    mode_arr = meta["mode"].to_numpy()
    prec_arr = meta["precursor_mz"].to_numpy(dtype=np.float64)
    nm_arr = meta["nm"].to_numpy(dtype=np.float64)
    n_cl = meta["n_clean"].to_numpy(dtype=np.float32)

    valid_mask = (
        np.isfinite(sid_arr)
        & np.isin(mode_arr, (-1, 1))
        & np.isfinite(prec_arr)
        & (prec_arr > 20.0)
        & (prec_arr < 3000.0)
        & np.isfinite(nm_arr)
        & (nm_arr > 10.0)
        & (nm_arr < 3000.0)
        & (n_cl >= 4)
    )
    n_rejected = int((~valid_mask).sum())
    meta["_row"] = np.arange(len(meta), dtype=np.int64)
    ce = np.nan_to_num(meta["ce_mean"].to_numpy(dtype=np.float32), nan=30.0)
    # Prefer rich fragment spectra (8..80 peaks) & moderate CE (20..45 eV); optionally prefer timsTOF!
    qual = np.minimum(n_cl, 45.0) / 45.0 - 0.008 * np.abs(ce - 32.0) - 0.35 * (n_cl < 5).astype(np.float32)
    if prefer_timstof and "instr" in meta.columns:
        instr_s = meta["instr"].astype(str).str.lower()
        is_tims = (instr_s.str.contains("tims") | (meta["instr"].to_numpy() == 1)).to_numpy(dtype=np.float32)
        qual = qual + 0.50 * is_tims
    meta["_qual"] = qual

    valid = (
        meta.loc[valid_mask]
        .sort_values(["_qual", "_row"], ascending=[False, True], kind="mergesort")
        .drop_duplicates(["sid", "mode"], keep="first")
    )
    # Also ensure every selected sid exists in train_structs
    valid = valid[valid["sid"].isin(valid_sids)]

    out = {
        "sid_to_ik14": sid_to_ik14,
        "sid_to_smi": sid_to_smi,
        "provenance": prov_key,
        "train_structs_sha": ts_sha,
        "n_rejected_invalid_rows": n_rejected,
    }
    save_dict: dict[str, Any] = {
        "provenance": np.array(prov_key),
        "n_rejected_invalid_rows": np.array(n_rejected, dtype=np.int64),
    }

    for mode_val, pol_tag in ((1, "pos"), (-1, "neg")):
        sub = valid[valid["mode"] == mode_val].sort_values("sid", kind="mergesort")
        rows = sub["_row"].to_numpy(dtype=np.int64)
        sids = sub["sid"].to_numpy(dtype=np.int32)
        precs = sub["precursor_mz"].to_numpy(dtype=np.float32)
        nms = sub["nm"].to_numpy(dtype=np.float32)

        n_ent = len(rows)
        p_off = np.zeros(n_ent + 1, dtype=np.int64)
        p_mz_chunks, p_w_chunks = [], []
        f_indptr = np.zeros(n_ent + 1, dtype=np.int64)
        f_idx_chunks, f_dat_chunks = [], []
        n_indptr = np.zeros(n_ent + 1, dtype=np.int64)
        n_idx_chunks, n_dat_chunks = [], []

        for i in range(n_ent):
            r = int(rows[i])
            s0, s1 = int(off[r]), int(off[r + 1])
            pm, pw, fb, fw, nb, nw = _bin_spectrum_peaks(
                mz_all[s0:s1], it_all[s0:s1], float(precs[i]), top_k=top_k_peaks
            )
            p_mz_chunks.append(pm); p_w_chunks.append(pw)
            p_off[i + 1] = p_off[i] + len(pm)
            f_idx_chunks.append(fb); f_dat_chunks.append(fw)
            f_indptr[i + 1] = f_indptr[i] + len(fb)
            n_idx_chunks.append(nb); n_dat_chunks.append(nw)
            n_indptr[i + 1] = n_indptr[i] + len(nb)

        p_mz = np.concatenate(p_mz_chunks) if p_mz_chunks else np.empty(0, dtype=np.float32)
        p_w = np.concatenate(p_w_chunks) if p_w_chunks else np.empty(0, dtype=np.float32)
        f_idx = np.concatenate(f_idx_chunks) if f_idx_chunks else np.empty(0, dtype=np.int32)
        f_dat = np.concatenate(f_dat_chunks) if f_dat_chunks else np.empty(0, dtype=np.float32)
        n_idx = np.concatenate(n_idx_chunks) if n_idx_chunks else np.empty(0, dtype=np.int32)
        n_dat = np.concatenate(n_dat_chunks) if n_dat_chunks else np.empty(0, dtype=np.float32)

        out[pol_tag] = {
            "sids": sids,
            "precs": precs,
            "nms": nms,
            "p_off": p_off,
            "p_mz": p_mz,
            "p_w": p_w,
            "X_frag": sparse.csr_matrix((f_dat, f_idx, f_indptr), shape=(n_ent, N_FRAG_BINS)),
            "X_nl": sparse.csr_matrix((n_dat, n_idx, n_indptr), shape=(n_ent, N_NL_BINS)),
        }
        save_dict[f"{pol_tag}_sids"] = sids
        save_dict[f"{pol_tag}_precs"] = precs
        save_dict[f"{pol_tag}_nms"] = nms
        save_dict[f"{pol_tag}_p_off"] = p_off
        save_dict[f"{pol_tag}_p_mz"] = p_mz
        save_dict[f"{pol_tag}_p_w"] = p_w
        save_dict[f"{pol_tag}_f_data"] = f_dat
        save_dict[f"{pol_tag}_f_idx"] = f_idx
        save_dict[f"{pol_tag}_f_indptr"] = f_indptr
        save_dict[f"{pol_tag}_n_data"] = n_dat
        save_dict[f"{pol_tag}_n_idx"] = n_idx
        save_dict[f"{pol_tag}_n_indptr"] = n_indptr

    _validate_ref_arrays(out)
    del meta, valid
    gc.collect()

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **save_dict)
    print(
        f"  [BT-4 v2 index built fresh in {time.time()-t0:.1f}s] "
        f"pos={len(out['pos']['sids']):,} neg={len(out['neg']['sids']):,} "
        f"rejected={n_rejected} tims={prefer_timstof}",
        flush=True,
    )
    return out


def _exact_greedy_cosine(
    q_mz: np.ndarray,
    q_w: np.ndarray,
    q_prec: float,
    r_mz: np.ndarray,
    r_w: np.ndarray,
    r_prec: float,
) -> tuple[float, float, float]:
    """Compute exact 15-ppm (sim_mod, sim_dir, sim_nl) between two L2-normalized top-K spectra."""
    nq, nr = len(q_mz), len(r_mz)
    if nq < 3 or nr < 3:
        return 0.0, 0.0, 0.0
    dm = q_prec - r_prec
    tol = np.maximum(0.008, q_mz[:, None] * 15e-6)
    diff = q_mz[:, None] - r_mz[None, :]
    m_dir = np.abs(diff) <= tol
    m_shf = np.abs(diff - dm) <= tol
    m_mod = m_dir | m_shf

    def _greedy(mask: np.ndarray, min_peaks: int) -> float:
        qi, ri = np.nonzero(mask)
        if len(qi) < min_peaks:
            return 0.0
        prods = q_w[qi] * r_w[ri]
        ord_p = np.argsort(-prods, kind="mergesort")
        used_q = np.zeros(nq, dtype=bool)
        used_r = np.zeros(nr, dtype=bool)
        tot = 0.0
        cnt = 0
        for idx in ord_p:
            a, b = int(qi[idx]), int(ri[idx])
            if not used_q[a] and not used_r[b]:
                used_q[a] = True
                used_r[b] = True
                tot += float(prods[idx])
                cnt += 1
        return tot if cnt >= min_peaks else 0.0

    return _greedy(m_mod, 3), _greedy(m_dir, 2), _greedy(m_shf, 2)


def _extract_morgan_and_scaf(smiles_set: set[str], need_scaf: bool = False) -> tuple[dict[str, Any], dict[str, str]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    fps: dict[str, Any] = {}
    scafs: dict[str, str] = {}
    for s in smiles_set:
        try:
            m = Chem.MolFromSmiles(s) if s else None
            if m is None:
                continue
            fps[s] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            if need_scaf:
                try:
                    scafs[s] = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                except Exception:
                    scafs[s] = ""
        except Exception:
            continue
    return fps, scafs


def _parse_spec_row_standalone(r: Any) -> tuple | None:
    """Self-contained spectrum row parser (no external src dependency required in Kaggle standalone mode)."""
    try:
        if isinstance(r, dict):
            mz = np.asarray(r.get("ms2_mzs", []), dtype=np.float64)
            it = np.asarray(r.get("ms2_normalized_intensities", []), dtype=np.float32)
            prec = float(r.get("precursor_mz", np.nan))
            ad_s = str(r.get("adduct", ""))
            pol_raw = str(r.get("ionization_mode", r.get("polarity", ""))).lower()
            ce_raw = r.get("collision_energy_ev", r.get("collision_energy", 30.0))
        else:
            mz = np.asarray(getattr(r, "ms2_mzs", []), dtype=np.float64)
            it = np.asarray(getattr(r, "ms2_normalized_intensities", []), dtype=np.float32)
            prec = float(getattr(r, "precursor_mz", np.nan))
            ad_s = str(getattr(r, "adduct", ""))
            pol_raw = str(getattr(r, "ionization_mode", getattr(r, "polarity", ""))).lower()
            ce_raw = getattr(r, "collision_energy_ev", getattr(r, "collision_energy", 30.0))
        if len(mz) == 0 or len(mz) != len(it) or not (math.isfinite(prec) and prec > 20.0):
            return None
        if "neg" in pol_raw or pol_raw in ("-1", "-"):
            pol_i = -1
        elif "pos" in pol_raw or pol_raw in ("1", "+1", "+"):
            pol_i = 1
        elif ad_s.endswith("-"):
            pol_i = -1
        elif ad_s.endswith("+"):
            pol_i = 1
        else:
            return None
        if isinstance(ce_raw, (list, tuple, np.ndarray)):
            arr_ce = [float(x) for x in ce_raw if x is not None and math.isfinite(float(x))]
            ce_m = float(np.mean(arr_ce)) if arr_ce else 30.0
        else:
            ce_m = float(ce_raw) if (ce_raw is not None and math.isfinite(float(ce_raw))) else 30.0
        return (mz, it, prec, ad_s, pol_i, ce_m)
    except Exception:
        return None


def _select_diverse_query_specs(parsed: list[tuple], max_specs: int = 6) -> list[tuple]:
    """Select up to `max_specs` diverse spectra spanning polarities and collision energies."""
    if len(parsed) <= max_specs:
        return parsed
    pos = [p for p in parsed if p[4] > 0]
    neg = [p for p in parsed if p[4] < 0]

    def _pick(grp: list[tuple], k: int) -> list[tuple]:
        if len(grp) <= k:
            return grp
        # Sort by collision energy and pick evenly spaced quantiles (preferring richer peak count within ties)
        s = sorted(grp, key=lambda x: (x[5], -len(x[0])))
        idxs = np.linspace(0, len(s) - 1, k).round().astype(int)
        seen, out = set(), []
        for idx in idxs:
            if int(idx) not in seen:
                seen.add(int(idx))
                out.append(s[int(idx)])
        return out

    if pos and neg:
        k_pos = max(1, (max_specs + 1) // 2)
        k_neg = max(1, max_specs - k_pos)
        return _pick(pos, k_pos) + _pick(neg, k_neg)
    return _pick(parsed, max_specs)


def compute_molnet_features(
    spec_rows_by_mid: dict[str, list[Any]],
    cands_by_mid: dict[str, list[str]],
    ref_index: dict[str, Any],
    exclude_ik14s: set[str] | None = None,
    exclude_scafs_by_mid: dict[str, str] | None = None,
    min_dm: float = 0.05,
    max_dm: float = 250.0,
    coarse_k: int = 48,
    top_nbrs: int = 16,
    max_query_specs: int = 6,
    sparse_chunk: int = BT4_SPARSE_CHUNK,
    deadline_ts: float | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Compute the 10-dim hardened BT-4 Molecular Networking vector per (mid, smiles).

    Note: In production inference, `exclude_ik14s=None` and `exclude_scafs_by_mid=None` (zero truth privilege!).
    Unsupported query adducts are cleanly rejected (counted in `n_rejected_adduct_specs`).
    """
    from rdkit import DataStructs

    t0 = time.time()
    sid_to_ik14 = ref_index["sid_to_ik14"]
    sid_to_smi = ref_index["sid_to_smi"]
    excl = exclude_ik14s or set()

    keep_mask: dict[str, np.ndarray] = {}
    for pol_tag in ("pos", "neg"):
        sids = ref_index[pol_tag]["sids"]
        if excl:
            keep_mask[pol_tag] = np.array([sid_to_ik14.get(int(s), "") not in excl for s in sids], dtype=bool)
        else:
            keep_mask[pol_tag] = np.ones(len(sids), dtype=bool)

    q_f_rows, q_f_cols, q_f_vals = {"pos": [], "neg": []}, {"pos": [], "neg": []}, {"pos": [], "neg": []}
    q_n_rows, q_n_cols, q_n_vals = {"pos": [], "neg": []}, {"pos": [], "neg": []}, {"pos": [], "neg": []}
    q_meta_by_pol: dict[str, list[tuple[str, float, float, np.ndarray, np.ndarray]]] = {"pos": [], "neg": []}
    n_rejected_adduct_specs = 0
    rejected_adduct_examples: set[str] = set()

    for mid in cands_by_mid:
        raw_rows = spec_rows_by_mid.get(mid, [])
        if not raw_rows:
            continue
        parsed = [p for p in (_parse_spec_row_standalone(r) for r in raw_rows[:48]) if p is not None]
        if not parsed:
            continue
        # Reject unsupported query adducts BEFORE selecting diverse query spectra!
        valid_ad = []
        for p in parsed:
            mz, it, prec, ad_s, pol_i, ce_m = p
            q_nm = adduct_to_neutral_mass(prec, ad_s)
            if q_nm is None:
                n_rejected_adduct_specs += 1
                if len(rejected_adduct_examples) < 10:
                    rejected_adduct_examples.add(ad_s)
                continue
            valid_ad.append((mz, it, prec, ad_s, pol_i, ce_m, q_nm))
        if not valid_ad:
            continue
        sel = _select_diverse_query_specs(valid_ad, max_specs=max_query_specs)
        for sp in sel:
            mz, it, prec, ad_s, pol_i, ce_m, q_nm = sp
            pol_tag = "pos" if pol_i >= 0 else "neg"
            pm, pw, fb, fw, nb, nw = _bin_spectrum_peaks(mz, it, prec, top_k=36)
            if len(pm) < 3:
                continue
            ridx = len(q_meta_by_pol[pol_tag])
            q_meta_by_pol[pol_tag].append((mid, float(prec), float(q_nm), pm, pw))
            if len(fb) > 0:
                q_f_rows[pol_tag].append(np.full(len(fb), ridx, dtype=np.int32))
                q_f_cols[pol_tag].append(fb)
                q_f_vals[pol_tag].append(fw)
            if len(nb) > 0:
                q_n_rows[pol_tag].append(np.full(len(nb), ridx, dtype=np.int32))
                q_n_cols[pol_tag].append(nb)
                q_n_vals[pol_tag].append(nw)

    best_nbrs_by_mid: dict[str, dict[int, tuple[float, float, float, bool]]] = defaultdict(dict)

    for pol_tag in ("pos", "neg"):
        q_list = q_meta_by_pol[pol_tag]
        if not q_list:
            continue
        nq_tot = len(q_list)
        ref = ref_index[pol_tag]
        r_sids = ref["sids"]
        r_precs = ref["precs"]
        r_nms = ref["nms"]
        p_off = ref["p_off"]
        p_mz = ref["p_mz"]
        p_w = ref["p_w"]
        kmask = keep_mask[pol_tag]

        Qf = sparse.csr_matrix(
            (
                np.concatenate(q_f_vals[pol_tag]) if q_f_vals[pol_tag] else np.empty(0, dtype=np.float32),
                (
                    np.concatenate(q_f_rows[pol_tag]) if q_f_rows[pol_tag] else np.empty(0, dtype=np.int32),
                    np.concatenate(q_f_cols[pol_tag]) if q_f_cols[pol_tag] else np.empty(0, dtype=np.int32),
                ),
            ),
            shape=(nq_tot, N_FRAG_BINS),
        )
        Qn = sparse.csr_matrix(
            (
                np.concatenate(q_n_vals[pol_tag]) if q_n_vals[pol_tag] else np.empty(0, dtype=np.float32),
                (
                    np.concatenate(q_n_rows[pol_tag]) if q_n_rows[pol_tag] else np.empty(0, dtype=np.int32),
                    np.concatenate(q_n_cols[pol_tag]) if q_n_cols[pol_tag] else np.empty(0, dtype=np.int32),
                ),
            ),
            shape=(nq_tot, N_NL_BINS),
        )

        Xt_f = ref["X_frag"].T.tocsr()
        Xt_n = ref["X_nl"].T.tocsr()

        for b0 in range(0, nq_tot, sparse_chunk):
            if deadline_ts is not None and time.time() > deadline_ts:
                raise TimeoutError(f"BT-4 feature search exceeded deadline at {pol_tag} chunk {b0}/{nq_tot}")
            b1 = min(nq_tot, b0 + sparse_chunk)
            Sf = (Qf[b0:b1] @ Xt_f).toarray()
            Sn = (Qn[b0:b1] @ Xt_n).toarray()
            Scomb = np.maximum(Sf, Sn) + 0.35 * np.minimum(Sf, Sn)
            del Sf, Sn
            for li in range(b1 - b0):
                mid, q_prec, q_nm, q_pm, q_pw = q_list[b0 + li]
                row_s = Scomb[li]
                # Strict dual analog window on BOTH precursor m/z AND neutral mass!
                adm_p = np.abs(r_precs - q_prec)
                adm_n = np.abs(r_nms - q_nm)
                ok = kmask & (adm_p >= min_dm) & (adm_p <= max_dm) & (adm_n >= min_dm) & (adm_n <= max_dm) & (row_s >= 0.12)
                cand_idx = np.flatnonzero(ok)
                if len(cand_idx) == 0:
                    continue
                if len(cand_idx) > coarse_k:
                    top_sub = np.argpartition(-row_s[cand_idx], coarse_k)[:coarse_k]
                    cand_idx = cand_idx[top_sub]
                nbr_map = best_nbrs_by_mid[mid]
                for ri in cand_idx:
                    ri_i = int(ri)
                    s0, s1 = int(p_off[ri_i]), int(p_off[ri_i + 1])
                    sm, sd, sn = _exact_greedy_cosine(
                        q_pm, q_pw, q_prec, p_mz[s0:s1], p_w[s0:s1], float(r_precs[ri_i])
                    )
                    if sm < 0.15 and sn < 0.15 and sd < 0.15:
                        continue
                    sid_i = int(r_sids[ri_i])
                    # Biosynthetic mass shift determined strictly from finite NEUTRAL-MASS difference!
                    bio = is_biosynthetic_dm(abs(q_nm - float(r_nms[ri_i])))
                    prev = nbr_map.get(sid_i)
                    if prev is None or sm > prev[0]:
                        nbr_map[sid_i] = (
                            max(sm, prev[0] if prev else 0.0),
                            max(sd, prev[1] if prev else 0.0),
                            max(sn, prev[2] if prev else 0.0),
                            bio or (prev[3] if prev else False),
                        )
            del Scomb
        del Xt_f, Xt_n, Qf, Qn
        gc.collect()

    t_search = time.time() - t0

    all_smis: set[str] = set()
    for cs in cands_by_mid.values():
        all_smis.update(cs)
    top_nbrs_clean: dict[str, list[tuple[str, float, float, float, bool]]] = {}
    for mid, nmap in best_nbrs_by_mid.items():
        items = sorted(nmap.items(), key=lambda kv: (-kv[1][0], -kv[1][2], kv[0]))
        chosen = items[:top_nbrs]
        seen_s = {k for k, _ in chosen}
        for k, v in sorted(nmap.items(), key=lambda kv: (-kv[1][2], kv[0]))[:8]:
            if k not in seen_s and v[2] >= 0.20:
                chosen.append((k, v))
                seen_s.add(k)
        lst = []
        for sid_i, (sm, sd, sn, bio) in chosen:
            smi = sid_to_smi.get(sid_i, "")
            if smi:
                lst.append((smi, sm, sd, sn, bio))
                all_smis.add(smi)
        top_nbrs_clean[mid] = lst

    need_scaf = exclude_scafs_by_mid is not None
    fps, scafs = _extract_morgan_and_scaf(all_smis, need_scaf=need_scaf)

    out: dict[str, dict[str, np.ndarray]] = {}
    n_with_nbrs = 0
    for mid, cs in cands_by_mid.items():
        nbrs = top_nbrs_clean.get(mid, [])
        if exclude_scafs_by_mid is not None:
            ex_sc = exclude_scafs_by_mid.get(mid, "")
            if ex_sc:
                nbrs = [x for x in nbrs if scafs.get(x[0], "") != ex_sc]

        valid_nbrs = [(fps[s], scafs.get(s, ""), sm, sd, sn, bio) for (s, sm, sd, sn, bio) in nbrs if s in fps]
        if valid_nbrs:
            n_with_nbrs += 1
        nbr_fps = [x[0] for x in valid_nbrs]
        nbr_scafs = [x[1] for x in valid_nbrs]
        arr_sm = np.array([x[2] for x in valid_nbrs], dtype=np.float64)
        arr_sd = np.array([x[3] for x in valid_nbrs], dtype=np.float64)
        arr_sn = np.array([x[4] for x in valid_nbrs], dtype=np.float64)
        arr_bio = np.array([x[5] for x in valid_nbrs], dtype=bool)

        best_sim = float(arr_sm.max()) if len(arr_sm) > 0 else 0.0
        n_good = int(np.sum(arr_sm >= 0.35)) if len(arr_sm) > 0 else 0
        log_ng = math.log1p(n_good)

        w_mod = np.maximum(0.0, arr_sm - 0.15) ** 2
        w_nl = np.maximum(0.0, arr_sn - 0.15) ** 2
        w_dir = np.maximum(0.0, arr_sd - 0.15) ** 2
        w_bio = np.where(arr_bio & (arr_sm >= 0.22), np.maximum(0.0, arr_sm - 0.15) ** 2, 0.0)
        top3_idx = np.argsort(-arr_sm)[: min(3, len(arr_sm))] if len(arr_sm) > 0 else np.empty(0, dtype=np.int64)
        w_top3 = (np.maximum(0.0, arr_sm[top3_idx] - 0.15) ** 3) if len(top3_idx) > 0 else np.empty(0, dtype=np.float64)

        mol_out: dict[str, np.ndarray] = {}
        for c_smi in dict.fromkeys(cs):
            vec = np.zeros(len(MN_FEAT_NAMES), dtype=np.float32)
            vec[8] = best_sim
            vec[9] = log_ng
            cfp = fps.get(c_smi)
            if cfp is not None and len(nbr_fps) > 0:
                tans = np.array(DataStructs.BulkTanimotoSimilarity(cfp, nbr_fps), dtype=np.float64)
                if w_mod.sum() > 1e-12:
                    vec[0] = float(np.dot(w_mod, tans) / w_mod.sum())
                if len(top3_idx) > 0 and w_top3.sum() > 1e-12:
                    vec[1] = float(np.dot(w_top3, tans[top3_idx]) / w_top3.sum())
                vec[2] = float(np.max(arr_sm * tans))
                if w_nl.sum() > 1e-12:
                    vec[3] = float(np.dot(w_nl, tans) / w_nl.sum())
                if w_dir.sum() > 1e-12:
                    vec[4] = float(np.dot(w_dir, tans) / w_dir.sum())
                if w_bio.sum() > 1e-12:
                    vec[5] = float(np.dot(w_bio, tans) / w_bio.sum())
                    vec[6] = float(np.max(np.where(arr_bio, arr_sm * tans, 0.0)))
                if need_scaf:
                    csc = scafs.get(c_smi, "")
                    if csc and w_mod.sum() > 1e-12:
                        smatch = np.array([1.0 if (ns and ns == csc) else 0.0 for ns in nbr_scafs], dtype=np.float64)
                        vec[7] = float(np.dot(w_mod, smatch) / w_mod.sum())
            mol_out[c_smi] = vec
        out[mid] = mol_out

    return out, dict(
        n_mols=len(out),
        n_with_nbrs=n_with_nbrs,
        n_uniq_smis=len(all_smis),
        n_rejected_adduct_specs=n_rejected_adduct_specs,
        rejected_adduct_examples=sorted(rejected_adduct_examples),
        search_s=round(t_search, 2),
        total_s=round(time.time() - t0, 2),
    )
