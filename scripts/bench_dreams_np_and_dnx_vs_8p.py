#!/usr/bin/env python3
"""Third-Paradigm Foundation Audit & 10-Scorer Cross-Paradigm Fusion Benchmark.

Tests:
  1. `sid0sid/casmi26-v15-assets/dreams_np_best.pt` (CC0 fine-tuned MIT DreaMS-NP, 10,226-bit FP)
  2. `experiments/public-intel/d2/dreamsfp_d2.pt` (MIT DreamsFP-D2, 10,226-bit FP)
  3. `experiments/dreams-nx/s1_15k_seed{42,1337}/best.pt` (Our own 2-seed DreamsNX nonlinear adapter)
  4. MANDATORY NEGATIVE CONTROLS:
     - `dreams_np_shuffled`: query spectra randomly permuted across molecules (must collapse!)
     - `dreams_np_randhead`: head weights randomly re-initialized (must collapse!)
  5. Full Cross-Paradigm Orthogonality Matrix vs `jnliang 6P` (v10, v9, v7cp, v11, ICE, GL) & `2xS20-XPhys-Fwd384`
  6. 10-Scorer Cross-Paradigm Same-Formula Fusion (STRICT sum_lam = 1.00) on `cb (120)` & `hard (500)`:
     - Public 0.527 `6P (KEEP1=True)`
     - `8P = 6P + 2xFwd384 (KEEP1=True)`
     - `10P = 6P + 2xFwd384 + DreaMS-NP + DreamsNX (KEEP1=True)`
     - `10P + 3-Paradigm Unanimous Guarded R1` (Forward + Cross-Attn + DreaMS-Foundation!)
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
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
V4CODE = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
FP_BITS_PATH = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/fp_bits.npy"
DREAMS_NP_PT = ROOT / "data/quarantine_dec7/sid0sid_v15_assets/dreams_np_best.pt"
DREAMS_D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
DNX_S42_PT = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_S1337_PT = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"

OUT_DIR = ROOT / "experiments/jnliang6p_vs_xphys"
SCORE_DIR = OUT_DIR / "scores"
SCORE_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import (
    _load_score_pq,
    _median_spearman,
    _save_score_pq,
    _standalone_mrr,
    rerank_multi_exact,
)
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s20_xphys_fwd_sweep import mrr_by_mid
from src.wave10_pubchem_d2_dnx import (
    _isolated_v4_casmi,
    compute_d2_logits_and_embeddings,
    load_dreams_nx_adapter,
)

_WORKER_BITS = None


def _init_fp_worker(bits_path: str, v4code_str: str):
    global _WORKER_BITS
    if v4code_str not in sys.path:
        sys.path.insert(0, v4code_str)
    _WORKER_BITS = np.load(bits_path)


def _fp_chunk(smis: list[str]) -> list[tuple[str, np.ndarray | None]]:
    from casmi import chem
    out = []
    for s in smis:
        raw = chem.raw_fingerprint(s)
        if raw is None:
            out.append((s, None))
        else:
            out.append((s, np.packbits(raw[_WORKER_BITS])))
    return out


def build_fp10226_cache(uniq_smis: list[str]) -> dict[str, np.ndarray]:
    t0 = time.time()
    chunks = [uniq_smis[i : i + 500] for i in range(0, len(uniq_smis), 500)]
    out = {}
    with ProcessPoolExecutor(
        max_workers=10, initializer=_init_fp_worker, initargs=(str(FP_BITS_PATH), str(V4CODE))
    ) as ex:
        for res in ex.map(_fp_chunk, chunks):
            for s, pk in res:
                if pk is not None:
                    out[s] = pk
    print(f"[fp10226] Computed {len(out):,}/{len(uniq_smis):,} fingerprints in {time.time()-t0:.1f}s", flush=True)
    return out


def spec_rows_to_d2_format(spec_map: dict[str, list]) -> dict[str, list[dict]]:
    out = {}
    for mid, rows in spec_map.items():
        lst = []
        for r in rows[:16]:
            ce_v = getattr(r, "collision_energy_ev", None)
            if isinstance(ce_v, (list, tuple, np.ndarray)):
                ce_arr = [float(x) for x in ce_v if x is not None and np.isfinite(x)]
                ce_m = float(np.mean(ce_arr)) if ce_arr else None
                ce_n = len(ce_arr) if ce_arr else 1
            else:
                ce_m = float(ce_v) if (ce_v is not None and np.isfinite(ce_v)) else None
                ce_n = 1
            pol_s = str(getattr(r, "ionization_mode", "positive")).lower()
            mode = 1 if pol_s.startswith("pos") else -1
            lst.append(dict(
                mz=np.asarray(r.ms2_mzs, dtype=np.float64),
                it=np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                prec=float(r.precursor_mz),
                adduct=str(getattr(r, "adduct", "") or ""),
                ce=ce_m,
                ce_n=ce_n,
                mode=mode,
            ))
        if lst:
            out[mid] = lst
    return out


def score_logits_against_fp(
    cands_by_mid: dict[str, list[str]],
    z_by_mid: dict[str, np.ndarray],
    fp_packed: dict[str, np.ndarray],
    nbits: int = 10226,
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]]]:
    """Compute exact Bernoulli log-likelihood (ll) AND cosine similarity on 10,226-bit FPs."""
    ll_out, cos_out = {}, {}
    for mid, cs in cands_by_mid.items():
        z = z_by_mid.get(mid)
        if z is None:
            continue
        z64 = z.astype(np.float64)
        # log(sigmoid(z)) and log(1 - sigmoid(z)) = -softplus(-z) and -softplus(z)
        # ll(y) = sum(y * z) - sum(softplus(z)) -> relative across candidates is JUST y @ z!
        # Plus probability cosine: cos(sigmoid(z), y)
        p = 1.0 / (1.0 + np.exp(-np.clip(z64, -30.0, 30.0)))
        p_norm = float(np.linalg.norm(p)) + 1e-12
        d_ll, d_cos = {}, {}
        for s in cs:
            pk = fp_packed.get(s)
            if pk is None:
                d_ll[s] = None; d_cos[s] = None
                continue
            y = np.unpackbits(pk)[:nbits].astype(np.float64)
            d_ll[s] = float(y @ z64)
            y_norm = float(np.sqrt(y.sum())) + 1e-12
            d_cos[s] = float((y @ p) / (y_norm * p_norm))
        ll_out[mid] = d_ll
        cos_out[mid] = d_cos
    return ll_out, cos_out


@torch.inference_mode()
def score_dreams_nx(
    cands_by_mid: dict[str, list[str]],
    emb_by_mid: dict[str, np.ndarray],
    fp_packed: dict[str, np.ndarray],
    ckpts: list[Path],
    device: str = "cuda",
    nbits: int = 10226,
) -> dict[str, dict[str, float | None]]:
    models = [load_dreams_nx_adapter(p, device=device, expected_sha=None)[0] for p in ckpts]
    out = {}
    for mid, cs in cands_by_mid.items():
        emb = emb_by_mid.get(mid)
        if emb is None or len(emb) == 0:
            continue
        valid_idx, fps = [], []
        for i, s in enumerate(cs):
            pk = fp_packed.get(s)
            if pk is not None:
                valid_idx.append(i)
                fps.append(np.unpackbits(pk)[:nbits])
        if len(valid_idx) < 2:
            continue
        e_t = torch.from_numpy(emb.astype(np.float32)).to(device)  # (n_pols, 2048)
        b_t = torch.from_numpy(np.stack(fps, axis=0).astype(np.float32)).to(device)  # (K_v, 10226)
        sc_sum = np.zeros(len(valid_idx), dtype=np.float64)
        for m in models:
            s_vec, _ = m.encode_spec(e_t)     # (n_pols, 512)
            m_vec = m.encode_mol(b_t)         # (K_v, 512)
            sims = (s_vec @ m_vec.T).mean(dim=0).float().cpu().numpy()
            sc_sum += sims
        sc_avg = sc_sum / len(models)
        d = {s: None for s in cs}
        for j, ci in enumerate(valid_idx):
            d[cs[ci]] = float(sc_avg[j])
        out[mid] = d
    for m in models:
        del m
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def compute_randhead_control(
    spectra_by_mid: dict[str, list[dict]],
    d_ckpt: Path,
    v4code_dir: Path,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Random-weight head control: load DreaMS-NP architecture, randomize head weights, verify collapse!"""
    with _isolated_v4_casmi(v4code_dir):
        from casmi import chem, dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra
        model = dm.load_dreams_fp(str(d_ckpt), device=device)
        torch.manual_seed(99999)
        for name, p in model.named_parameters():
            if "head" in name:
                if p.ndim >= 2:
                    torch.nn.init.xavier_uniform_(p)
                else:
                    torch.nn.init.zeros_(p)
        model.eval()
        n_peaks = int(getattr(model, "n_peaks", 100))
        items, mid_idx = [], []
        mids = list(spectra_by_mid.keys())
        for mi, mid in enumerate(mids):
            specs = spectra_by_mid[mid][:16]
            for md in (1, -1):
                grp = [s for s in specs if int(s["mode"]) == md]
                if not grp:
                    continue
                mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
                prec = float(np.median([s["prec"] for s in grp]))
                pm, pi = fpnet.prep_peaks(mm, ii, prec, n_peaks)
                ads = [s["adduct"] for s in grp]
                ad_top = max(set(ads), key=ads.count)
                items.append(dict(
                    mz=pm, it=pi, prec=prec, adduct_ix=int(chem.adduct_index(ad_top)),
                    ce=0.0, ce_known=0.0, n_merged=min(len(grp), 8), mode=float(md),
                ))
                mid_idx.append(mi)
        zs = []
        for s in range(0, len(items), 64):
            inp = fpnet.collate(items[s : s + 64], device)
            z_b, _ = model(*inp)
            zs.append(z_b.float().cpu().numpy())
        Z = np.concatenate(zs, 0)
        acc = defaultdict(list)
        for gi, mi in enumerate(mid_idx):
            acc[mi].append(Z[gi])
        out = {mids[mi]: np.mean(vs, axis=0).astype(np.float32) for mi, vs in acc.items()}
        del model
        torch.cuda.empty_cache()
        return out


def main():
    t0 = time.time()
    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()

    uniq_smis = sorted({str(s) for pn in ("cb", "hard") for s in panels[pn]["smiles"].unique()})
    fp_packed = build_fp10226_cache(uniq_smis)

    results = {}
    for pn in ("cb", "hard"):
        df = panels[pn]
        p_ords = cv3.compute_s12b_parent_orders(pn, df)
        cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
        spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
        d2_specs = spec_rows_to_d2_format(spec_map)

        # 1. DreaMS-NP (sid0sid CC0)
        z_dnp, _, meta_dnp = compute_d2_logits_and_embeddings(
            d2_specs, DREAMS_NP_PT, V4CODE, device="cuda", expected_sha=None
        )
        print(f"[{pn}] DreaMS-NP inference: {meta_dnp}", flush=True)
        dnp_ll, dnp_cos = score_logits_against_fp(cands_by_mid, z_dnp, fp_packed)
        _save_score_pq(SCORE_DIR / f"{pn}_dreams_np_ll.parquet", dnp_ll, "dreams_np_ll")
        _save_score_pq(SCORE_DIR / f"{pn}_dreams_np_cos.parquet", dnp_cos, "dreams_np_cos")

        # 2. MANDATORY CONTROLS for DreaMS-NP (shuffled query + random head!)
        rng = np.random.default_rng(20261207)
        mids_k = list(z_dnp.keys())
        perm_k = list(mids_k)
        rng.shuffle(perm_k)
        z_shuf = {m: z_dnp[pm] for m, pm in zip(mids_k, perm_k)}
        shuf_ll, _ = score_logits_against_fp(cands_by_mid, z_shuf, fp_packed)
        z_rand = compute_randhead_control(d2_specs, DREAMS_NP_PT, V4CODE, device="cuda")
        rand_ll, _ = score_logits_against_fp(cands_by_mid, z_rand, fp_packed)

        # 3. DreamsFP-D2 + Our own 2-seed DreamsNX adapter
        z_d2, emb_d2, meta_d2 = compute_d2_logits_and_embeddings(
            d2_specs, DREAMS_D2_PT, V4CODE, device="cuda", expected_sha=None
        )
        print(f"[{pn}] DreamsFP-D2 inference: {meta_d2}", flush=True)
        d2_ll, d2_cos = score_logits_against_fp(cands_by_mid, z_d2, fp_packed)
        dnx_sc = score_dreams_nx(cands_by_mid, emb_d2, fp_packed, [DNX_S42_PT, DNX_S1337_PT], device="cuda")
        _save_score_pq(SCORE_DIR / f"{pn}_dreams_d2_ll.parquet", d2_ll, "dreams_d2_ll")
        _save_score_pq(SCORE_DIR / f"{pn}_dreams_nx_2seed.parquet", dnx_sc, "dreams_nx_2seed")

        # Load cached jnliang 4P + our 2xS20-XPhys-Fwd384
        jn = {n: _load_score_pq(SCORE_DIR / f"{pn}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        x2_s2 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s2/cv3_scores/{pn}_fwd.parquet", "xphys_fwd")
        x2_s3 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s3/cv3_scores/{pn}_fwd.parquet", "xphys_fwd")
        x2_avg = {
            m: {
                s: (0.5 * x2_s2.get(m, {}).get(s) + 0.5 * x2_s3.get(m, {}).get(s))
                if (x2_s2.get(m, {}).get(s) is not None and x2_s3.get(m, {}).get(s) is not None)
                else x2_s3.get(m, {}).get(s)
                for s in cs
            }
            for m, cs in cands_by_mid.items()
        }

        has_icegl = (pn == "cb")
        ice_d, gl_d = {}, {}
        if has_icegl:
            for mid, g in df.groupby("molecule_id", sort=False):
                ms = str(mid)
                smis = g["smiles"].astype(str).tolist()
                ice_d[ms] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(smis, g["ice"])}
                gl_d[ms] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(smis, g["gl"])}

        # Standalone MRR + Negative Controls
        standalone = {
            "parent_s12b": round(float(np.mean(list(mrr_by_mid(df, p_ords).values()))), 5),
            "xphys_2x384": _standalone_mrr(df, p_ords, x2_avg),
            "jn_v10_cv": _standalone_mrr(df, p_ords, jn["v10_cv"]),
            "jn_v11_cv": _standalone_mrr(df, p_ords, jn["v11_cv"]),
            "dreams_np_ll": _standalone_mrr(df, p_ords, dnp_ll),
            "dreams_np_cos": _standalone_mrr(df, p_ords, dnp_cos),
            "CTRL_dreams_np_SHUFFLED": _standalone_mrr(df, p_ords, shuf_ll),
            "CTRL_dreams_np_RANDHEAD": _standalone_mrr(df, p_ords, rand_ll),
            "dreams_d2_ll": _standalone_mrr(df, p_ords, d2_ll),
            "dreams_d2_cos": _standalone_mrr(df, p_ords, d2_cos),
            "dreams_nx_2seed": _standalone_mrr(df, p_ords, dnx_sc),
        }

        # Cross-Paradigm Orthogonality!
        ortho = {
            "rho(dreams_np, 2x384)": _median_spearman(df, dnp_ll, x2_avg),
            "rho(dreams_np, v10_cv)": _median_spearman(df, dnp_ll, jn["v10_cv"]),
            "rho(dreams_np, v11_cv)": _median_spearman(df, dnp_ll, jn["v11_cv"]),
            "rho(dreams_np, dreams_d2)": _median_spearman(df, dnp_ll, d2_ll),
            "rho(dreams_np, dreams_nx)": _median_spearman(df, dnp_ll, dnx_sc),
            "rho(dreams_nx, 2x384)": _median_spearman(df, dnx_sc, x2_avg),
            "rho(dreams_nx, v10_cv)": _median_spearman(df, dnx_sc, jn["v10_cv"]),
        }
        if has_icegl:
            ortho["rho(dreams_np, ice)"] = _median_spearman(df, dnp_ll, ice_d)
            ortho["rho(dreams_np, gl)"] = _median_spearman(df, dnp_ll, gl_d)

        # 10-Scorer Cross-Paradigm Fusion Sweep (STRICT sum_lam = 1.00!)
        def run_10p(w_6p: float, w_xphys: float, w_dnp: float, w_d2: float, w_dnx: float, keep1: bool = True, tri_r1: bool = False, z_thr: float = 1.15, m_thr: float = 0.25):
            ords = []
            r1_m, r1_w, r1_l = 0, 0, 0
            for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
                ms = str(mid)
                smis_all = g["smiles"].astype(str).tolist()
                fms_all = g["formula"].astype(str).tolist()
                lbls = g["label"].to_numpy()
                smis = [smis_all[i] for i in p_ord]
                fms = [fms_all[i] for i in p_ord]
                v10d, v9d, cpd, v11d = jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})
                xd2, xd3 = x2_s2.get(ms, {}), x2_s3.get(ms, {})
                dnpd, d2d, dnxd = dnp_ll.get(ms, {}), d2_ll.get(ms, {}), dnx_sc.get(ms, {})

                if has_icegl:
                    id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
                    hi = any(v is not None for v in id_.values())
                    hg = any(v is not None for v in gd_.values())
                    if hi and hg:
                        sdicts, lams = [id_, gd_, v10d, v9d, cpd, v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                    elif hi:
                        sdicts, lams = [id_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
                    elif hg:
                        sdicts, lams = [gd_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
                    else:
                        sdicts, lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]
                else:
                    sdicts, lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]

                lams = [x * w_6p for x in lams]
                if w_xphys > 0:
                    sdicts += [xd2, xd3]; lams += [0.5 * w_xphys, 0.5 * w_xphys]
                if w_dnp > 0:
                    sdicts += [dnpd]; lams += [w_dnp]
                if w_d2 > 0:
                    sdicts += [d2d]; lams += [w_d2]
                if w_dnx > 0:
                    sdicts += [dnxd]; lams += [w_dnx]

                if keep1 and len(smis) > 2:
                    rest_ord = rerank_multi_exact(smis[1:], [1.0 / (i + 2) for i in range(len(smis) - 1)], fms[1:], sdicts, lams, min_covered=2)
                    local_ord = [0] + [1 + j for j in rest_ord]
                else:
                    local_ord = rerank_multi_exact(smis, [1.0 / (i + 1) for i in range(len(smis))], fms, sdicts, lams, min_covered=2)

                # 3-Paradigm Unanimous Guarded R1!
                if keep1 and tri_r1 and len(local_ord) >= 2:
                    fm0 = fms[local_ord[0]]
                    sf_pos = [p for p in range(min(10, len(local_ord))) if fms[local_ord[p]] == fm0]
                    if len(sf_pos) >= 2:
                        sf_smis = [smis[local_ord[p]] for p in sf_pos]
                        def _zv(d):
                            raw = [d.get(s) for s in sf_smis]
                            vs = [v for v in raw if v is not None and math.isfinite(v)]
                            if len(vs) < 2: return None
                            st = float(np.std(vs))
                            if st <= 1e-12: return None
                            mu = float(np.mean(vs))
                            return np.array([(float(v) - mu) / st if (v is not None and math.isfinite(v)) else -1e9 for v in raw])
                        # Paradigm 1: Forward Frag consensus (2xFwd384 + v10)
                        zx = _zv(x2_avg.get(ms, {})); zv10 = _zv(v10d)
                        # Paradigm 2: Cross-Attention consensus (v11 + v7cp)
                        zv11 = _zv(v11d); zcp = _zv(cpd)
                        # Paradigm 3: Spectral Foundation Transformer (DreaMS-NP + DreamsNX)
                        zdnp = _zv(dnpd); zdnx = _zv(dnxd)
                        if zx is not None and zv10 is not None and zv11 is not None and zdnp is not None:
                            z_p1 = 0.5 * zx + 0.5 * zv10
                            z_p2 = 0.6 * zv11 + (0.4 * zcp if zcp is not None else 0.4 * zv11)
                            z_p3 = 0.6 * zdnp + (0.4 * zdnx if zdnx is not None else 0.4 * zdnp)
                            b1, b2, b3 = int(np.argmax(z_p1)), int(np.argmax(z_p2)), int(np.argmax(z_p3))
                            if b1 > 0 and b1 == b2 == b3:
                                g1, g2, g3 = float(z_p1[b1] - z_p1[0]), float(z_p2[b2] - z_p2[0]), float(z_p3[b3] - z_p3[0])
                                s1 = np.sort(z_p1)[::-1]; s3 = np.sort(z_p3)[::-1]
                                if g1 >= z_thr and g2 >= 0.6 * z_thr and g3 >= 0.8 * z_thr and float(s1[0] - s1[1]) >= m_thr and float(s3[0] - s3[1]) >= 0.5 * m_thr:
                                    win_p = sf_pos[b1]
                                    old_r1 = p_ord[local_ord[0]]
                                    new_r1 = p_ord[local_ord[win_p]]
                                    local_ord = [local_ord[win_p]] + [local_ord[k] for k in range(len(local_ord)) if k != win_p]
                                    r1_m += 1
                                    if lbls[new_r1] == 1 and lbls[old_r1] == 0: r1_w += 1
                                    elif lbls[new_r1] == 0 and lbls[old_r1] == 1: r1_l += 1

                ords.append([p_ord[j] for j in local_ord])
            mm = mrr_by_mid(df, ords)
            res = {"mrr_all": round(float(np.mean(list(mm.values()))), 5), "r1_moves": r1_m, "r1_W": r1_w, "r1_L": r1_l}
            if "polarity_stratum" in df.columns:
                neg_m = set(df.loc[df["polarity_stratum"].astype(str) == "neg_only", "molecule_id"].astype(str))
                if neg_m:
                    res["mrr_neg"] = round(float(np.mean([v for k, v in mm.items() if k in neg_m])), 5)
            if "exact_mass" in df.columns:
                mw450 = set(df.loc[(df["label"] == 1) & (df["exact_mass"] >= 450.0), "molecule_id"].astype(str))
                if mw450:
                    res["mrr_mw450"] = round(float(np.mean([v for k, v in mm.items() if k in mw450])), 5)
            return res

        arms = {
            "public_0527_6P_k1":         run_10p(1.00, 0.00, 0.00, 0.00, 0.00, True),
            "8P_6P65_xphys35_k1":        run_10p(0.65, 0.35, 0.00, 0.00, 0.00, True),
            "9P_6P55_xphys30_dnp15_k1":  run_10p(0.55, 0.30, 0.15, 0.00, 0.00, True),
            "10P_6P50_x25_dnp15_dnx10":  run_10p(0.50, 0.25, 0.15, 0.00, 0.10, True),
            "10P_6P45_x25_dnp15_d2_dnx": run_10p(0.45, 0.25, 0.12, 0.08, 0.10, True),
            "10P_6P40_x30_dnp20_dnx10":  run_10p(0.40, 0.30, 0.20, 0.00, 0.10, True),
            "10P_triR1_z12_m03":         run_10p(0.50, 0.25, 0.15, 0.00, 0.10, True, tri_r1=True, z_thr=1.20, m_thr=0.30),
            "10P_triR1_z10_m02":         run_10p(0.50, 0.25, 0.15, 0.00, 0.10, True, tri_r1=True, z_thr=1.00, m_thr=0.20),
            "10P_triR1_z08_m015":        run_10p(0.50, 0.25, 0.15, 0.00, 0.10, True, tri_r1=True, z_thr=0.80, m_thr=0.15),
            "10P_full_unlock":           run_10p(0.50, 0.25, 0.15, 0.00, 0.10, False),
        }
        results[pn] = {"standalone": standalone, "orthogonality": ortho, "arms": arms}
        print(f"\n================ {pn.upper()} 10P CROSS-PARADIGM SUMMARY ================", flush=True)
        print("Standalone & Controls:", json.dumps(standalone, indent=2), flush=True)
        print("Cross-Paradigm Ortho :", json.dumps(ortho, indent=2), flush=True)
        b6 = arms["public_0527_6P_k1"]["mrr_all"]
        for k, v in arms.items():
            print(f"  {k:28s}: mrr={v['mrr_all']:.5f} (vs 6P_k1: {v['mrr_all']-b6:+.5f}) | { {kk: vv for kk, vv in v.items() if kk != 'mrr_all'} }", flush=True)

    (OUT_DIR / "bench_10p_cross_paradigm.json").write_text(json.dumps(results, indent=2))
    print(f"\nALL DONE in {(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
