#!/usr/bin/env python3
"""Exact-Mass Peak Alignment Feature Extractor for S37 Campaign C3 (RegioSlate-XL Head).

Extracts permutation-equivariant exact-mass peak-candidate alignment tables directly from
our frozen V12-XL (20ch) and V14-Depth3 (28ch) forward-fragmentation models.
ZERO shortcuts: NO in_train, NO popularity, NO v66 scores, NO candidate ordering features!

Shared identically between Phase-0 pilot training/validation and Kaggle inference (0% skew).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch

from src.s20_xphys_physics import get_ion_channel_offsets_20
from src.s20_xphys_scores import _collate_parsed_recs
from src.s35_v12_model import S35V12FwdFragXL
from src.s36_v14_model import S36V14Depth3FwdXL
from src.s36_v14_physics import get_ion_channel_offsets_28


def _z_vec(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    if m.sum() < 2:
        return np.zeros_like(a, dtype=np.float32)
    sd = float(a[m].std())
    if sd < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    out = np.zeros_like(a, dtype=np.float32)
    out[m] = np.clip((a[m] - float(a[m].mean())) / sd, -4.0, 4.0).astype(np.float32)
    return out


def select_diverse_spectra_and_peaks(
    specs: list[tuple],
    max_specs: int = 4,
    max_peaks: int = 64,
) -> tuple[list[tuple], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select up to `max_specs` diverse spectra and up to `max_peaks` observed peaks.

    Each `sp` tuple matches V12/V14 format:
      (mz_np, it_np, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t)
    Returns:
      sel_specs: list of selected spectrum tuples
      pk_spec_idx: (P,) int32 index into sel_specs
      pk_mz: (P,) float64
      pk_it_norm: (P,) float32 (normalized intensity within its spectrum)
      pk_prec: (P,) float32
      pk_ce_pol: (P, 3) float32 [is_pos, ce_norm, log_rank_norm]
      n_valid: int
    """
    valid_specs = []
    for sp in specs:
        mz, it_sp, prec = sp[0], sp[1], float(sp[2])
        ok = (mz >= 40.0) & (mz < prec - 1.5) & (it_sp > 0.0)
        if int(ok.sum()) >= 1:
            valid_specs.append(sp)
    if not valid_specs:
        return (
            [],
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            0,
        )

    # Sort deterministically by (pol, adduct, ce) and pick evenly spaced if > max_specs
    valid_specs.sort(key=lambda s: (int(s[5]), str(s[4]), float(s[6]), -len(s[0])))
    if len(valid_specs) > max_specs:
        idxs = np.linspace(0, len(valid_specs) - 1, max_specs).round().astype(int).tolist()
        sel_specs = [valid_specs[i] for i in idxs]
    else:
        sel_specs = valid_specs

    all_pks = []
    for si, sp in enumerate(sel_specs):
        mz = np.asarray(sp[0], dtype=np.float64)
        it_sp = np.asarray(sp[1], dtype=np.float64)
        prec = float(sp[2])
        pol_i = int(sp[5])
        ce_m = float(sp[6])
        ok = (mz >= 40.0) & (mz < prec - 1.5) & (it_sp > 0.0)
        if not ok.any():
            continue
        mz_v = mz[ok]
        it_v = it_sp[ok]
        mmax = float(it_v.max())
        keep = it_v >= mmax * 0.002
        mz_v = mz_v[keep]
        it_v = it_v[keep]
        if len(mz_v) == 0:
            continue
        it_n = it_v / max(float(it_v.sum()), 1e-12)
        order = np.argsort(-it_n)
        for rk, idx in enumerate(order):
            all_pks.append((
                float(it_n[idx]),
                si,
                float(mz_v[idx]),
                float(it_n[idx]),
                prec,
                1.0 if pol_i > 0 else 0.0,
                min(max(ce_m, 0.0), 100.0) / 100.0,
                math.log1p(rk) / 4.0,
            ))

    if not all_pks:
        return (
            sel_specs,
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            0,
        )

    # Keep top max_peaks across selected spectra by normalized intensity, then sort by (spec_idx, mz)
    all_pks.sort(key=lambda x: -x[0])
    all_pks = all_pks[:max_peaks]
    all_pks.sort(key=lambda x: (x[1], x[2]))

    P = len(all_pks)
    pk_spec_idx = np.array([x[1] for x in all_pks], dtype=np.int32)
    pk_mz = np.array([x[2] for x in all_pks], dtype=np.float64)
    pk_it_norm = np.array([x[3] for x in all_pks], dtype=np.float32)
    pk_prec = np.array([x[4] for x in all_pks], dtype=np.float32)
    pk_ce_pol = np.array([[x[5], x[6], x[7]] for x in all_pks], dtype=np.float32)
    return sel_specs, pk_spec_idx, pk_mz, pk_it_norm, pk_prec, pk_ce_pol, P


def _align_one_cand_spec(
    obs_mz: np.ndarray,
    obs_it_norm: np.ndarray,
    prec_mz: float,
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    pred_sqrt: np.ndarray,
    ch_offs: np.ndarray,
    merge_da: float = 0.003,
    ppm_tol: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float]:
    """Exact 3-mDa coalesced alignment of predicted fragments onto obs_mz for 1 candidate x 1 spectrum.

    Returns:
      p_dist_at_obs: (P_s,) predicted probability at each observed peak
      hit_at_obs: (P_s,) 0/1 match indicator
      err_gauss: (P_s,) exp(-|dmz|/0.004) * hit
      c75, ent, bl75, expl_int_frac, expl_pk_frac
    """
    P_s = len(obs_mz)
    z_p = np.zeros(P_s, dtype=np.float32)
    if P_s == 0 or len(frag_mass) == 0:
        return z_p, z_p, z_p, 0.0, 0.0, 0.0, 0.0, 0.0

    ion_mz = frag_mass[:, None] + ch_offs[None, :]  # (F, C)
    in_rng = frag_gate & (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5)
    if not in_rng.any():
        return z_p, z_p, z_p, 0.0, 0.0, 0.0, 0.0, 0.0

    mzs = ion_mz[in_rng]
    ints = (pred_sqrt[in_rng].astype(np.float64)) ** 2
    ord_i = np.argsort(mzs)
    mzs = mzs[ord_i]
    ints = ints[ord_i]

    # Single-linkage 3-mDa coalescing
    if len(mzs) == 1:
        bmz = mzs
        bint = ints
    else:
        breaks = np.empty(len(mzs), dtype=bool)
        breaks[0] = True
        breaks[1:] = (mzs[1:] - mzs[:-1]) > merge_da
        starts = np.flatnonzero(breaks)
        bint = np.add.reduceat(ints, starts)
        cnts = np.diff(np.append(starts, len(mzs)))
        bmz = np.add.reduceat(mzs, starts) / cnts

    tot_p = float(bint.sum())
    if tot_p <= 1e-12:
        return z_p, z_p, z_p, 0.0, 0.0, 0.0, 0.0, 0.0
    p_dist = bint / tot_p

    # Vectorized nearest-bin search for each observed peak
    idx_hi = np.searchsorted(bmz, obs_mz)
    U = len(bmz)
    idx_hi_c = np.clip(idx_hi, 0, U - 1)
    idx_lo_c = np.clip(idx_hi - 1, 0, U - 1)
    d_hi = np.where(idx_hi < U, np.abs(bmz[idx_hi_c] - obs_mz), 1e9)
    d_lo = np.where(idx_hi > 0, np.abs(bmz[idx_lo_c] - obs_mz), 1e9)
    use_lo = d_lo < d_hi
    best_b = np.where(use_lo, idx_lo_c, idx_hi_c)
    best_e = np.where(use_lo, d_lo, d_hi)
    tol = np.maximum(0.005, obs_mz * (ppm_tol * 1e-6))
    hit = best_e <= tol

    p_at = np.where(hit, p_dist[best_b], 0.0).astype(np.float32)
    hit_f = hit.astype(np.float32)
    err_g = np.where(hit, np.exp(-best_e / 0.004), 0.0).astype(np.float32)

    # Exact spectral scores (Stein-Scott mz^0.75 cosine + spectral entropy similarity)
    expl_int = float(obs_it_norm[hit].sum())
    expl_pk = float(hit.mean())

    # Map observed intensities into coalesced bins + unmatched residual mass for exact cosine/entropy
    y_bin = np.zeros(U, dtype=np.float64)
    if hit.any():
        np.add.at(y_bin, best_b[hit], obs_it_norm[hit])
    unmatched_obs_mz = obs_mz[~hit]
    unmatched_obs_it = obs_it_norm[~hit]

    w_p = (bmz ** 0.75) * np.sqrt(np.maximum(p_dist, 0.0))
    w_yb = (bmz ** 0.75) * np.sqrt(np.maximum(y_bin, 0.0))
    w_yu = (unmatched_obs_mz ** 0.75) * np.sqrt(np.maximum(unmatched_obs_it, 0.0))
    num = float(np.dot(w_p, w_yb))
    den = math.sqrt(float(np.dot(w_p, w_p))) * math.sqrt(float(np.dot(w_yb, w_yb) + np.dot(w_yu, w_yu)))
    c75 = num / max(den, 1e-12)

    # Spectral entropy similarity (exact Li et al. 2021)
    def _ent(v: np.ndarray) -> float:
        m = v > 1e-12
        if not m.any():
            return 0.0
        vm = v[m]
        return float(-np.sum(vm * np.log(vm)))

    hp = _ent(p_dist)
    hq = _ent(obs_it_norm)
    mix_b = 0.5 * (p_dist + y_bin)
    mix_u = 0.5 * unmatched_obs_it
    hm = _ent(mix_b) + _ent(mix_u)
    ent = max(0.0, min(1.0, 1.0 - (2.0 * hm - hp - hq) / math.log(4.0)))
    bl75 = 0.65 * c75 + 0.35 * ent
    return p_at, hit_f, err_g, float(c75), float(ent), float(bl75), expl_int, expl_pk


@torch.inference_mode()
def extract_model_alignments(
    model: torch.nn.Module,
    items: list[dict],
    rec_cache: dict[str, Any],
    device: torch.device,
    is_v14: bool,
    max_specs: int = 4,
    max_peaks: int = 64,
) -> dict[str, dict[str, Any]]:
    """Run one frozen model (V12 or V14) across all slates and return peak alignment arrays."""
    model.eval()
    get_offs = get_ion_channel_offsets_28 if is_v14 else get_ion_channel_offsets_20
    out = {}

    for it in items:
        mid = str(it["mid"])
        smis = it["smis"]
        specs = it["specs"]
        K_all = len(smis)

        sel_specs, pk_si, pk_mz, pk_it, pk_prec, pk_cp, P = select_diverse_spectra_and_peaks(
            specs, max_specs=max_specs, max_peaks=max_peaks
        )
        p_at_all = np.zeros((K_all, P), dtype=np.float32)
        hit_all = np.zeros((K_all, P), dtype=np.float32)
        err_all = np.zeros((K_all, P), dtype=np.float32)
        c75_all = np.zeros(K_all, dtype=np.float32)
        bl75_all = np.zeros(K_all, dtype=np.float32)
        ent_all = np.zeros(K_all, dtype=np.float32)
        eint_all = np.zeros(K_all, dtype=np.float32)
        epk_all = np.zeros(K_all, dtype=np.float32)
        nat_all = np.zeros(K_all, dtype=np.float32)

        recs = [rec_cache.get(s) for s in smis]
        v_ix = [i for i, r in enumerate(recs) if r is not None]
        if not v_ix or P == 0:
            out[mid] = dict(
                pk_si=pk_si, pk_mz=pk_mz, pk_it=pk_it, pk_prec=pk_prec, pk_cp=pk_cp, P=P,
                p_at=p_at_all, hit=hit_all, err=err_all,
                c75=c75_all, bl75=bl75_all, ent=ent_all, eint=eint_all, epk=epk_all, nat=nat_all,
            )
            continue

        sub = [recs[i] for i in v_ix]
        K = len(sub)
        for ci, oi in enumerate(v_ix):
            nat_all[oi] = float(sub[ci]["n_atoms"])

        mb = _collate_parsed_recs(sub, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, g_mol, adj = model.encode_graphs(
                mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
            )
        atom_elem = mb["atom_cat"][:, :, 0]

        # Group selected spectra by condition key
        cgroups = defaultdict(list)
        for si, sp in enumerate(sel_specs):
            _, _, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t = sp
            cgroups[(aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, int(ce_kn > 0.5), round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1), round(is_t, 1))].append((si, sp))

        n_used = np.zeros(K_all, dtype=np.float32)
        for (aid, ad_s, pol_i, ce_r, ckn_i, cs_r, st_i, pr_r, t_val), grp in cgroups.items():
            ch_offs, ch_act_np = get_offs(ad_s, pol_i)
            ch_act_t = torch.from_numpy(ch_act_np).to(device).unsqueeze(0).expand(K, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cond = model.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(ce_r), dtype=torch.float32, device=device),
                    torch.full((K,), float(ckn_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(cs_r), dtype=torch.float32, device=device),
                    torch.full((K,), float(st_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(t_val), dtype=torch.float32, device=device),
                    torch.full((K,), float(pr_r), dtype=torch.float32, device=device),
                )
                pred_sq, fg_t = model.predict_from_graph_tokens(
                    H, mb["a_valid"], g_mol, adj, atom_elem,
                    mb["m_ret"], mb["frag_feat"], mb["f_valid"], cond, ch_act_t,
                )
            pred_np = pred_sq.float().cpu().numpy()
            fg_np = fg_t.cpu().numpy()

            for si, sp in grp:
                p_mask = pk_si == si
                if not p_mask.any():
                    continue
                obs_mz_s = pk_mz[p_mask]
                obs_it_s = pk_it[p_mask]
                prec = float(sp[2])
                for ci, oi in enumerate(v_ix):
                    fn = sub[ci]["n_frags"]
                    if fn == 0:
                        continue
                    pa, hi, er, c75, ent, bl75, ei, ep = _align_one_cand_spec(
                        obs_mz_s, obs_it_s, prec,
                        sub[ci]["frag_mass"], fg_np[ci, :fn, :], pred_np[ci, :fn, :], ch_offs,
                    )
                    p_at_all[oi, p_mask] = pa
                    hit_all[oi, p_mask] = hi
                    err_all[oi, p_mask] = er
                    c75_all[oi] += c75
                    bl75_all[oi] += bl75
                    ent_all[oi] += ent
                    eint_all[oi] += ei
                    epk_all[oi] += ep
                    n_used[oi] += 1.0

        denom = np.maximum(n_used, 1.0)
        c75_all /= denom
        bl75_all /= denom
        ent_all /= denom
        eint_all /= denom
        epk_all /= denom

        out[mid] = dict(
            pk_si=pk_si, pk_mz=pk_mz, pk_it=pk_it, pk_prec=pk_prec, pk_cp=pk_cp, P=P,
            p_at=p_at_all, hit=hit_all, err=err_all,
            c75=c75_all, bl75=bl75_all, ent=ent_all, eint=eint_all, epk=epk_all, nat=nat_all,
        )
    return out


def build_regioslate_tensors(
    item: dict,
    a12: dict[str, Any],
    a14: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Assemble exact (align_feat [K,P,22], cand_feat [K,18], anchor_z [K,2], pk_*, pk_best_expl [P,2])."""
    K = len(item["smis"])
    P = int(a12["P"])
    if P == 0:
        P = 1
        pk_mz = np.zeros(1, dtype=np.float32)
        pk_it = np.zeros(1, dtype=np.float32)
        pk_valid = np.zeros(1, dtype=bool)
        align = np.zeros((K, 1, 22), dtype=np.float16)
        pk_best = np.zeros((1, 2), dtype=np.float16)
    else:
        pk_mz = a12["pk_mz"].astype(np.float32)
        pk_it_raw = a12["pk_it"].astype(np.float32)
        pk_sqrt_it = np.sqrt(np.clip(pk_it_raw, 0.0, 1.0))
        pk_prec = a12["pk_prec"].astype(np.float32)
        pk_cp = a12["pk_cp"].astype(np.float32)
        pk_valid = np.ones(P, dtype=bool)

        # Observed peak features (6): broadcast (K, P, 6)
        obs6 = np.stack([
            pk_mz / 1000.0,
            pk_sqrt_it,
            np.maximum(0.0, pk_prec - pk_mz) / 1000.0,
            pk_cp[:, 0],
            pk_cp[:, 1],
            pk_cp[:, 2],
        ], axis=-1)  # (P, 6)
        obs6_k = np.broadcast_to(obs6[None, :, :], (K, P, 6))

        # V12 peak alignment (6)
        p12 = a12["p_at"]
        sq12 = np.sqrt(np.clip(p12, 0.0, 1.0))
        lp12 = np.log1p(20.0 * p12) / 3.0
        mx12 = sq12.max(axis=0, keepdims=True)
        mn12 = sq12.mean(axis=0, keepdims=True)
        f12 = np.stack([
            sq12,
            lp12,
            a12["hit"],
            a12["err"],
            sq12 / (mx12 + 1e-4),
            sq12 - mn12,
        ], axis=-1)  # (K, P, 6)

        # V14 peak alignment (6)
        p14 = a14["p_at"]
        sq14 = np.sqrt(np.clip(p14, 0.0, 1.0))
        lp14 = np.log1p(20.0 * p14) / 3.0
        mx14 = sq14.max(axis=0, keepdims=True)
        mn14 = sq14.mean(axis=0, keepdims=True)
        f14 = np.stack([
            sq14,
            lp14,
            a14["hit"],
            a14["err"],
            sq14 / (mx14 + 1e-4),
            sq14 - mn14,
        ], axis=-1)  # (K, P, 6)

        # Cross-model differential & unexplained features (4)
        obs_sq_k = np.broadcast_to(pk_sqrt_it[None, :], (K, P))
        xmod = np.stack([
            lp14 - lp12,
            np.minimum(lp12, lp14),
            obs_sq_k * (1.0 - a12["hit"]),
            obs_sq_k * (1.0 - a14["hit"]),
        ], axis=-1)  # (K, P, 4)

        align = np.concatenate([obs6_k, f12, f14, xmod], axis=-1).astype(np.float16)
        pk_it = pk_sqrt_it
        # Smooth peak-level best explanation across slate for absent head
        b12 = np.clip(np.maximum(a12["hit"].max(axis=0) * 0.5, sq12.max(axis=0) * 2.0), 0.0, 1.0)
        b14 = np.clip(np.maximum(a14["hit"].max(axis=0) * 0.5, sq14.max(axis=0) * 2.0), 0.0, 1.0)
        pk_best = np.stack([b12, b14], axis=-1).astype(np.float16)

    # Candidate summary features (18): ZERO in_train / pop / v66 / base_rank!
    z12c = _z_vec(a12["c75"])
    z12b = _z_vec(a12["bl75"])
    z14c = _z_vec(a14["c75"])
    z14b = _z_vec(a14["bl75"])

    q_nm = float(item.get("q_nm", np.nan))
    masses = np.asarray(item.get("masses", np.zeros(K)), dtype=np.float64)
    if np.isfinite(q_nm) and q_nm > 1.0:
        ppm = np.abs(masses - q_nm) / q_nm * 1e6
        log_ppm = np.clip(np.log1p(np.clip(ppm, 0.0, 200.0)) / 3.0, 0.0, 2.0).astype(np.float32)
    else:
        log_ppm = np.zeros(K, dtype=np.float32)

    fms = item.get("fms", [""] * K)
    mode_f = Counter(fms).most_common(1)[0][0] if fms else ""
    is_mode_f = np.array([1.0 if f == mode_f else 0.0 for f in fms], dtype=np.float32)
    nat_s = np.clip(a14["nat"] / 50.0, 0.0, 2.0).astype(np.float32)

    cand_feat = np.stack([
        a12["c75"], a12["bl75"], z12c, z12b, a12["ent"],
        a14["c75"], a14["bl75"], z14c, z14b, a14["ent"],
        a12["eint"], a14["eint"], a12["epk"], a14["epk"],
        log_ppm, is_mode_f, nat_s, z14b - z12c,
    ], axis=-1).astype(np.float16)  # (K, 18)

    anchor_z = np.stack([z12c, z14b], axis=-1).astype(np.float32)  # (K, 2)
    return dict(
        mid=str(item["mid"]),
        align_feat=align,
        cand_feat=cand_feat,
        anchor_z=anchor_z,
        pk_mz=pk_mz,
        pk_int=pk_it,
        pk_valid=pk_valid,
        pk_best_expl=pk_best,
        labels=np.asarray(item["labels"], dtype=np.int64),
        v12_c75=a12["c75"].astype(np.float32),
        v14_bl75=a14["bl75"].astype(np.float32),
    )
