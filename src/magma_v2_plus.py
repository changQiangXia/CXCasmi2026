#!/usr/bin/env python3
"""MAGMa-v2+ Pure-Physics In-Silico Bond-Cleavage Engine with Candidate-List TF-IDF Specificity.

Extends `magma_v2_kit.py` (0 learned parameters, 100% deterministic, strictly Zero-NIST):
  1. Raises atom cap from 96 -> 128 heavy atoms (Python int bitmask is natively arbitrary-precision).
  2. Adds adduct-specific fragment ion shifts for `[M+CH2O2-H]-` (formate, 31 test spectra!),
     `[M+C2H4O2-H]-` (acetate), `[M+K]+`, and `[M+Cl]-` in addition to `[M+H]+`, `[M-H]-`, `[M+Na]+`.
  3. Widens diagnostic peak retention from 30 -> 60 peaks (intensity floor 0.002) to match high-density
     timsTOF spectra (`test.parquet` median 230 peaks).
  4. Adds Candidate-List Differential TF-IDF Peak Specificity (`score_group_magma_v2_plus`):
       IDF(p) = log(1 + K / count_explained(p))
     computed strictly over the K unlabeled candidates of the same query molecule (zero leakage!),
     upweighting isomer-discriminating diagnostic peaks over ubiquitous shared-scaffold peaks.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

PT = Chem.GetPeriodicTable()
M_H = 1.00782503223
M_E = 0.000548579909
M_NA = 22.9897692820
M_K = 38.9637064864
M_CL = 34.968852682
M_FA_MINUS_H = 44.997654276  # HCOO- neutral mass (46.005479 - H)
M_AC_MINUS_H = 59.013304340  # CH3COO-
M_H2O = 18.010564684
M_CO = 27.994914620
M_CO2 = 43.989829240
M_NH3 = 17.026549101

ADDUCT_NEUTRAL_SHIFTS = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+Ac-H]-": 59.013851,
}


def estimate_query_neutral_mass(prec_mz: float, adduct: str) -> float:
    """Estimate neutral mass strictly from query spectrum's (precursor_mz, adduct)."""
    a = str(adduct).strip()
    if a in ADDUCT_NEUTRAL_SHIFTS:
        return float(prec_mz) - ADDUCT_NEUTRAL_SHIFTS[a]
    if a.startswith("[2M"):
        sh = 22.989218 if "Na" in a else (1.007276 if "+" in a else -1.007276)
        return (float(prec_mz) - sh) / 2.0
    return float(prec_mz) - (1.007276 if a.endswith("+") else -1.007276)


def bond_cleavage_cost(bond: Chem.Bond) -> float:
    """Chemically grounded BDE-like cleavage cost (lower = more labile in CID MS/MS)."""
    if bond.GetIsAromatic():
        return 3.4
    bt = bond.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.8
    if bt >= 1.5:
        return 3.0
    a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    in_ring = bond.IsInRing()
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16, 17, 35, 53}:
            return 0.9 if not in_ring else 1.4
        if not in_ring:
            for a in (a1, a2):
                if a.GetAtomicNum() == 6:
                    o_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8)
                    has_dbl_o = any(
                        b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8
                        for b2 in a.GetBonds()
                    )
                    if has_dbl_o or o_cnt >= 2:
                        return 0.85
            return 1.15
        return 1.55
    if not in_ring:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.45
        return 1.85
    return 2.25


def enumerate_cleavage_v2_plus(
    smiles: str,
    *,
    max_atoms: int = 128,
    max_ring_bonds: int = 36,
    max_frags_out: int = 0,
) -> dict[str, Any] | None:
    """Enumerate 1-bond, 2-bond (bridge & ring), 3-bond (labile bridge x ring), and
    composition-gated small neutral losses (-H2O, -CO, -CO2, -NH3) up to `max_atoms=128`.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    n_rings = int(mol.GetRingInfo().NumRings())
    if n <= 1 or n > max_atoms:
        return {
            "mass": np.zeros(0, dtype=np.float64),
            "cost": np.zeros(0, dtype=np.float32),
            "depth": np.zeros(0, dtype=np.uint8),
            "n_atoms": n,
            "n_rings": n_rings,
            "tot_mass": float(rdMolDescriptors.CalcExactMolWt(mol)),
        }

    atom_mass = np.empty(n, dtype=np.float64)
    atom_z = np.empty(n, dtype=np.int32)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        atom_z[i] = z
        atom_mass[i] = PT.GetMostCommonIsotopeMass(z) + a.GetTotalNumHs() * M_H
    tot_mass = float(atom_mass.sum())

    bonds = []
    adj = [0] * n
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        c = bond_cleavage_cost(b)
        bonds.append((u, v, c, b.IsInRing()))
        adj[u] |= (1 << v)
        adj[v] |= (1 << u)

    all_mask = (1 << n) - 1
    o_mask = n_mask = 0
    for i in range(n):
        if atom_z[i] == 8:
            o_mask |= (1 << i)
        elif atom_z[i] == 7:
            n_mask |= (1 << i)

    n_chunks = (n + 7) // 8
    chunk_lut = []
    for ch in range(n_chunks):
        lut = [0.0] * 256
        base = ch * 8
        lim = min(8, n - base)
        for mask in range(1, 1 << lim):
            lsb = mask & -mask
            bit = lsb.bit_length() - 1
            lut[mask] = lut[mask ^ lsb] + atom_mass[base + bit]
        chunk_lut.append(lut)

    def mask_mass(mask: int) -> float:
        s = 0.0
        for ch in range(n_chunks):
            b = (mask >> (ch * 8)) & 0xFF
            if b:
                s += chunk_lut[ch][b]
        return s

    def mask_flags(mask: int) -> int:
        om = mask & o_mask
        return (1 if om else 0) | (2 if (om & (om - 1)) else 0) | (4 if (mask & n_mask) else 0)

    def bfs_component(start: int, adj_cur: list[int]) -> int:
        vis = 1 << start
        front = vis
        while front:
            nxt = 0
            f = front
            while f:
                lsb = f & -f
                u = lsb.bit_length() - 1
                nxt |= adj_cur[u]
                f ^= lsb
            front = nxt & ~vis
            vis |= front
        return vis

    best_frags: dict[int, tuple[float, float, int, int]] = {}

    def record(mask: int, cost: float, depth: int):
        if mask == 0 or mask == all_mask:
            return
        m = mask_mass(mask)
        if m < 40.0 or m > tot_mass - 12.0:
            return
        q = int(round(m * 5000.0))
        prev = best_frags.get(q)
        if prev is None or cost < prev[1]:
            best_frags[q] = (m, cost, mask_flags(mask), depth)

    bridges = [(u, v, c) for (u, v, c, ir) in bonds if not ir]
    ring_bonds = [(u, v, c) for (u, v, c, ir) in bonds if ir]

    bridge_masks = []
    for u, v, c in bridges:
        adj[u] ^= (1 << v)
        adj[v] ^= (1 << u)
        m1 = bfs_component(u, adj)
        m2 = all_mask ^ m1
        adj[u] ^= (1 << v)
        adj[v] ^= (1 << u)
        record(m1, c, 1)
        record(m2, c, 1)
        bridge_masks.append((m1, m2, c))

    nb = len(bridge_masks)
    for i in range(nb):
        a1, a2, c1 = bridge_masks[i]
        for j in range(i + 1, nb):
            b1, b2, c2 = bridge_masks[j]
            cc = c1 + c2
            for x in (a1 & b1, a1 & b2, a2 & b1, a2 & b2):
                if x and x != a1 and x != a2 and x != b1 and x != b2:
                    record(x, cc, 2)
                    record(all_mask ^ x, cc, 2)

    ring_bonds.sort(key=lambda t: t[2])
    ring_bonds = ring_bonds[:max_ring_bonds]
    ring_adj_nodes = defaultdict(list)
    for idx, (u, v, c) in enumerate(ring_bonds):
        ring_adj_nodes[u].append(idx)
        ring_adj_nodes[v].append(idx)
    visited_rb = [False] * len(ring_bonds)
    rb_groups = []
    for idx in range(len(ring_bonds)):
        if visited_rb[idx]:
            continue
        grp = []
        q = [idx]
        visited_rb[idx] = True
        while q:
            cur = q.pop()
            grp.append(cur)
            u, v, _ = ring_bonds[cur]
            for nb_i in ring_adj_nodes[u] + ring_adj_nodes[v]:
                if not visited_rb[nb_i]:
                    visited_rb[nb_i] = True
                    q.append(nb_i)
        if len(grp) >= 2:
            rb_groups.append(grp)

    ring_cut_masks = []
    for grp in rb_groups:
        ng = len(grp)
        for a in range(ng):
            u1, v1, c1 = ring_bonds[grp[a]]
            adj[u1] ^= (1 << v1)
            adj[v1] ^= (1 << u1)
            for b in range(a + 1, ng):
                u2, v2, c2 = ring_bonds[grp[b]]
                adj[u2] ^= (1 << v2)
                adj[v2] ^= (1 << u2)
                m1 = bfs_component(u1, adj)
                if m1 != all_mask:
                    m2 = all_mask ^ m1
                    cc = c1 + c2
                    record(m1, cc, 2)
                    record(m2, cc, 2)
                    if cc <= 4.6:
                        ring_cut_masks.append((m1, m2, cc))
                adj[u2] ^= (1 << v2)
                adj[v2] ^= (1 << u2)
            adj[u1] ^= (1 << v1)
            adj[v1] ^= (1 << u1)

    if ring_cut_masks and bridge_masks:
        labile_b = [(a1, a2, c) for (a1, a2, c) in bridge_masks if c <= 1.55][:12]
        seen_rc = {}
        for r1, r2, rc in ring_cut_masks:
            key = r1 if r1 < r2 else r2
            if key not in seen_rc or rc < seen_rc[key][2]:
                seen_rc[key] = (r1, r2, rc)
        top_rc = sorted(seen_rc.values(), key=lambda t: t[2])[:40]
        for a1, a2, cb in labile_b:
            for r1, r2, cr in top_rc:
                cc = cb + cr + 0.35
                for x in (a1 & r1, a1 & r2, a2 & r1, a2 & r2):
                    if x and x != a1 and x != a2 and x != r1 and x != r2:
                        record(x, cc, 3)

    base_list = list(best_frags.values())
    base_list.append((tot_mass, 0.0, mask_flags(all_mask), 0))
    for m, c, fl, _ in base_list:
        if c > 2.6:
            continue
        if fl & 1:
            for nl_m, nl_c in ((M_H2O, 1.0), (M_CO, 1.5)):
                m2 = m - nl_m
                if m2 >= 40.0:
                    q = int(round(m2 * 5000.0))
                    prev = best_frags.get(q)
                    nc = c + nl_c
                    if prev is None or nc < prev[1]:
                        best_frags[q] = (m2, nc, fl, 4)
        if fl & 2:
            m2 = m - M_CO2
            if m2 >= 40.0:
                q = int(round(m2 * 5000.0))
                prev = best_frags.get(q)
                nc = c + 1.3
                if prev is None or nc < prev[1]:
                    best_frags[q] = (m2, nc, fl, 4)
        if fl & 4:
            m2 = m - M_NH3
            if m2 >= 40.0:
                q = int(round(m2 * 5000.0))
                prev = best_frags.get(q)
                nc = c + 1.1
                if prev is None or nc < prev[1]:
                    best_frags[q] = (m2, nc, fl, 4)

    vals = list(best_frags.values())
    if max_frags_out > 0 and len(vals) > max_frags_out:
        vals.sort(key=lambda t: t[1])
        vals = vals[:max_frags_out]
    vals.sort(key=lambda t: t[0])

    return {
        "mass": np.array([v[0] for v in vals], dtype=np.float64),
        "cost": np.array([v[1] for v in vals], dtype=np.float32),
        "depth": np.array([v[3] for v in vals], dtype=np.uint8),
        "n_atoms": n,
        "n_rings": n_rings,
        "tot_mass": tot_mass,
    }


def _adduct_shifts(pol: int, adduct: str) -> list[tuple[float, float]]:
    a = str(adduct).strip()
    if pol >= 0:
        shifts = [(M_H - M_E, 0.0), (-M_H - M_E, 0.25), (-M_E, 0.45), (2 * M_H - M_E, 0.65), (-2 * M_H - M_E, 0.70)]
        if "Na" in a:
            shifts.append((M_NA - M_E, 0.20))
        if "K" in a:
            shifts.append((M_K - M_E, 0.25))
    else:
        shifts = [(-M_H + M_E, 0.0), (+M_E, 0.45), (-2 * M_H + M_E, 0.55), (M_H + M_E, 0.65), (-3 * M_H + M_E, 0.75)]
        if "CH2O2" in a or "FA" in a or "HCOO" in a:
            # Formate adduct loses HCOOH readily -> [frag-H]- (already covered) OR retains HCOO- on some fragments
            shifts.append((M_FA_MINUS_H + M_E, 0.35))
        if "C2H4O2" in a or "Ac" in a:
            shifts.append((M_AC_MINUS_H + M_E, 0.35))
        if "Cl" in a:
            shifts.append((M_CL + M_E, 0.30))
    return shifts


def _match_peaks_for_cand(
    pm: np.ndarray,
    tols: np.ndarray,
    shifts: list[tuple[float, float]],
    frag_info: dict[str, Any] | None,
    inv_2sig2: float,
) -> tuple[np.ndarray, int]:
    """Return `(best_val[P], n_frags)` for one candidate against cleaned spectrum peaks `pm`."""
    P = len(pm)
    best_val = np.zeros(P, dtype=np.float64)
    if frag_info is None or len(frag_info["mass"]) == 0 or P == 0:
        return best_val, 0
    f_mass = frag_info["mass"]
    f_cost = frag_info["cost"]
    for sh, sh_pen in shifts:
        targets = pm - sh
        lo = np.searchsorted(f_mass, targets - tols, side="left")
        hi = np.searchsorted(f_mass, targets + tols, side="right")
        for idx in np.where(hi > lo)[0]:
            sl = slice(lo[idx], hi[idx])
            errs_ppm = 1e6 * np.abs(f_mass[sl] - targets[idx]) / max(float(pm[idx]), 150.0)
            vals = np.exp(-0.35 * (f_cost[sl] + sh_pen)) * np.exp(inv_2sig2 * errs_ppm * errs_ppm)
            v = float(vals.max())
            if v > best_val[idx]:
                best_val[idx] = v
    return best_val, len(f_mass)


def score_group_magma_v2_plus(
    spectra: list[tuple[np.ndarray, np.ndarray, float, int, str]],
    cand_frags: list[dict[str, Any] | None],
    *,
    max_peaks: int = 60,
    min_int: float = 0.002,
    ppm_sigma: float = 10.0,
    density_pen: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Score K candidates jointly against all query spectra of one molecule.

    Returns `(cal_scores[K], tfidf_scores[K])`:
      - `cal_scores`: exact per-candidate MAGMa-v2+ calibrated score averaged over valid spectra
      - `tfidf_scores`: candidate-list IDF-weighted differential score (upweights peaks explained
        by ONLY a few isomers in the K-candidate window; strictly zero label leakage!)
    """
    K = len(cand_frags)
    cal_sum = np.zeros(K, dtype=np.float64)
    tfidf_sum = np.zeros(K, dtype=np.float64)
    n_valid_spec = 0
    inv_2sig2 = -0.5 / (ppm_sigma * ppm_sigma)

    for mzs, ints, prec_mz, pol, adduct in spectra:
        mzs = np.asarray(mzs, dtype=np.float64)
        ints = np.asarray(ints, dtype=np.float64)
        if len(mzs) == 0:
            continue
        q_nm = estimate_query_neutral_mass(prec_mz, adduct)
        intact_ion = q_nm + (M_H - M_E if pol >= 0 else -M_H + M_E)
        # For formate/acetate adducts, also exclude intact [M-H]- de-adducted ion (zero candidate MW leakage!)
        mask = (mzs >= 55.0) & (mzs < prec_mz - 1.5) & (np.abs(mzs - intact_ion) > 1.5) & (ints > min_int)
        if not np.any(mask):
            continue
        pm, pi = mzs[mask], ints[mask]
        if len(pm) > max_peaks:
            top = np.argsort(-pi)[:max_peaks]
            pm, pi = pm[top], pi[top]

        pw = np.sqrt(pi) * np.sqrt(np.clip(pm / max(prec_mz, 100.0), 0.05, 1.0))
        w_sum = float(pw.sum())
        if w_sum <= 1e-12:
            continue

        tols = np.maximum(0.008, pm * 18e-6)
        shifts = _adduct_shifts(pol, adduct)

        mat = np.zeros((K, len(pm)), dtype=np.float64)
        n_frags = np.zeros(K, dtype=np.float64)
        for ci, finfo in enumerate(cand_frags):
            bv, nf = _match_peaks_for_cand(pm, tols, shifts, finfo, inv_2sig2)
            mat[ci] = bv
            n_frags[ci] = float(nf)

        # Standard calibrated MAGMa-v2+ score
        raw = (mat @ pw) / w_sum
        dens = n_frags / max(prec_mz - 55.0, 100.0)
        cal = raw - density_pen * np.log1p(dens)

        # Candidate-list Differential TF-IDF Peak Specificity (zero label leakage!)
        # Peaks explained by only a few of the K candidates get high IDF weight!
        exp_cnt = (mat > 0.05).sum(axis=0).astype(np.float64)
        idf = np.log1p(float(K) / np.maximum(exp_cnt, 1.0))
        pw_idf = pw * idf
        w_idf_sum = float(pw_idf.sum())
        raw_idf = (mat @ pw_idf) / max(w_idf_sum, 1e-12)
        cal_idf = raw_idf - density_pen * np.log1p(dens)

        cal_sum += cal
        tfidf_sum += cal_idf
        n_valid_spec += 1

    if n_valid_spec == 0:
        return np.zeros(K, dtype=np.float64), np.zeros(K, dtype=np.float64)
    return cal_sum / float(n_valid_spec), tfidf_sum / float(n_valid_spec)
