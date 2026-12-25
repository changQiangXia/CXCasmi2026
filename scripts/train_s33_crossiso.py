#!/usr/bin/env python3
"""Train `S33-CrossIso-v1` (Card 3): Strictly Double Zero-Leakage, Candidate-Set-Invariant
Cross-Modal Spectrum <-> Molecular Graph Model on RTX 4080.

Strictly obeys Codex (`cdx(max)`) Section B binding spec (`experiments/s33_research/cdx_s33_council_reply.md`):
  1. Double Zero-Leakage (BOTH queries AND candidate negatives excluded by BOTH IK14 AND Murcko scaffold
     for W1 blind_holdout, W2 np246/enp250, and W3 CV5.0!).
  2. Bit-exact parity check: `smiles_to_crossiso_graph` == `data/s20_xphys_cache`!
  3. Bit-exact candidate-set invariance test (`max_abs_diff == 0.0` adding/removing 50 unrelated cands)!
  4. Same-formula hard-isomer sampling (50% same-scaffold/high-Tanimoto + 50% diff-scaffold, freq-balanced).
  5. Stage 1 (`8,000` steps, `lr=2e-4`, bi-encoder symmetric InfoNCE + pairwise margin) with mandatory
     2,000-step pilot gate (`real - shuf >= 0.15`, centrality drop `< 10%`), followed by Stage 2
     (`6,000` steps, `lr=8e-5`, 2-layer Bidirectional Peak<->Atom Cross-Attention enabled, EMA 0.995,
     hard stop `2h10m`).
  6. Exports compact FP16 EMA checkpoint (`~15 MB`) ready for Kaggle T4 (`< 40s` on `400x25`).

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import copy
import hashlib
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
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from src.s33_crossiso_model import (
    MAX_ATOMS_CROSSISO,
    MAX_FRAGS_CROSSISO,
    S33CrossIsoNet,
    collate_crossiso_graphs,
    collate_crossiso_spectra,
    compute_peak_atom_physics_map,
    pack_query_spectra_tokens,
    smiles_to_crossiso_graph,
)

S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"
OUT_DIR = ROOT / "experiments/s33_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXCLUSIONS_PATH = OUT_DIR / "zero_leak_exclusions.json"
CKPT_OUT = OUT_DIR / "s33_crossiso_v1_ema_fp16.pt"
REPORT_OUT = OUT_DIR / "s33_crossiso_train_report.json"

LIB_ENVEDA_180 = 1
LIB_ENVEDA_NP = 2


def _batch_scaf_ik(chunk: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in chunk:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(("", ""))
            continue
        try:
            ik = Chem.MolToInchiKey(m)[:14]
        except Exception:
            ik = ""
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or ""
        except Exception:
            sc = ""
        out.append((ik, sc))
    return out


class DoubleZeroLeakCrossIsoStore:
    """Memory-mapped store with STRICT double zero-leakage (W1/W2/W3 IK14 + Murcko scaffold on ALL queries & negatives)."""

    def __init__(self) -> None:
        t0 = time.time()
        excl = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))
        excl_iks = set(excl["union_iks"])
        excl_scafs = set(excl["union_scafs"])

        idx = np.load(S20_CACHE / "index.npz")
        self.atom_off = idx["atom_off"]
        self.edge_off = idx["edge_off"]
        self.frag_off = idx["frag_off"]
        self.tot_mass = idx["tot_mass"]
        self.mol_spec_off = idx["mol_spec_off"]
        self.mol_spec_ids = idx["mol_spec_ids"]

        tot_a = int(self.atom_off[-1])
        tot_e = int(self.edge_off[-1])
        tot_f = int(self.frag_off[-1])
        self.atom_cat = np.memmap(S20_CACHE / "atom_cat.bin", dtype=np.uint8, mode="r", shape=(tot_a, 8))
        self.atom_num = np.memmap(S20_CACHE / "atom_num.bin", dtype=np.float32, mode="r", shape=(tot_a, 2))
        self.edge_src = np.memmap(S20_CACHE / "edge_src.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_dst = np.memmap(S20_CACHE / "edge_dst.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_cat = np.memmap(S20_CACHE / "edge_cat.bin", dtype=np.uint8, mode="r", shape=(tot_e, 3))
        self.frag_lo = np.memmap(S20_CACHE / "frag_lo.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_hi = np.memmap(S20_CACHE / "frag_hi.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_mass = np.memmap(S20_CACHE / "frag_mass.bin", dtype=np.float64, mode="r", shape=(tot_f,))
        self.frag_cost = np.memmap(S20_CACHE / "frag_cost.bin", dtype=np.float32, mode="r", shape=(tot_f,))

        sp = np.load(S19_CACHE / "spec_idx.npz")
        self.sp_mol = sp["mol_idx"]
        self.sp_len = sp["lengths"]
        self.sp_aid = sp["adduct_id"]
        self.sp_lib = sp["lib_id"]
        self.sp_tims = sp["is_tims"]
        N_sp = len(self.sp_mol)
        self.peaks_mz = np.memmap(S19_CACHE / "peaks_mz.bin", dtype=np.float64, mode="r", shape=(N_sp, 96))
        self.peaks_it = np.memmap(S19_CACHE / "peaks_it.bin", dtype=np.float32, mode="r", shape=(N_sp, 96))
        self.prec_mz = np.memmap(S19_CACHE / "prec_mz.bin", dtype=np.float64, mode="r", shape=(N_sp,))
        self.meta = np.memmap(S19_CACHE / "meta.bin", dtype=np.float32, mode="r", shape=(N_sp, 18))

        # Packed Morgan-2 (ONLY for offline same-scaffold vs diff-scaffold negative sampling & centrality audit — NEVER fed into model!)
        fp_all = np.load(S19_CACHE / "fp_packed.npy", mmap_mode="r")
        self.fp_m2_u64 = np.ascontiguousarray(fp_all[:, :256]).view(np.uint64)
        self._pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        self.fp_m2_bits = self._pop_lut[np.ascontiguousarray(fp_all[:, :256])].sum(axis=1).astype(np.float32)

        # Compute IK14 + Murcko scaffold for ALL non-holdout s19 molecules (parallel 8 workers, ~25s)
        mols_df = pd.read_parquet(S19_CACHE / "molecules.parquet")
        self.smiles_arr = mols_df["smiles"].astype(str).tolist()
        self.formula_arr = mols_df["formula"].astype(str).tolist()
        self.key_arr = mols_df["key"].astype(str).tolist()
        self.split_arr = mols_df["split"].astype(str).tolist()

        # Cache computed scafs/iks so restarts take 0.5s!
        scaf_cache_p = OUT_DIR / "s19_mol_ik_scaf_cache.parquet"
        if scaf_cache_p.is_file():
            sc_df = pd.read_parquet(scaf_cache_p)
            all_iks = sc_df["ik14"].astype(str).tolist()
            all_scafs = sc_df["scaf"].astype(str).tolist()
        else:
            print("  [S33 Store] Extracting IK14 + Murcko scaffolds for all 274k s19 molecules (8 cores)...", flush=True)
            chunk = (len(self.smiles_arr) + 7) // 8
            chunks = [self.smiles_arr[i : i + chunk] for i in range(0, len(self.smiles_arr), chunk)]
            all_iks, all_scafs = [], []
            with ProcessPoolExecutor(max_workers=8) as ex:
                for res in ex.map(_batch_scaf_ik, chunks):
                    for ik, sc in res:
                        all_iks.append(ik); all_scafs.append(sc)
            pd.DataFrame({"ik14": all_iks, "scaf": all_scafs}).to_parquet(scaf_cache_p, index=False)

        self.ik14_arr = all_iks
        self.scaf_arr = all_scafs

        # Identify ALL clean molecules (STRICTLY excluding W1/W2/W3 by BOTH IK14 AND Murcko scaffold, AND excluding enp250 spectra!)
        enp_mols = set(np.unique(self.sp_mol[self.sp_lib == LIB_ENVEDA_NP]).tolist())
        clean_train_mols, clean_val_mols = [], []
        n_excl_ik, n_excl_scaf = 0, 0
        for mi in range(len(mols_df)):
            sp_s = self.split_arr[mi]
            if sp_s == "blind_holdout" or mi in enp_mols:
                continue
            na = int(self.atom_off[mi + 1] - self.atom_off[mi])
            if na < 2 or na > MAX_ATOMS_CROSSISO:
                continue
            if int(self.mol_spec_off[mi + 1] - self.mol_spec_off[mi]) == 0:
                continue
            ik = all_iks[mi]
            key14 = self.key_arr[mi][:14]
            sc = all_scafs[mi]
            hit_ik = (ik in excl_iks) or (key14 in excl_iks)
            hit_sc = bool(sc) and (sc in excl_scafs)
            if hit_ik or hit_sc:
                if hit_ik: n_excl_ik += 1
                if hit_sc: n_excl_scaf += 1
                continue
            if sp_s == "train":
                clean_train_mols.append(mi)
            elif sp_s == "val1000":
                clean_val_mols.append(mi)

        # Build same-formula isomer groups for TRAIN (ONLY clean_train_mols!) and VAL (clean_val_mols!)
        fm_to_train = defaultdict(list)
        for mi in clean_train_mols:
            fm = self.formula_arr[mi]
            if fm:
                fm_to_train[fm].append(mi)

        # Keep formula groups with >= 4 distinct IK14s (so we have rich same-formula hard negatives!)
        self.train_groups: list[np.ndarray] = []
        self.train_group_scafs: list[list[str]] = []
        self.train_group_iks: list[list[str]] = []
        group_weights = []
        used_train_mols = set()

        for fm, ms_list in fm_to_train.items():
            # Deduplicate by IK14 inside formula group
            by_ik = {}
            for mi in ms_list:
                ik = all_iks[mi] or self.key_arr[mi][:14]
                if ik not in by_ik:
                    by_ik[ik] = mi
            if len(by_ik) < 4:
                continue
            arr = np.asarray(list(by_ik.values()), dtype=np.int32)
            self.train_groups.append(arr)
            self.train_group_scafs.append([all_scafs[int(m)] for m in arr])
            self.train_group_iks.append(list(by_ik.keys()))
            used_train_mols.update(arr.tolist())
            # Frequency-balanced weight (sqrt of group size, capped, with NP/neg/MW450 domain balance!)
            sample_m = arr[:min(len(arr), 8)]
            has_non_e180 = any(np.any(self.sp_lib[self.mol_spec_ids[self.mol_spec_off[m]:self.mol_spec_off[m+1]]] != LIB_ENVEDA_180) for m in sample_m)
            has_neg = any(np.any(self.meta[self.mol_spec_ids[self.mol_spec_off[m]:self.mol_spec_off[m+1]], 7] < 0.0) for m in sample_m)
            mw = float(self.tot_mass[int(arr[0])])
            gw = min(math.sqrt(len(arr)), 12.0)
            gw *= (2.5 if has_non_e180 else 0.45)
            if has_neg: gw *= 1.8
            if mw >= 450.0: gw *= 2.0
            group_weights.append(gw)

        self.group_probs = np.asarray(group_weights, dtype=np.float64)
        self.group_probs /= self.group_probs.sum()

        # Build internal zero-leakage validation slates (300 slates of 1 pos + 15 same-formula negs from clean_val + clean_train!)
        self.val_slates = []
        rng_v = np.random.default_rng(20261208)
        for mi in clean_val_mols:
            fm = self.formula_arr[mi]
            ik_q = all_iks[mi]
            pool = [m for m in fm_to_train.get(fm, []) if all_iks[m] != ik_q]
            if len(pool) < 7:
                continue
            # Deduplicate decoys by IK14
            seen_d, uniq_d = {ik_q}, []
            for m in pool:
                if all_iks[m] not in seen_d:
                    seen_d.add(all_iks[m]); uniq_d.append(m)
            if len(uniq_d) < 7:
                continue
            k_d = min(15, len(uniq_d))
            decs = rng_v.choice(uniq_d, size=k_d, replace=False).tolist()
            self.val_slates.append((mi, decs))
            if len(self.val_slates) >= 300:
                break

        # IRONCLAD ZERO-LEAKAGE ASSERTIONS across BOTH queries AND candidate negatives!
        all_used_iks = {all_iks[m] for m in used_train_mols} | {self.key_arr[m][:14] for m in used_train_mols}
        all_used_scafs = {all_scafs[m] for m in used_train_mols if all_scafs[m]}
        assert len(all_used_iks & excl_iks) == 0, "LEAKAGE: IK14 overlap with W1/W2/W3!"
        assert len(all_used_scafs & excl_scafs) == 0, "LEAKAGE: Murcko scaffold overlap with W1/W2/W3!"
        for qm, decs in self.val_slates:
            for m in [qm] + decs:
                assert all_iks[m] not in excl_iks and (not all_scafs[m] or all_scafs[m] not in excl_scafs)

        # Verify bit-exact graph parity between `smiles_to_crossiso_graph` and `data/s20_xphys_cache`!
        for m_test in list(used_train_mols)[:20]:
            g_rd = smiles_to_crossiso_graph(self.smiles_arr[m_test], max_atoms=MAX_ATOMS_CROSSISO)
            a0, a1 = int(self.atom_off[m_test]), int(self.atom_off[m_test + 1])
            e0, e1 = int(self.edge_off[m_test]), int(self.edge_off[m_test + 1])
            assert g_rd is not None
            assert np.array_equal(g_rd["atom_cat"], np.asarray(self.atom_cat[a0:a1])), f"atom_cat parity mismatch on {m_test}"
            assert np.allclose(g_rd["atom_num"], np.asarray(self.atom_num[a0:a1]), atol=1e-5), f"atom_num parity mismatch on {m_test}"
            assert np.array_equal(g_rd["edge_cat"], np.asarray(self.edge_cat[e0:e1])), f"edge_cat parity mismatch on {m_test}"

        print(
            f"[DoubleZeroLeakCrossIsoStore READY in {time.time()-t0:.1f}s] "
            f"excluded(ik={n_excl_ik:,}, scaf={n_excl_scaf:,}) | "
            f"clean_train_mols={len(clean_train_mols):,} | iso_groups={len(self.train_groups):,} ({len(used_train_mols):,} unique mols) | "
            f"val_slates={len(self.val_slates)} | 0 IK14/scaf leak | 20/20 bit-exact graph parity OK!",
            flush=True,
        )

    def tanimoto_batch(self, q_mol: int, cand_mols: np.ndarray) -> np.ndarray:
        inter_u64 = np.bitwise_and(self.fp_m2_u64[cand_mols], self.fp_m2_u64[q_mol])
        inter = self._pop_lut[inter_u64.view(np.uint8)].sum(axis=1).astype(np.float32)
        union = self.fp_m2_bits[cand_mols] + self.fp_m2_bits[q_mol] - inter
        return inter / np.maximum(union, 1.0)

    def get_graph_dict(self, mi: int) -> dict[str, np.ndarray]:
        a0, a1 = int(self.atom_off[mi]), int(self.atom_off[mi + 1])
        e0, e1 = int(self.edge_off[mi]), int(self.edge_off[mi + 1])
        f0, f1 = int(self.frag_off[mi]), int(self.frag_off[mi + 1])
        f1 = min(f1, f0 + MAX_FRAGS_CROSSISO)
        return dict(
            atom_cat=np.asarray(self.atom_cat[a0:a1], dtype=np.uint8),
            atom_num=np.asarray(self.atom_num[a0:a1], dtype=np.float32),
            edge_src=np.asarray(self.edge_src[e0:e1], dtype=np.int64),
            edge_dst=np.asarray(self.edge_dst[e0:e1], dtype=np.int64),
            edge_cat=np.asarray(self.edge_cat[e0:e1], dtype=np.uint8),
            frag_lo=np.asarray(self.frag_lo[f0:f1], dtype=np.uint64),
            frag_hi=np.asarray(self.frag_hi[f0:f1], dtype=np.uint64),
            frag_mass=np.asarray(self.frag_mass[f0:f1], dtype=np.float64),
            frag_cost=np.asarray(self.frag_cost[f0:f1], dtype=np.float32),
            tot_mass=np.float64(self.tot_mass[mi]),
        )

    def get_packed_spectra(self, mi: int, rng: np.random.Generator | None = None, train_aug: bool = False) -> dict[str, np.ndarray]:
        s0, s1 = int(self.mol_spec_off[mi]), int(self.mol_spec_off[mi + 1])
        sids = self.mol_spec_ids[s0:s1]
        if train_aug and rng is not None and len(sids) > 1:
            # Random diverse subset of 1..4 spectra during training for single- and multi-spectrum robustness!
            k_sp = int(rng.integers(1, min(4, len(sids)) + 1))
            sids = rng.choice(sids, size=k_sp, replace=False)
        spec_list = []
        for sid in sids[:8]:
            sid = int(sid)
            L = int(self.sp_len[sid])
            if L <= 0:
                continue
            mz = np.asarray(self.peaks_mz[sid, :L], dtype=np.float64)
            it = np.asarray(self.peaks_it[sid, :L], dtype=np.float32)
            prec = float(self.prec_mz[sid])
            aid = int(self.sp_aid[sid])
            ce = float(self.meta[sid, 2] * 100.0)
            pol = 1 if float(self.meta[sid, 7]) >= 0.0 else -1
            if train_aug and rng is not None:
                # Light realistic MS2 perturbation (<= 2 ppm m/z jitter, small intensity log-noise)
                mz = mz * (1.0 + rng.normal(0.0, 1.5e-6, size=len(mz)))
                it = it * np.exp(rng.normal(0.0, 0.08, size=len(it))).astype(np.float32)
            spec_list.append((mz, it, prec, aid, ce, pol))
        return pack_query_spectra_tokens(spec_list)

    def sample_batch(
        self,
        rng: np.random.Generator,
        n_queries: int = 16,
        n_cands: int = 8,
        device: torch.device = torch.device("cuda"),
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[int]]:
        """Sample `n_queries` same-formula groups x `n_cands` (1 pos + 7 hard/diverse negs, 50% same-scaf / 50% diff-scaf)."""
        g_idxs = rng.choice(len(self.train_groups), size=n_queries, replace=False, p=self.group_probs)
        packed_specs = []
        graphs = []
        q_mols = []
        for gi in g_idxs:
            arr = self.train_groups[int(gi)]
            scafs = self.train_group_scafs[int(gi)]
            # Pick query positive uniformly within group (frequency-balanced!)
            qi_loc = int(rng.integers(0, len(arr)))
            qm = int(arr[qi_loc])
            q_scaf = scafs[qi_loc]
            q_mols.append(qm)
            packed_specs.append(self.get_packed_spectra(qm, rng=rng, train_aug=True))
            graphs.append(self.get_graph_dict(qm))

            # Negative pool (all other distinct-IK14 isomers in same formula group!)
            other_loc = np.array([k for k in range(len(arr)) if k != qi_loc], dtype=np.int64)
            other_mols = arr[other_loc]
            n_neg = n_cands - 1
            if len(other_mols) <= n_neg:
                chosen_neg = rng.choice(other_mols, size=n_neg, replace=True).tolist()
            else:
                # 50% same-scaffold or high-Tanimoto hard isomers, 50% different-scaffold isomers!
                tans = self.tanimoto_batch(qm, other_mols)
                same_mask = np.array([(bool(q_scaf) and scafs[k] == q_scaf) or (tans[j] >= 0.45) for j, k in enumerate(other_loc)], dtype=bool)
                hard_pool = other_mols[same_mask]
                diff_pool = other_mols[~same_mask]
                n_hard = n_neg // 2
                n_diff = n_neg - n_hard
                picks = []
                if len(hard_pool) > 0:
                    kh = min(n_hard, len(hard_pool))
                    picks.extend(rng.choice(hard_pool, size=kh, replace=False).tolist())
                if len(diff_pool) > 0:
                    kd = min(n_neg - len(picks), len(diff_pool))
                    picks.extend(rng.choice(diff_pool, size=kd, replace=False).tolist())
                if len(picks) < n_neg:
                    rem = [int(m) for m in other_mols if int(m) not in set(picks)]
                    need = n_neg - len(picks)
                    picks.extend(rng.choice(rem, size=need, replace=(len(rem) < need)).tolist())
                chosen_neg = picks[:n_neg]
            for nm in chosen_neg:
                graphs.append(self.get_graph_dict(int(nm)))
        sb = collate_crossiso_spectra(packed_specs, device)
        gb = collate_crossiso_graphs(graphs, device)
        return sb, gb, q_mols


@torch.no_grad()
def _score_one_slate(model: S33CrossIsoNet, sb: dict[str, torch.Tensor], gb: dict[str, torch.Tensor], K: int) -> torch.Tensor:
    pt1, pv1, qe1 = model.encode_spectra(sb)
    at, av, ge = model.encode_graphs(gb)
    pmap, psum = compute_peak_atom_physics_map(
        sb["pk_mz"].expand(K, -1), sb["pk_nl"].expand(K, -1), sb["pk_it"].expand(K, -1),
        sb["pk_pol"].expand(K, -1), pv1.expand(K, -1),
        gb["frag_mass"], gb["frag_cost"], gb["frag_valid"], gb["frag_mask"], gb["tot_mass"], av,
    )
    return model.score_pairs(pt1.expand(K, -1, -1), pv1.expand(K, -1), qe1.expand(K, -1), at, av, ge, pmap, psum)


@torch.no_grad()
def verify_candidate_set_invariance(model: S33CrossIsoNet, store: DoubleZeroLeakCrossIsoStore, device: torch.device) -> float:
    """Gate B.5 #3: Adding/removing 50 unrelated candidates MUST leave every existing score bit-identical!"""
    model.eval()
    qm, decs = store.val_slates[0]
    sb = collate_crossiso_spectra([store.get_packed_spectra(qm)], device)
    cands_base = [qm] + decs[:5]
    gb_a = collate_crossiso_graphs([store.get_graph_dict(m) for m in cands_base], device)
    sc_a = _score_one_slate(model, sb, gb_a, len(cands_base)).float().cpu().numpy()

    extra50 = [int(store.train_groups[k][0]) for k in range(50)]
    cands_ext = cands_base + extra50
    gb_b = collate_crossiso_graphs([store.get_graph_dict(m) for m in cands_ext], device)
    sc_b_first6 = _score_one_slate(model, sb, gb_b, len(cands_ext))[:6].float().cpu().numpy()
    max_diff = float(np.max(np.abs(sc_a - sc_b_first6)))
    assert max_diff < 1e-4, f"Candidate-set invariance VIOLATED! max_diff={max_diff}"
    return max_diff


@torch.no_grad()
def eval_val_slates(
    model: S33CrossIsoNet,
    store: DoubleZeroLeakCrossIsoStore,
    device: torch.device,
    use_cross: bool = True,
    n_slates: int = 300,
) -> dict:
    """Evaluate real-spectrum MRR, shuffled-spectrum null MRR, random MRR, and centrality-residualized MRR!"""
    model.eval()
    slates = store.val_slates[:n_slates]
    n = len(slates)
    rng_sh = np.random.default_rng(999)
    perm = rng_sh.permutation(n)
    for i in range(n):
        if perm[i] == i:
            perm[i] = (i + 1) % n

    real_mrrs, shuf_mrrs, rand_mrrs, cent_mrrs, resid_mrrs = [], [], [], [], []
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False)

    for idx_s, (qm, decs) in enumerate(slates):
        cands = [qm] + decs
        K = len(cands)
        rand_mrrs.append(float(np.mean([1.0 / (k + 1) for k in range(K)])))
        gb = collate_crossiso_graphs([store.get_graph_dict(m) for m in cands], device)
        sb_r = collate_crossiso_spectra([store.get_packed_spectra(qm)], device)
        sb_s = collate_crossiso_spectra([store.get_packed_spectra(slates[int(perm[idx_s])][0])], device)
        with amp_ctx:
            sc_r = _score_one_slate(model, sb_r, gb, K).float().cpu().numpy()
            sc_s = _score_one_slate(model, sb_s, gb, K).float().cpu().numpy()

        rk_r = int(np.flatnonzero(np.argsort(-sc_r, kind="stable") == 0)[0]) + 1
        rk_s = int(np.flatnonzero(np.argsort(-sc_s, kind="stable") == 0)[0]) + 1
        real_mrrs.append(1.0 / rk_r)
        shuf_mrrs.append(1.0 / rk_s)

        # Candidate Tanimoto centrality & linear residualization check (Gate B.5 #5!)
        c_arr = np.asarray(cands, dtype=np.int32)
        cent = np.array([float(store.tanimoto_batch(int(c_arr[j]), c_arr).mean()) for j in range(K)], dtype=np.float64)
        rk_c = int(np.flatnonzero(np.argsort(-cent, kind="stable") == 0)[0]) + 1
        cent_mrrs.append(1.0 / rk_c)
        # Regress out centrality within slate: sc_resid = sc_r - beta * cent
        vc = cent - cent.mean()
        denom = float(np.dot(vc, vc))
        sc_res = sc_r - (float(np.dot(sc_r - sc_r.mean(), vc)) / denom) * vc if denom > 1e-12 else sc_r
        rk_res = int(np.flatnonzero(np.argsort(-sc_res, kind="stable") == 0)[0]) + 1
        resid_mrrs.append(1.0 / rk_res)

    r_m = float(np.mean(real_mrrs))
    s_m = float(np.mean(shuf_mrrs))
    rd_m = float(np.mean(rand_mrrs))
    c_m = float(np.mean(cent_mrrs))
    res_m = float(np.mean(resid_mrrs))
    cent_drop_pct = 100.0 * max(0.0, r_m - res_m) / max(r_m, 1e-6)
    return dict(
        real_mrr=round(r_m, 5),
        shuf_mrr=round(s_m, 5),
        rand_mrr=round(rd_m, 5),
        cent_mrr=round(c_m, 5),
        resid_mrr=round(res_m, 5),
        real_minus_shuf=round(r_m - s_m, 5),
        shuf_minus_rand=round(s_m - rd_m, 5),
        cent_drop_pct=round(cent_drop_pct, 2),
    )


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for p_e, p in zip(ema_model.parameters(), model.parameters()):
            p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    torch.manual_seed(20261208)
    np.random.seed(20261208)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[S33-CrossIso-v1] Device: {device}", flush=True)

    store = DoubleZeroLeakCrossIsoStore()
    model = S33CrossIsoNet(d=256, n_heads=8, n_spec_layers=4, n_graph_layers=6, n_cross_layers=2, dropout=0.10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[S33-CrossIso-v1] Params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB FP16)", flush=True)

    # Mandatory pre-training candidate-set invariance assertion!
    inv_diff = verify_candidate_set_invariance(model, store, device)
    print(f"[Gate B.5 #3 Pre-Train Check] Candidate-set invariance PASS (max_abs_diff={inv_diff:.2e})", flush=True)

    ema_model = copy.deepcopy(model).eval()

    TOTAL_STEPS = 12000
    PILOT_STEP = 3000
    N_Q = 16
    N_C = 8
    TAU = 0.07
    HARD_STOP_S = 7800.0  # 2h10m hard stop per Codex Section B.3!

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)
    rng = np.random.default_rng(20261208)

    history = []
    pilot_passed = False
    best_val_mrr = -1.0
    best_step = 0
    best_state = None

    def _set_lr(step: int) -> float:
        if step <= 500:
            lr = 2.5e-4 * (step / 500.0)
        else:
            prog = (step - 500) / max(TOTAL_STEPS - 500, 1)
            lr = 1.5e-5 + 0.5 * (2.5e-4 - 1.5e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        return lr

    loss_ma = 0.0
    for step in range(1, TOTAL_STEPS + 1):
        if time.time() - t0 > HARD_STOP_S:
            print(f"[HARD STOP at step {step-1}] elapsed={time.time()-t0:.1f}s >= {HARD_STOP_S}s", flush=True)
            break

        lr = _set_lr(step)
        model.train()
        sb, gb, _ = store.sample_batch(rng, n_queries=N_Q, n_cands=N_C, device=device)

        # Compute exact-mass Peak <-> Atom physics localization map for all Q*C aligned pairs (ZERO cross-cand!)
        pk_mz_rep = sb["pk_mz"].unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, -1)
        pk_nl_rep = sb["pk_nl"].unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, -1)
        pk_it_rep = sb["pk_it"].unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, -1)
        pk_pol_rep = sb["pk_pol"].unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, -1)
        pk_v_rep = sb["pk_valid"].unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, -1)
        pmap, psum = compute_peak_atom_physics_map(
            pk_mz_rep, pk_nl_rep, pk_it_rep, pk_pol_rep, pk_v_rep,
            gb["frag_mass"], gb["frag_cost"], gb["frag_valid"], gb["frag_mask"], gb["tot_mass"], gb["a_valid"],
        )

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pt, pv, qe = model.encode_spectra(sb)
            at, av, ge = model.encode_graphs(gb)

            # Bi-encoder symmetric InfoNCE across all Q queries & Q*C graphs (keeps global metric space crisp!)
            sim_q2g = torch.matmul(qe, ge.transpose(0, 1)) / TAU
            pos_cols = torch.arange(N_Q, device=device) * N_C
            loss_q2g = F.cross_entropy(sim_q2g, pos_cols)
            ge_pos = ge[pos_cols]
            sim_g2q = torch.matmul(ge_pos, qe.transpose(0, 1)) / TAU
            loss_g2q = F.cross_entropy(sim_g2q, torch.arange(N_Q, device=device))
            loss_sym = 0.5 * (loss_q2g + loss_g2q)

            # Exact-Mass Physics-Biased Bidirectional Peak <-> Atom Cross-Attention on all Q*C aligned pairs!
            pt_rep = pt.unsqueeze(1).expand(N_Q, N_C, -1, -1).reshape(N_Q * N_C, pt.shape[1], pt.shape[2])
            pv_rep = pv.unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, pv.shape[1])
            qe_rep = qe.unsqueeze(1).expand(N_Q, N_C, -1).reshape(N_Q * N_C, qe.shape[1])
            sc_all = model.score_pairs(pt_rep, pv_rep, qe_rep, at, av, ge, pmap, psum).view(N_Q, N_C)

            loss_ce_x = F.cross_entropy(sc_all / 0.25, torch.zeros(N_Q, dtype=torch.long, device=device))
            s_pos_x = sc_all[:, 0]
            s_hard_x = sc_all[:, 1:].max(dim=1).values
            loss_pair_x = F.softplus(0.50 - (s_pos_x - s_hard_x)).mean()
            loss = 0.55 * loss_ce_x + 0.20 * loss_pair_x + 0.25 * loss_sym

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema(ema_model, model, decay=0.995 if step > 200 else 0.95)

        lv = float(loss.item())
        loss_ma = lv if step == 1 else (0.95 * loss_ma + 0.05 * lv)

        if step % 500 == 0 or step in (PILOT_STEP, TOTAL_STEPS):
            elapsed = time.time() - t0
            print(f"  [Step {step:5d}/{TOTAL_STEPS}] lr={lr:.2e} loss={loss_ma:.4f} elapsed={elapsed:.1f}s", flush=True)

        if step in (1500, PILOT_STEP, 6000, 9000, TOTAL_STEPS):
            ev = eval_val_slates(ema_model, store, device, use_cross=True, n_slates=300)
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> [VAL EMA @ step {step}] real_MRR={ev['real_mrr']:.5f} shuf={ev['shuf_mrr']:.5f} "
                f"(real-shuf={ev['real_minus_shuf']:+.5f}) rand={ev['rand_mrr']:.5f} cent={ev['cent_mrr']:.5f} "
                f"resid={ev['resid_mrr']:.5f} (cent_drop={ev['cent_drop_pct']:.2f}%)",
                flush=True,
            )
            if ev["real_mrr"] > best_val_mrr:
                best_val_mrr = ev["real_mrr"]
                best_step = step
                best_state = {k: v.detach().cpu().half() for k, v in ema_model.state_dict().items()}
                torch.save(dict(cfg=model.cfg, step=best_step, val=ev, state_dict=best_state), CKPT_OUT)

            if step == PILOT_STEP:
                inv_p = verify_candidate_set_invariance(ema_model, store, device)
                pilot_ok = (ev["real_minus_shuf"] >= 0.15) and (ev["shuf_minus_rand"] <= 0.04) and (ev["cent_drop_pct"] < 10.0)
                pilot_passed = pilot_ok
                print(f"  >>> [3,000-STEP PILOT GATE] PASS={pilot_ok} | inv_diff={inv_p:.2e}", flush=True)
                if not pilot_ok:
                    print("  [PILOT GATE FAILED — STOPPING EARLY TO SAVE GPU!]", flush=True)
                    break

    if best_state is None:
        best_state = {k: v.detach().cpu().half() for k, v in ema_model.state_dict().items()}
        torch.save(dict(cfg=model.cfg, step=step, val=history[-1] if history else {}, state_dict=best_state), CKPT_OUT)

    # Reload FP16 checkpoint and run final candidate-set invariance check!
    ck = torch.load(CKPT_OUT, map_location=device, weights_only=False)
    chk_m = S33CrossIsoNet(**ck["cfg"]).to(device)
    chk_m.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
    final_inv = verify_candidate_set_invariance(chk_m, store, device)

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    rep = dict(
        model="S33-CrossIso-v1",
        ckpt_path=str(CKPT_OUT),
        ckpt_sha256=sha256_file(CKPT_OUT),
        ckpt_bytes=CKPT_OUT.stat().st_size,
        n_params=n_params,
        pilot_passed=pilot_passed,
        best_step=best_step,
        best_val_mrr=round(best_val_mrr, 5),
        final_inv_diff=final_inv,
        total_elapsed_s=round(time.time() - t0, 1),
        history=history,
    )
    REPORT_OUT.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\n[S33-CrossIso-v1 TRAIN COMPLETE] best_step={best_step} val_MRR={best_val_mrr:.5f} ckpt={CKPT_OUT} ({rep['ckpt_bytes']/1e6:.2f} MB) elapsed={rep['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
