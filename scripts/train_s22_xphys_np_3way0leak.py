#!/usr/bin/env python3
"""Train `S22-XPhys-NP384-s2` — STRICT 3-WAY ZERO-LEAKAGE Forward Fragmentation Physics!

Ironclad zero-leakage holdouts (ALL asserted == 0 overlap):
  1. World 1 (`blind_holdout` 4,105 mols: cb, hard, np1500, tof2k) == 0 overlap
  2. World 2 (`enp250` / `np246` 250 real Enveda plant timsTOF NPs) == 0 overlap
  3. World 3 (`CV5.0` 1,139 mols: BOTH exact InChIKey14 AND Murcko scaffold!) == 0 overlap

Architecture:
  100% identical `S20XPhysNet(d=384, n_heads=8, dropout=0.10)` so it loads directly
  into the production `D6` forward-physics ensemble (`2xS20 + 2xS22-NP384`) with ZERO
  inference-code divergence.

Training:
  Pure 24,000-step cosine-annealed Phase-1 Forward Fragmentation Physics (`fwd_bs=48`,
  `lr=2.5e-4`, `seed=20261208`, ~28 min on RTX 4080), slightly richer timsTOF+NP balance
  (`e180=0.40x, non_e180=2.5x`, neg `2.0x`, MW>=450 `2.4x`) for ensemble diversity with s1!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_s20_xphys as s20t
import train_s22_xphys_np as s22t
from src.s20_xphys_model import S20XPhysNet
from src.s20_xphys_physics import N_ADDUCTS

S19_CACHE = ROOT / "data/s19_h1p_cache"
CV50_MOLS = ROOT / "experiments/cv50_ruler/cv50_molecules.parquet"
LIB_ENVEDA_180 = 1
LIB_ENVEDA_NP = 2


def _batch_murcko_and_ik14(smiles_chunk: list[str]) -> tuple[list[str], list[str]]:
    scafs, iks = [], []
    for s in smiles_chunk:
        m = Chem.MolFromSmiles(s)
        if m is None:
            scafs.append("")
            iks.append("")
        else:
            try:
                scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or "")
            except Exception:
                scafs.append("")
            try:
                iks.append(Chem.MolToInchiKey(m)[:14])
            except Exception:
                iks.append("")
    return scafs, iks


class ThreeWayZeroLeakNPStore(s22t.NPXPhysCacheStore):
    """Extends NPXPhysCacheStore to ALSO exclude ALL CV5.0 molecules & Murcko scaffolds."""

    def __init__(self, e180_w: float = 0.40) -> None:
        self._e180_w = float(e180_w)
        super().__init__()
        t_ex = time.time()
        cv50_df = pd.read_parquet(CV50_MOLS)
        cv50_scafs = {str(s) for s in cv50_df["murcko_scaf"].dropna() if str(s) and str(s) != "None"}
        cv50_iks = set()
        for s in cv50_df["truth_smiles"].astype(str):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                cv50_iks.add(Chem.MolToInchiKey(m)[:14])
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                if sc:
                    cv50_scafs.add(sc)

        # Scan ONLY currently surviving train_mols & val_mols for exact ik14 OR Murcko scaffold overlap with CV5.0!
        mols_df = pd.read_parquet(S19_CACHE / "molecules.parquet", columns=["mol_idx", "key", "smiles", "split"])
        sub = mols_df[mols_df["mol_idx"].isin(set(self.train_mols.tolist()) | set(self.val_mols.tolist()))].reset_index(drop=True)
        smis = sub["smiles"].astype(str).tolist()
        n_workers = 8
        chunk = (len(smis) + n_workers - 1) // n_workers
        chunks = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
        all_scafs, all_iks = [], []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for sc_c, ik_c in ex.map(_batch_murcko_and_ik14, chunks):
                all_scafs.extend(sc_c)
                all_iks.extend(ik_c)

        keys_arr = sub["key"].astype(str).tolist()
        mids_arr = sub["mol_idx"].to_numpy(dtype=np.int32)
        cv50_excl = set()
        n_by_ik = 0
        n_by_scaf = 0
        for mi, k, ik, sc in zip(mids_arr, keys_arr, all_iks, all_scafs):
            hit_ik = (k in cv50_iks) or (ik in cv50_iks)
            hit_sc = bool(sc) and (sc in cv50_scafs)
            if hit_ik or hit_sc:
                cv50_excl.add(int(mi))
                if hit_ik:
                    n_by_ik += 1
                if hit_sc:
                    n_by_scaf += 1

        orig_tr = len(self.train_mols)
        self.train_mols = np.array([m for m in self.train_mols if int(m) not in cv50_excl], dtype=np.int32)
        self.val_mols = np.array([m for m in self.val_mols if int(m) not in cv50_excl], dtype=np.int32)
        self.cv50_excluded_count = len(cv50_excl)
        self.cv50_excluded_by_ik = n_by_ik
        self.cv50_excluded_by_scaf = n_by_scaf

        # Rebuild sampling weights cleanly over the 3-way zero-leakage train_mols!
        self._build_np_sampling_weights()

        # Triple zero-leakage ironclad assertions!
        blind_set = set(mols_df.loc[mols_df["split"] == "blind_holdout", "mol_idx"].tolist())
        tr_set = set(self.train_mols.tolist())
        assert len(tr_set & blind_set) == 0, "LEAKAGE: blind_holdout in train_mols!"
        assert len(tr_set & set(self.enp250_mol_ids.tolist())) == 0, "LEAKAGE: enp250 in train_mols!"
        assert len(tr_set & cv50_excl) == 0, "LEAKAGE: cv50 (ik14 or Murcko scaffold) in train_mols!"
        print(
            f"[3WayZeroLeakNPStore] Excluded {len(cv50_excl):,} CV5.0 mols (ik={n_by_ik:,}, scaf={n_by_scaf:,}) in {time.time()-t_ex:.1f}s | "
            f"train {orig_tr:,} -> {len(self.train_mols):,} | e180_w={self._e180_w} | "
            f"np_share={self.np_train_prob_share:.3f} neg_share={self.neg_train_prob_share:.3f} mw450_share={self.mw450_train_prob_share:.3f}",
            flush=True,
        )

    def _build_np_sampling_weights(self) -> None:
        n_tm = len(self.train_mols)
        w = np.ones(n_tm, dtype=np.float64)
        is_np_arr = np.zeros(n_tm, dtype=bool)
        is_neg_arr = np.zeros(n_tm, dtype=bool)
        is_mw450_arr = np.zeros(n_tm, dtype=bool)
        for i, mi in enumerate(self.train_mols):
            mi = int(mi)
            s0, s1 = int(self.mol_spec_off[mi]), int(self.mol_spec_off[mi + 1])
            sids = self.mol_spec_ids[s0:s1]
            libs = self.sp_lib[sids]
            has_non_e180 = bool(np.any(libs != LIB_ENVEDA_180))
            has_neg = bool(np.any(self.meta[sids, 7] < 0.0))
            mw = float(self.tot_mass[mi])
            is_np_arr[i] = has_non_e180
            is_neg_arr[i] = has_neg
            is_mw450_arr[i] = (mw >= 450.0)
            w[i] = 2.5 if has_non_e180 else self._e180_w
            if has_neg:
                w[i] *= 2.0
            if mw >= 450.0:
                w[i] *= 2.4
            elif mw >= 380.0:
                w[i] *= 1.5
        self.train_mol_probs = w / w.sum()
        self.np_train_prob_share = float(self.train_mol_probs[is_np_arr].sum())
        self.neg_train_prob_share = float(self.train_mol_probs[is_neg_arr].sum())
        self.mw450_train_prob_share = float(self.train_mol_probs[is_mw450_arr].sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/s22-xphys-np384-s2")
    ap.add_argument("--total_steps", type=int, default=24000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--fwd_bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--e180_w", type=float, default=0.40)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    store = ThreeWayZeroLeakNPStore(e180_w=args.e180_w)
    model = S20XPhysNet(d=args.d_model, n_heads=8, dropout=0.10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[S22-NP384-s2 3Way0Leak] d={args.d_model}, params={n_params:,}, steps={args.total_steps}, bs={args.fwd_bs}, seed={args.seed}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup = min(800, max(50, args.total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    offs_t = model.iso_head.adduct_offs
    acts_t = model.iso_head.adduct_acts

    best_fwd = -1.0
    history = []
    t0 = time.time()
    acc_f_loss = acc_c75 = acc_ent = 0.0
    acc_n = 0

    model.train()
    for step in range(1, args.total_steps + 1):
        opt.zero_grad(set_to_none=True)
        fb = store.sample_forward_batch(args.fwd_bs, rng, device, split="train")
        ch_act = acts_t[fb["aid"].clamp(0, N_ADDUCTS - 1), (fb["pol"] > 0).long()]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha_f, gm_f, adj_f = model.encode_graphs(fb)
            probs_f, gate_f = model.forward_predict(
                ha_f, fb["a_valid"], gm_f, adj_f, fb["atom_cat"][:, :, 0],
                fb["m_ret"], fb["frag_feat"], fb["f_valid"],
                fb["aid"], fb["ce_mean"], fb["ce_span"], fb["is_stepped"],
                fb["pol"], fb["prec_mz"].float(), ch_act,
            )
        loss_fwd, c75, ent = s20t.compute_forward_generative_loss(
            probs_f, gate_f, fb["f_mass"], fb["aid"], fb["pol"], fb["prec_mz"],
            fb["obs_mz"], fb["obs_it"], fb["obs_valid"], offs_t,
        )
        if not torch.isfinite(loss_fwd):
            print(f"[WARN] Non-finite loss at step {step}; skipping!", flush=True)
            continue

        loss_fwd.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        acc_f_loss += float(loss_fwd.item())
        acc_c75 += c75
        acc_ent += ent
        acc_n += 1

        if step % 1000 == 0 or step == 1:
            el = (time.time() - t0) / 60.0
            print(
                f"[step {step:5d}/{args.total_steps}] lr={sched.get_last_lr()[0]:.2e} "
                f"f_loss={acc_f_loss/acc_n:.4f} c75={acc_c75/acc_n:.4f} ent={acc_ent/acc_n:.4f} elapsed={el:.1f}m",
                flush=True,
            )
            acc_f_loss = acc_c75 = acc_ent = 0.0
            acc_n = 0

        if step % args.eval_every == 0 or step == args.total_steps:
            val_m = s20t.evaluate_val1000(model, store, device, max_q=300)
            val_m["step"] = step
            val_m["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            history.append(val_m)
            print(f"  >>> VAL@{step}: {json.dumps(val_m)}", flush=True)
            fwd_score = 0.55 * val_m["fwd_cos75"] + 0.45 * val_m["fwd_ent"]
            if fwd_score > best_fwd:
                best_fwd = fwd_score
                sha = s20t.save_atomic_ckpt(out_dir / "best_fwd_model.pt", model, step, val_m)
                print(f"  *** NEW BEST FWD ({best_fwd:.5f}) -> best_fwd_model.pt sha={sha[:12]}", flush=True)
            (out_dir / "train_history.json").write_text(json.dumps({
                "args": vars(args),
                "n_params": n_params,
                "enp250_excluded": int(len(store.enp250_mol_ids)),
                "cv50_excluded_total": int(store.cv50_excluded_count),
                "cv50_excluded_by_ik": int(store.cv50_excluded_by_ik),
                "cv50_excluded_by_scaf": int(store.cv50_excluded_by_scaf),
                "np_train_prob_share": round(store.np_train_prob_share, 4),
                "neg_train_prob_share": round(store.neg_train_prob_share, 4),
                "mw450_train_prob_share": round(store.mw450_train_prob_share, 4),
                "best_fwd": best_fwd,
                "history": history,
            }, indent=2))

    s20t.save_atomic_ckpt(out_dir / "final_model.pt", model, args.total_steps, history[-1] if history else {})
    print(f"[S22-NP384-s2 3Way0Leak] COMPLETE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
