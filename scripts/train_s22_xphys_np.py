#!/usr/bin/env python3
"""Train `S22-XPhys-NP-384` (Zero-Leakage on BOTH `enveda-np-examples 250` AND `CV-v3 4,105`!).

Major scientific upgrades over `S20-XPhys-Fwd384`:
  1. STRICT CV-v4 ZERO-LEAKAGE HOLDOUT:
     Removes ALL 250 `enveda-np-examples` molecules (every spectrum across ALL 11 libraries!)
     from BOTH `train_mols`, `train_iso_mols`, and `val_mols`/`val_iso_queries`, in addition to
     all 4,105 `CV-v3` blind holdout molecules. Asserts `leakage_enp250 == 0` and `leakage_cv3 == 0`.
  2. FIXES `S20` SYNTHETIC `enveda-180` DOMAIN-SHIFT BUG:
     In `S20`, `has_tims *= 1.4` accidentally upweighted synthetic `enveda-180` (99.86% of train
     timsTOF) to ~75% of gradient steps! `S22-XPhys-NP` downweights synthetic-only `enveda-180`
     mols (`0.25x`) and upweights real natural/diverse libraries (`pluskal_ms2/gnps/massbank/riken/
     mona/spectraverse/msdial`: `2.5x`), negative mode (`2.0x`), and large NPs (`MW>=380`: `1.5x`,
     `MW>=450`: `2.4x`), shifting natural/diverse training share from ~25% -> ~82%!
  3. FULL TWO-PHASE `d=384` JOINT ARCHITECTURE:
     - Phase 1 (steps 1..phase1_steps): NP-Domain 20-Ch 128-Atom Forward Fragmentation (`S22-Fwd384-NP`)
     - Phase 2 (steps phase1_steps+1..total_steps): Joint `d=384` Bidirectional Peak<->Atom Physics
       Cross-Attention + Lost-Substituent Glycoside Localization + Listwise Candidate-Set Difference
       Self-Attention (`S22-IsoSet384-NP`, Paradigm 2 orthogonal to Forward & DreaMS!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_s20_xphys as s20t
from src.s20_xphys_model import S20XPhysNet
from src.s20_xphys_physics import N_ADDUCTS

S19_CACHE = ROOT / "data/s19_h1p_cache"
LIB_ENVEDA_180 = 1       # audit.json lib_vocab[1] == "enveda-180"
LIB_ENVEDA_NP  = 2       # audit.json lib_vocab[2] == "enveda-np-examples"


class NPXPhysCacheStore(s20t.XPhysCacheStore):
    """Subclass of XPhysCacheStore enforcing strict zero-leakage on enveda-np-examples 250 + NP sampling."""

    def __init__(self) -> None:
        super().__init__()
        # Verify lib_vocab indices from audit.json
        audit = json.loads((S19_CACHE / "audit.json").read_text())
        lv = audit["lib_vocab"]
        assert lv[LIB_ENVEDA_180] == "enveda-180", f"Unexpected lib_vocab[1]: {lv[LIB_ENVEDA_180]}"
        assert lv[LIB_ENVEDA_NP] == "enveda-np-examples", f"Unexpected lib_vocab[2]: {lv[LIB_ENVEDA_NP]}"

        # Identify ALL molecule indices that have ANY spectrum from enveda-np-examples OR share ik14 with enveda-np-examples!
        enp_spec_mask = (self.sp_lib == LIB_ENVEDA_NP)
        enp_mol_ids = set(np.unique(self.sp_mol[enp_spec_mask]).tolist())
        # Also cross-check against raw input/train.parquet inchikey14 for 100% belt-and-suspenders exclusion!
        tdf = pd.read_parquet(ROOT / "input/train.parquet", columns=["ingest_lib", "inchikey14"])
        enp_ik14 = set(tdf.loc[tdf["ingest_lib"] == "enveda-np-examples", "inchikey14"].astype(str))
        mols_df = pd.read_parquet(S19_CACHE / "molecules.parquet", columns=["mol_idx", "key", "split"])
        # Match both exact key (tautomer ik14) and raw ik14 prefix
        enp_mol_ids |= set(mols_df.loc[mols_df["key"].astype(str).isin(enp_ik14), "mol_idx"].tolist())
        self.enp250_mol_ids = np.array(sorted(enp_mol_ids), dtype=np.int32)
        enp_set = set(self.enp250_mol_ids.tolist())

        # Exclude enp250 from train_mols AND val_mols
        orig_tr = len(self.train_mols)
        self.train_mols = np.array([m for m in self.train_mols if int(m) not in enp_set], dtype=np.int32)
        self.val_mols = np.array([m for m in self.val_mols if int(m) not in enp_set], dtype=np.int32)

        # Rebuild train_iso_off / train_iso_mols strictly excluding enp250!
        new_iso_off = [0]
        new_iso_mols = []
        G = len(self.train_iso_off) - 1
        for gi in range(G):
            g0, g1 = int(self.train_iso_off[gi]), int(self.train_iso_off[gi + 1])
            kept = [int(m) for m in self.train_iso_mols[g0:g1] if int(m) not in enp_set]
            if len(kept) >= 2:
                new_iso_mols.extend(kept)
                new_iso_off.append(len(new_iso_mols))
        self.train_iso_off = np.asarray(new_iso_off, dtype=np.int64)
        self.train_iso_mols = np.asarray(new_iso_mols, dtype=np.int32)

        # Exclude enp250 from val_iso_queries & val_iso_decoys too
        vq_new, vd_off, vd_new = [], [0], []
        for qi in range(len(self.val_iso_queries)):
            qm = int(self.val_iso_queries[qi])
            if qm in enp_set:
                continue
            d0, d1 = int(self.val_iso_decoy_off[qi]), int(self.val_iso_decoy_off[qi + 1])
            decs = [int(m) for m in self.val_iso_decoys[d0:d1] if int(m) not in enp_set]
            if decs:
                vq_new.append(qm)
                vd_new.extend(decs)
                vd_off.append(len(vd_new))
        self.val_iso_queries = np.asarray(vq_new, dtype=np.int32)
        self.val_iso_decoy_off = np.asarray(vd_off, dtype=np.int64)
        self.val_iso_decoys = np.asarray(vd_new, dtype=np.int32)

        # Zero-leakage ironclad assertions!
        blind_set = set(mols_df.loc[mols_df["split"] == "blind_holdout", "mol_idx"].tolist())
        assert len(set(self.train_mols.tolist()) & enp_set) == 0, "LEAKAGE: enp250 in train_mols!"
        assert len(set(self.train_iso_mols.tolist()) & enp_set) == 0, "LEAKAGE: enp250 in train_iso_mols!"
        assert len(set(self.train_mols.tolist()) & blind_set) == 0, "LEAKAGE: blind_holdout in train_mols!"
        assert len(set(self.train_iso_mols.tolist()) & blind_set) == 0, "LEAKAGE: blind_holdout in train_iso_mols!"

        # Build NP-Domain importance sampling weights!
        self._build_np_sampling_weights()
        print(
            f"[NPXPhysCacheStore] Excluded {len(enp_set)} enp250 mols (train {orig_tr:,} -> {len(self.train_mols):,}, "
            f"iso_groups={len(self.train_iso_off)-1:,}, np_share={self.np_train_prob_share:.3f}, "
            f"neg_share={self.neg_train_prob_share:.3f}, mw450_share={self.mw450_train_prob_share:.3f})",
            flush=True,
        )

    def _build_np_sampling_weights(self) -> None:
        n_tm = len(self.train_mols)
        w = np.ones(n_tm, dtype=np.float64)
        is_np_arr = np.zeros(n_tm, dtype=bool)
        is_neg_arr = np.zeros(n_tm, dtype=bool)
        is_mw450_arr = np.zeros(n_tm, dtype=bool)
        mol_is_np = np.zeros(len(self.tot_mass), dtype=bool)
        mol_has_neg = np.zeros(len(self.tot_mass), dtype=bool)

        for i, mi in enumerate(self.train_mols):
            mi = int(mi)
            s0, s1 = int(self.mol_spec_off[mi]), int(self.mol_spec_off[mi + 1])
            sids = self.mol_spec_ids[s0:s1]
            libs = self.sp_lib[sids]
            has_non_e180 = bool(np.any(libs != LIB_ENVEDA_180))
            has_neg = bool(np.any(self.meta[sids, 7] < 0.0))
            mw = float(self.tot_mass[mi])

            mol_is_np[mi] = has_non_e180
            mol_has_neg[mi] = has_neg
            is_np_arr[i] = has_non_e180
            is_neg_arr[i] = has_neg
            is_mw450_arr[i] = (mw >= 450.0)

            # Downweight synthetic-only enveda-180, strongly upweight real natural/diverse libraries!
            w[i] = 2.5 if has_non_e180 else 0.25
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

        # Isomer group weights: prioritize NP-rich, negative-mode, and MW>=380/450 real-isomer slates!
        G = len(self.train_iso_off) - 1
        gw = np.zeros(G, dtype=np.float64)
        for gi in range(G):
            g0, g1 = int(self.train_iso_off[gi]), int(self.train_iso_off[gi + 1])
            gm = self.train_iso_mols[g0:g1]
            sz = g1 - g0
            rep_mi = int(gm[0])
            np_frac = float(mol_is_np[gm].mean())
            neg_frac = float(mol_has_neg[gm].mean())
            mw = float(self.tot_mass[rep_mi])
            mw_w = 2.2 if mw >= 450.0 else (1.5 if mw >= 380.0 else 1.0)
            gw[gi] = math.sqrt(sz) * (0.35 + 2.65 * np_frac) * (1.0 + 0.8 * neg_frac) * mw_w
        self.iso_group_probs = gw / gw.sum()

    def sample_forward_batch(self, B: int, rng: np.random.Generator, device: torch.device, split: str = "train"):
        if split == "train":
            mols = rng.choice(self.train_mols, size=B, replace=False, p=self.train_mol_probs)
        else:
            mols = self.val_mols[:B]
        sids = np.empty(B, dtype=np.int32)
        for i, m in enumerate(mols):
            s0, s1 = int(self.mol_spec_off[m]), int(self.mol_spec_off[m + 1])
            cands = self.mol_spec_ids[s0:s1]
            if split == "train" and len(cands) > 1:
                sw = np.ones(len(cands), dtype=np.float64)
                sw[self.meta[cands, 7] < 0.0] *= 1.8
                # Prefer real non-e180 libraries over synthetic e180 spectra when both exist
                sw[self.sp_lib[cands] != LIB_ENVEDA_180] *= 2.0
                sids[i] = int(rng.choice(cands, p=sw / sw.sum()))
            else:
                sids[i] = int(cands[0])

        mb = self.collate_mols(mols, device)
        obs_mz = np.asarray(self.peaks_mz[sids], dtype=np.float64)
        obs_it = np.asarray(self.peaks_it[sids], dtype=np.float32)
        obs_len = self.sp_len[sids]
        obs_valid = np.arange(96)[None, :] < obs_len[:, None]
        m_row = np.asarray(self.meta[sids], dtype=np.float32)
        aid = self.sp_aid[sids].astype(np.int64)
        pol = np.where(m_row[:, 7] >= 0.0, 1.0, -1.0).astype(np.float32)
        ce_mean = (m_row[:, 2] * 100.0).astype(np.float32)
        ce_span = (m_row[:, 4] * 100.0).astype(np.float32)
        is_stepped = (m_row[:, 5] > 0.5).astype(np.float32)
        prec = np.asarray(self.prec_mz[sids], dtype=np.float64)

        mb.update({
            "obs_mz": torch.from_numpy(obs_mz).to(device, non_blocking=True),
            "obs_it": torch.from_numpy(obs_it).to(device, non_blocking=True),
            "obs_valid": torch.from_numpy(obs_valid).to(device, non_blocking=True),
            "aid": torch.from_numpy(aid).to(device, non_blocking=True),
            "pol": torch.from_numpy(pol).to(device, non_blocking=True),
            "ce_mean": torch.from_numpy(ce_mean).to(device, non_blocking=True),
            "ce_span": torch.from_numpy(ce_span).to(device, non_blocking=True),
            "is_stepped": torch.from_numpy(is_stepped).to(device, non_blocking=True),
            "prec_mz": torch.from_numpy(prec).to(device, non_blocking=True),
        })
        return mb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/s22-xphys-np384-s1")
    ap.add_argument("--total_steps", type=int, default=28000)
    ap.add_argument("--phase1_steps", type=int, default=16000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--fwd_bs", type=int, default=48)
    ap.add_argument("--iso_bs", type=int, default=6)
    ap.add_argument("--iso_k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    store = NPXPhysCacheStore()
    model = S20XPhysNet(d=args.d_model, n_heads=8, dropout=0.10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train_s22_xphys_np] d={args.d_model}, params={n_params:,}, "
        f"total_steps={args.total_steps}, phase1={args.phase1_steps}, iso_bs={args.iso_bs}, iso_k={args.iso_k}",
        flush=True,
    )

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
    best_joint = -1.0
    history = []
    t0 = time.time()
    acc_f_loss = acc_i_loss = acc_c75 = acc_ent = 0.0
    acc_n = 0

    model.train()
    for step in range(1, args.total_steps + 1):
        opt.zero_grad(set_to_none=True)
        in_phase2 = step > args.phase1_steps

        # 1) NP-Reweighted 20-Ch Forward Generative Step
        bs_f = args.fwd_bs if not in_phase2 else max(24, args.fwd_bs // 2)
        fb = store.sample_forward_batch(bs_f, rng, device, split="train")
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
        loss_total = loss_fwd
        iso_val_loss = 0.0

        # 2) Phase 2: NP-Reweighted Bidirectional Peak<->Atom + Listwise Set-Attention (d=384)
        if in_phase2:
            p2_prog = min(1.0, (step - args.phase1_steps) / max(1, (args.total_steps - args.phase1_steps) * 0.5))
            grl_lam = 0.05 * p2_prog
            sbatch, ib = store.sample_isomer_slate_batch(args.iso_bs, args.iso_k, rng, device, max_specs=4, peaks_per_spec=48)
            B_i, K_i = args.iso_bs, args.iso_k
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ha_i, _, _ = model.encode_graphs(ib)
                hpk_i, _, lib_l, tims_l = model.encode_spectra(sbatch, grl_lam=grl_lam)
                A_i = ha_i.shape[1]
                F_i = ib["m_ret"].shape[1]
                li, ls = model.score_isomer_slate(
                    hpk_i, sbatch,
                    ha_i.view(B_i, K_i, A_i, -1),
                    ib["atom_cat"][:, :, 0].view(B_i, K_i, A_i),
                    ib["a_valid"].view(B_i, K_i, A_i),
                    ib["m_ret"].view(B_i, K_i, F_i, A_i),
                    ib["f_mass"].view(B_i, K_i, F_i),
                    ib["f_cost"].view(B_i, K_i, F_i),
                    ib["f_depth"].view(B_i, K_i, F_i),
                    ib["f_valid"].view(B_i, K_i, F_i),
                    ib["cand_valid"],
                )
            cv = ib["cand_valid"]
            li_m = li.masked_fill(~cv, -1e4)
            ls_m = ls.masked_fill(~cv, -1e4)
            tgt = ib["targets"]
            logp_s = F.log_softmax(ls_m, dim=-1)
            logp_i = F.log_softmax(li_m, dim=-1)
            cv_f = cv.float()
            n_val = cv_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            y_sm = 0.03 * (cv_f / n_val)
            y_sm.scatter_add_(1, tgt.unsqueeze(1), torch.full((B_i, 1), 0.97, device=device))
            ce_set = -(y_sm * logp_s).sum(dim=-1).mean()
            ce_ind = -(y_sm * logp_i).sum(dim=-1).mean()
            pos_s = ls_m.gather(1, tgt.unsqueeze(1)).squeeze(1)
            neg_mask = cv.clone()
            neg_mask.scatter_(1, tgt.unsqueeze(1), False)
            has_neg = neg_mask.any(dim=1)
            hard_neg = ls_m.masked_fill(~neg_mask, -1e4).max(dim=1).values
            margin = F.softplus(1.0 - (pos_s - hard_neg))[has_neg].mean() if bool(has_neg.any()) else ce_set * 0.0
            loss_grl = 0.04 * F.cross_entropy(lib_l.float(), ib["lib_ids"]) + 0.04 * F.binary_cross_entropy_with_logits(tims_l.float(), ib["tims_lbl"])
            loss_iso = 0.60 * ce_set + 0.40 * ce_ind + 0.25 * margin + loss_grl
            loss_total = 0.65 * loss_fwd + 1.00 * loss_iso
            iso_val_loss = float(loss_iso.item())

        if not torch.isfinite(loss_total):
            print(f"[WARN] Non-finite loss at step {step}; skipping!", flush=True)
            continue

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        acc_f_loss += float(loss_fwd.item())
        acc_i_loss += iso_val_loss
        acc_c75 += c75
        acc_ent += ent
        acc_n += 1

        if step % 500 == 0 or step == 1 or step == args.phase1_steps + 1:
            el = (time.time() - t0) / 60.0
            print(
                f"[step {step:5d}/{args.total_steps}] P{2 if in_phase2 else 1} "
                f"lr={sched.get_last_lr()[0]:.2e} f_loss={acc_f_loss/acc_n:.4f} "
                f"c75={acc_c75/acc_n:.4f} ent={acc_ent/acc_n:.4f} "
                f"i_loss={acc_i_loss/acc_n:.4f} elapsed={el:.1f}m",
                flush=True,
            )
            acc_f_loss = acc_i_loss = acc_c75 = acc_ent = 0.0
            acc_n = 0

        if step % args.eval_every == 0 or step == args.phase1_steps or step == args.total_steps:
            val_m = s20t.evaluate_val1000(model, store, device, max_q=300)
            val_m["step"] = step
            val_m["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            val_m["set_gate"] = round(float(model.iso_head.set_gate.item()), 4)
            history.append(val_m)
            print(f"  >>> VAL@{step}: {json.dumps(val_m)}", flush=True)

            fwd_score = 0.55 * val_m["fwd_cos75"] + 0.45 * val_m["fwd_ent"]
            if fwd_score > best_fwd:
                best_fwd = fwd_score
                sha = s20t.save_atomic_ckpt(out_dir / "best_fwd_model.pt", model, step, val_m)
                print(f"  *** NEW BEST FWD ({best_fwd:.5f}) -> best_fwd_model.pt sha={sha[:12]}", flush=True)

            if in_phase2:
                joint_score = 0.65 * max(val_m["iso_mrr_set"], val_m["iso_mrr_indep"]) + 0.35 * fwd_score
                if joint_score > best_joint:
                    best_joint = joint_score
                    sha = s20t.save_atomic_ckpt(out_dir / "best_joint_model.pt", model, step, val_m)
                    print(f"  *** NEW BEST JOINT ({best_joint:.5f}) -> best_joint_model.pt sha={sha[:12]}", flush=True)

            (out_dir / "train_history.json").write_text(json.dumps({
                "args": vars(args),
                "n_params": n_params,
                "enp250_excluded": int(len(store.enp250_mol_ids)),
                "np_train_prob_share": round(store.np_train_prob_share, 4),
                "neg_train_prob_share": round(store.neg_train_prob_share, 4),
                "mw450_train_prob_share": round(store.mw450_train_prob_share, 4),
                "best_fwd": best_fwd,
                "best_joint": best_joint,
                "history": history,
            }, indent=2))

    s20t.save_atomic_ckpt(out_dir / "final_model.pt", model, args.total_steps, history[-1] if history else {})
    print(f"[train_s22_xphys_np] COMPLETE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
