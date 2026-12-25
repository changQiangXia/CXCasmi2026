#!/usr/bin/env python3
"""Train S36-V14-Depth3-28ch-XL (Exact 1-Variable Causal Physics Upgrade over S35-V12-XL).

Per cdx(max) Verdict D (`experiments/s36_overnight_plan/cdx_s36_pivot_reply.md`):
  - Exact same 4-Way 0%-Leak split (`FourWayZeroLeakV12Store` -> 237,425 mols, 21,376 clean isomer groups).
  - Exact same Hybrid-GPS + Differentiable Stevenson + 5L Fragment Competition Transformer backbone.
  - Exact same 3-mDa coalesced Stein-Scott generative loss + same-formula hard-isomer contrastive loss.
  - ONLY variable upgraded:
      * Depth-3/4 deterministic cleavage physics (`F<=256` unique-mass fragments, +8.85% overall & +9.4% MW>=450 peak coverage)
      * 28 atom-gated ion channels (+8 biological conjugate & retro losses: hexose, rhamnose, pentose,
        glucuronide, prenyl, ethylene, isobutene, hexose+H2O)
      * Explicit 28-ch present/absent channel feasibility context (`ch_ctx`) in fragment tokens.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import RDLogger
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.run_s32_cdx_prelock_audit as pa
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
from scripts.eval_s35_v12_3rulers import parse_raw_specs
from scripts.train_s35_v12_fwdcontrastive import FourWayZeroLeakV12Store
from src.s20_xphys_physics import N_ADDUCTS, unpack_frag_masks
from src.s20_xphys_scores import _collate_parsed_recs
from src.s36_v14_model import S36V14Depth3FwdXL, coalesced_spectral_metrics_gpu
from src.s36_v14_physics import (
    MAX_FRAGS_V14,
    get_ion_channel_offsets_28,
    score_forward_v14_28ch,
    smiles_to_graph_and_cleavage_v14,
)

JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"
V14_FRAG_CACHE = ROOT / "data/s36_v14_frag_cache"


class FourWayZeroLeakV14Store(FourWayZeroLeakV12Store):
    """Exact 4-Way 0%-Leak store with Depth-3/4 F<=256 fragment cache swapped in zero-copy."""

    def __init__(self, skip_4way_scaf_for_smoke: bool = False, full_train: bool = False):
        super().__init__(skip_4way_scaf_for_smoke=skip_4way_scaf_for_smoke, full_train=full_train)
        assert (V14_FRAG_CACHE / "frag_off.npy").is_file(), f"Missing {V14_FRAG_CACHE}! Run build_s36_v14_frag_cache.py first."
        self.frag_off = np.load(V14_FRAG_CACHE / "frag_off.npy")
        F_tot = int(self.frag_off[-1])
        self.frag_lo = np.memmap(V14_FRAG_CACHE / "frag_lo.bin", dtype=np.uint64, mode="r", shape=(F_tot,))
        self.frag_hi = np.memmap(V14_FRAG_CACHE / "frag_hi.bin", dtype=np.uint64, mode="r", shape=(F_tot,))
        self.frag_mass = np.memmap(V14_FRAG_CACHE / "frag_mass.bin", dtype=np.float64, mode="r", shape=(F_tot,))
        self.frag_cost = np.memmap(V14_FRAG_CACHE / "frag_cost.bin", dtype=np.float32, mode="r", shape=(F_tot,))
        self.frag_depth = np.memmap(V14_FRAG_CACHE / "frag_depth.bin", dtype=np.uint8, mode="r", shape=(F_tot,))
        print(f"[FourWayZeroLeakV14Store] Swapped in Depth-3/4 F<=256 frag cache: total_frags={F_tot:,} (mean={F_tot/(len(self.frag_off)-1):.1f})", flush=True)


class NP246StrictV14Evaluator:
    """Fast live evaluator on np246 STRICT_0LEAK_202 (n=202, 159 hits) tracking solo, MW>=450/650, corr_V12, ENS4."""

    def __init__(self):
        t0 = time.time()
        jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
        top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
        df25 = pa._build_arm_25_df(top100, None)
        _, _, np_specs_map, _ = load_np246_and_cv50_spectra()

        v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
        v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
        v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
        v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}

        self.items = []
        uniq_smis = set()
        for mid, g in df25.groupby("molecule_id", sort=False):
            ms = str(mid)
            if ms[:14] not in jn_excl:
                continue
            smis = g["smiles"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(np.int64)
            specs = parse_raw_specs(np_specs_map.get(ms, []))
            if not specs:
                continue
            uniq_smis.update(smis)
            self.items.append(dict(
                mid=ms, smis=smis, lbls=lbls, specs=specs,
                pol=str(g["polarity"].iloc[0]),
                mw=float(g["exact_mass"].median()),
                v10=np.array([float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis]),
                v9=np.array([float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis]),
                v12=np.array([float(v12_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            ))

        self.rec_cache = {}
        u_list = sorted(uniq_smis)
        with ProcessPoolExecutor(max_workers=12) as ex:
            for s, rec in zip(u_list, ex.map(smiles_to_graph_and_cleavage_v14, u_list, chunksize=64)):
                if rec is not None:
                    rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
                    self.rec_cache[s] = rec
        print(f"[NP246StrictV14Eval] Ready in {time.time()-t0:.1f}s | strict202={len(self.items)}, graphs={len(self.rec_cache)}", flush=True)

    @torch.inference_mode()
    def evaluate(self, model: S36V14Depth3FwdXL, device: torch.device) -> tuple[dict, dict[str, dict[str, float]]]:
        model.eval()
        t0 = time.time()

        def _z(a):
            a = np.asarray(a, dtype=np.float64); m = np.isfinite(a)
            if m.sum() < 2 or a[m].std() < 1e-8: return np.zeros_like(a)
            o = np.zeros_like(a); o[m] = (a[m] - a[m].mean()) / a[m].std(); return o

        def _rr(a, lb):
            p = np.flatnonzero(lb == 1)
            if not len(p): return 0.0, 999
            ti = int(p[0]); sv = float(a[ti]) if np.isfinite(a[ti]) else -1e9
            rk = 1 + int(np.sum(np.isfinite(a) & (a > sv)))
            return (1.0 / rk if rk <= 25 else 0.0), rk

        scores_by_mid = {}
        m_solo = m_v12 = m_e3 = m_e4 = m_e4_w25 = t1_solo = 0.0
        m_mw450 = m_mw650 = m_pos = m_neg = 0.0
        n_hit = n_mw450 = n_mw650 = n_pos = n_neg = 0
        c_v12, c_v10 = [], []

        for it in self.items:
            ms = it["mid"]; smis = it["smis"]
            recs = [self.rec_cache.get(s) for s in smis]
            v_ix = [i for i, r in enumerate(recs) if r is not None]
            sc = np.full(len(smis), np.nan, dtype=np.float64)
            if v_ix and it["specs"]:
                sub = [recs[i] for i in v_ix]
                K = len(sub)
                mb = _collate_parsed_recs(sub, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    H, g_mol, adj = model.encode_graphs(
                        mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                        mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
                    )
                atom_elem = mb["atom_cat"][:, :, 0]

                cgroups = defaultdict(list)
                for sp in it["specs"]:
                    _, _, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t = sp
                    cgroups[(aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, int(ce_kn > 0.5), round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1), round(is_t, 1))].append(sp)

                acc = np.zeros(K, dtype=np.float64)
                n_sp = 0
                for (aid, ad_s, pol_i, ce_r, ckn_i, cs_r, st_i, pr_r, t_val), g_sps in cgroups.items():
                    _, ch_act_np = get_ion_channel_offsets_28(ad_s, pol_i)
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
                    for sp in g_sps:
                        mz, it_sp, prec = sp[0], sp[1], sp[2]
                        for ci, r in enumerate(sub):
                            fn = r["n_frags"]
                            if fn == 0: continue
                            _, c75, _, _ = score_forward_v14_28ch(
                                mz, it_sp, prec, pol_i, ad_s,
                                r["frag_mass"], fg_np[ci, :fn, :], pred_np[ci, :fn, :],
                            )
                            acc[ci] += c75
                        n_sp += 1
                if n_sp > 0:
                    acc /= float(n_sp)
                    for ci, oi in enumerate(v_ix):
                        sc[oi] = float(acc[ci])
            scores_by_mid[ms] = {s: float(v) for s, v in zip(smis, sc) if np.isfinite(v)}

            for ref_a, cl in ((it["v12"], c_v12), (it["v10"], c_v10)):
                ok = np.isfinite(sc) & np.isfinite(ref_a)
                if ok.sum() >= 5:
                    r = spearmanr(sc[ok], ref_a[ok]).statistic
                    if np.isfinite(r): cl.append(float(r))

            if it["lbls"].sum() == 0:
                continue
            n_hit += 1
            r14, rk14 = _rr(sc, it["lbls"])
            r12, _ = _rr(it["v12"], it["lbls"])
            e3 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"])) / 3.0
            e4 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"]) + _z(sc)) / 4.0
            e4_25 = 0.75 * _z(e3) + 0.25 * _z(sc)
            re3, _ = _rr(e3, it["lbls"])
            re4, _ = _rr(e4, it["lbls"])
            re4_25, _ = _rr(e4_25, it["lbls"])
            m_solo += r14; t1_solo += (1.0 if rk14 == 1 else 0.0)
            m_v12 += r12; m_e3 += re3; m_e4 += re4; m_e4_w25 += re4_25
            if it["mw"] >= 450.0: m_mw450 += r14; n_mw450 += 1
            if it["mw"] >= 650.0: m_mw650 += r14; n_mw650 += 1
            if it["pol"] in ("positive", "pos"): m_pos += r14; n_pos += 1
            if it["pol"] in ("negative", "neg", "both"): m_neg += r14; n_neg += 1

        return {
            "n_hit": n_hit,
            "v14_solo": round(m_solo / max(1, n_hit), 5),
            "v14_t1": round(t1_solo / max(1, n_hit), 4),
            "v12_ref": round(m_v12 / max(1, n_hit), 5),
            "ens3_ref": round(m_e3 / max(1, n_hit), 5),
            "ens4_eq": round(m_e4 / max(1, n_hit), 5),
            "d_ens4_eq": round((m_e4 - m_e3) / max(1, n_hit), 5),
            "d_ens4_w25": round((m_e4_w25 - m_e3) / max(1, n_hit), 5),
            "v14_mw450": round(m_mw450 / max(1, n_mw450), 5),
            "v14_mw650": round(m_mw650 / max(1, n_mw650), 5),
            "v14_pos": round(m_pos / max(1, n_pos), 5),
            "v14_neg_both": round(m_neg / max(1, n_neg), 5),
            "corr_v12": round(float(np.mean(c_v12)) if c_v12 else 0.0, 4),
            "corr_v10": round(float(np.mean(c_v10)) if c_v10 else 0.0, 4),
            "eval_s": round(time.time() - t0, 1),
        }, scores_by_mid


def save_ckpt_fp16(path: Path, model: S36V14Depth3FwdXL, step: int, metrics: dict) -> str:
    sd = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "state_dict": sd, "step": step, "metrics": metrics}, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/s36_v14_depth3_28ch_clean_s42")
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--gnn_layers", type=int, default=8)
    ap.add_argument("--comp_layers", type=int, default=5)
    ap.add_argument("--total_steps", type=int, default=36000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--gen_bs", type=int, default=96)
    ap.add_argument("--iso_bs", type=int, default=16)
    ap.add_argument("--iso_k", type=int, default=4)
    ap.add_argument("--iso_start_step", type=int, default=2000)
    ap.add_argument("--iso_weight", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--ema_decay", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--full_train", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.total_steps = 40
        args.eval_every = 20
        args.iso_start_step = 15

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    store = FourWayZeroLeakV14Store(skip_4way_scaf_for_smoke=args.smoke, full_train=args.full_train)
    evaluator = None if args.full_train else NP246StrictV14Evaluator()

    cfg = dict(d_model=args.d_model, gnn_layers=args.gnn_layers, comp_layers=args.comp_layers, n_heads=8, dropout=0.10)
    model = S36V14Depth3FwdXL(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[S36-V14-Depth3-28ch-XL] params={n_params/1e6:.2f}M d={args.d_model} gnn={args.gnn_layers} comp={args.comp_layers} "
        f"F<=256 ch=28 steps={args.total_steps} gen_bs={args.gen_bs} iso={args.iso_bs}x{args.iso_k} "
        f"(w={args.iso_weight}@{args.iso_start_step}) lr={args.lr}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    warmup = min(1500, max(10, args.total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    offs_t = model.adduct_offs
    acts_t = model.adduct_acts

    best_sel = -1.0
    history = []
    t0 = time.time()
    acc = defaultdict(float)
    acc_n = 0

    for step in range(1, args.total_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        gb = store.sample_v12_gen_batch(args.gen_bs, rng, device, tims_drop_prob=0.10)
        ch_act = acts_t[gb["aid"].clamp(0, N_ADDUCTS - 1), (gb["pol"] > 0).long()]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, g_mol, adj = model.encode_graphs(
                gb["atom_cat"], gb["atom_num"], gb["a_valid"],
                gb["edge_src"], gb["edge_dst"], gb["edge_cat"], gb["edge_cost"], gb["edge_valid"],
                edge_drop=0.05,
            )
            cond = model.encode_condition(
                gb["aid"], gb["ce_mean"], gb["ce_known"], gb["ce_span"],
                gb["is_stepped"], gb["pol"], gb["is_tims"], gb["prec_mz"].float(),
            )
            pred_sq, fg = model.predict_from_graph_tokens(
                H, gb["a_valid"], g_mol, adj, gb["atom_cat"][:, :, 0],
                gb["m_ret"], gb["frag_feat"], gb["f_valid"], cond, ch_act,
            )
        c05, c75, c10, ent, has_sig = coalesced_spectral_metrics_gpu(
            pred_sq, fg, gb["f_mass"], gb["aid"], gb["pol"], gb["prec_mz"],
            gb["obs_mz"], gb["obs_it"], gb["obs_valid"], offs_t,
        )
        den = has_sig.sum().clamp_min(1.0)
        l_c05 = ((1.0 - c05) * has_sig).sum() / den
        l_c10 = ((1.0 - c10) * has_sig).sum() / den
        l_ent = ((1.0 - ent) * has_sig).sum() / den
        loss_gen = 0.30 * l_c05 + 0.35 * l_c10 + 0.35 * l_ent
        loss = loss_gen

        iso_val = 0.0
        iso_acc = 0.0
        if args.iso_weight > 0.0 and step >= args.iso_start_step:
            ramp = min(1.0, (step - args.iso_start_step + 1) / float(max(10, 2000 if not args.smoke else 20)))
            ib, cand_valid, targets = store.sample_v12_iso_batch(args.iso_bs, args.iso_k, rng, device)
            ch_act_i = acts_t[ib["aid"].clamp(0, N_ADDUCTS - 1), (ib["pol"] > 0).long()]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                Hi, gi_mol, adji = model.encode_graphs(
                    ib["atom_cat"], ib["atom_num"], ib["a_valid"],
                    ib["edge_src"], ib["edge_dst"], ib["edge_cat"], ib["edge_cost"], ib["edge_valid"],
                    edge_drop=0.05,
                )
                condi = model.encode_condition(
                    ib["aid"], ib["ce_mean"], ib["ce_known"], ib["ce_span"],
                    ib["is_stepped"], ib["pol"], ib["is_tims"], ib["prec_mz"].float(),
                )
                pred_i, fgi = model.predict_from_graph_tokens(
                    Hi, ib["a_valid"], gi_mol, adji, ib["atom_cat"][:, :, 0],
                    ib["m_ret"], ib["frag_feat"], ib["f_valid"], condi, ch_act_i,
                )
            _, c75_i, _, _, sig_i = coalesced_spectral_metrics_gpu(
                pred_i, fgi, ib["f_mass"], ib["aid"], ib["pol"], ib["prec_mz"],
                ib["obs_mz"], ib["obs_it"], ib["obs_valid"], offs_t,
            )
            sc_i = c75_i.view(args.iso_bs, args.iso_k)
            sig_pos = sig_i.view(args.iso_bs, args.iso_k)[:, 0]
            logits_i = sc_i.masked_fill(~cand_valid, -1e4) / 0.10
            l_ce = (F.cross_entropy(logits_i, targets, reduction="none") * sig_pos).sum() / sig_pos.sum().clamp_min(1.0)
            pos_s = sc_i[:, 0]
            neg_s = sc_i[:, 1:].masked_fill(~cand_valid[:, 1:], -1e4).max(dim=1).values
            l_mar = (F.softplus((neg_s - pos_s + 0.05) / 0.08) * sig_pos).sum() / sig_pos.sum().clamp_min(1.0)
            loss_iso = 0.5 * l_ce + 0.5 * l_mar
            loss = loss + (args.iso_weight * ramp) * loss_iso
            iso_val = float(loss_iso.item())
            iso_acc = float(((sc_i.argmax(dim=1) == 0).float() * sig_pos).sum().item() / sig_pos.sum().clamp_min(1.0).item())

        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}; skipping!", flush=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        d_ema = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.mul_(d_ema).add_(p_m, alpha=1.0 - d_ema)

        acc["loss"] += float(loss.item())
        acc["gen"] += float(loss_gen.item())
        acc["c75"] += float((c75 * has_sig).sum().item() / den.item())
        acc["ent"] += float((ent * has_sig).sum().item() / den.item())
        acc["iso"] += iso_val
        acc["iso_acc"] += iso_acc
        acc_n += 1

        log_int = 20 if args.smoke else 500
        if step % log_int == 0 or step == 1:
            el_m = (time.time() - t0) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[step {step:5d}/{args.total_steps}] lr={sched.get_last_lr()[0]:.2e} "
                f"loss={acc['loss']/acc_n:.4f} gen={acc['gen']/acc_n:.4f} c75={acc['c75']/acc_n:.4f} "
                f"ent={acc['ent']/acc_n:.4f} iso={acc['iso']/acc_n:.4f} iso_t1={acc['iso_acc']/acc_n:.3f} "
                f"vram={vram:.1f}G el={el_m:.1f}m",
                flush=True,
            )
            acc.clear()
            acc_n = 0

        if evaluator is not None and (step % args.eval_every == 0 or step == args.total_steps):
            ev, sc_map = evaluator.evaluate(ema_model, device)
            ev["step"] = step
            ev["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            history.append(ev)
            print(f"  >>> EMA VAL@{step} (0%-leak STRICT202): {json.dumps(ev)}", flush=True)
            sel = 0.50 * ev["v14_solo"] + 0.50 * ev["ens4_eq"]
            if sel > best_sel:
                best_sel = sel
                sha = save_ckpt_fp16(out_dir / "best_v14_ema.pt", ema_model, step, ev)
                print(
                    f"  *** NEW BEST V14_EMA (sel={sel:.5f}, solo={ev['v14_solo']:.5f}, ens4={ev['ens4_eq']:.5f}, "
                    f"d4={ev['d_ens4_eq']:+.5f}, mw450={ev['v14_mw450']:.5f}, corr12={ev['corr_v12']}) sha={sha[:12]}",
                    flush=True,
                )
                rows = [{"molecule_id": m, "smiles": s, "v14_c75": v} for m, d in sc_map.items() for s, v in d.items()]
                pd.DataFrame(rows).to_parquet(out_dir / "np246_v14_best_scores.parquet", index=False)
            if step in (24000, 30000) and step < args.total_steps:
                sha_s = save_ckpt_fp16(out_dir / f"ckpt_ema_step{step}.pt", ema_model, step, ev)
                print(f"  *** SAVED SWA SNAPSHOT (ckpt_ema_step{step}.pt) sha={sha_s[:12]}", flush=True)
            if step == args.total_steps:
                rows_f = [{"molecule_id": m, "smiles": s, "v14_c75": v} for m, d in sc_map.items() for s, v in d.items()]
                pd.DataFrame(rows_f).to_parquet(out_dir / "np246_v14_final_scores.parquet", index=False)
            (out_dir / "train_history.json").write_text(json.dumps({
                "args": vars(args), "cfg": cfg, "n_params": n_params, "best_sel": round(best_sel, 5), "history": history
            }, indent=2))
        elif evaluator is None and (step in (args.iso_start_step, 24000, 30000) or step == args.total_steps):
            tag_f = f"ckpt_ema_step{step}.pt" if step < args.total_steps else "final_v14_ema.pt"
            sha = save_ckpt_fp16(out_dir / tag_f, ema_model, step, {"step": step, "full_train": True})
            print(f"  *** SAVED FULL-TRAIN EMA ({tag_f}) sha={sha[:12]}", flush=True)

    if evaluator is not None:
        sha_f = save_ckpt_fp16(out_dir / "final_v14_ema.pt", ema_model, args.total_steps, history[-1] if history else {})
        print(f"  *** SAVED FINAL EMA sha={sha_f[:12]}", flush=True)
    else:
        (out_dir / "train_meta.json").write_text(json.dumps({
            "args": vars(args), "cfg": cfg, "n_params": n_params,
            "full_train": True, "train_mols": len(store.train_mols), "clean_iso_groups": len(store.clean_iso_groups),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }, indent=2))
    print(f"[S36-V14-Depth3-28ch-XL] COMPLETE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
