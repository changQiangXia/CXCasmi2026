#!/usr/bin/env python3
"""Fast 3-min Clean Retrain of S37RegioSlateHead on Cached Tensors (Fixing the label_smoothing Padding Bug!).

Also tests:
  - Exact masked Listwise CE (ZERO gradient leak onto -1e4 padded slots!) + Pairwise hard-neg margin
  - Cosine warmup + EMA weights
  - Full Phase-0 Kill Gate evaluation on P0-1485 (Solo, Absent AUROC, C1 integration) & np246 STRICT_0LEAK_202!
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.pilot_s37_c3_regioslate import (
    JN_EXCL,
    OUT_DIR,
    RULER_DIR,
    build_np246_items,
    build_p0_items,
    collate_slates,
    score_slates,
    solo_mrr,
)
from src.s37_regioslate_head import S37RegioSlateHead


def masked_smooth_ce(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
    """Exact label-smoothed cross-entropy STRICTLY over valid candidates (0 weight on padded slots!)."""
    logits = logits.float().masked_fill(~valid, -1e9)
    log_p = F.log_softmax(logits, dim=-1)
    n_val = valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    # One-hot + uniform smoothing strictly over valid slots
    tgt_dist = valid.float() * (eps / n_val)
    tgt_dist.scatter_add_(1, target.unsqueeze(1), torch.full((logits.shape[0], 1), 1.0 - eps, device=logits.device))
    return -(tgt_dist * log_p.masked_fill(~valid, 0.0)).sum(dim=-1).mean()


def main() -> None:
    device = torch.device("cuda")
    t0 = time.time()

    tr_slates = torch.load(OUT_DIR / "train4k_tensors.pt", map_location="cpu", weights_only=False)
    p0_slates = torch.load(OUT_DIR / "p0_1485_tensors.pt", map_location="cpu", weights_only=False)
    np_slates = torch.load(OUT_DIR / "np246_tensors.pt", map_location="cpu", weights_only=False)

    val_slates = tr_slates[:500]
    fit_slates = tr_slates[500:]

    torch.manual_seed(42)
    np.random.seed(42)
    model = S37RegioSlateHead(
        d_align=22, d_cand=18, d=192, n_heads=6,
        peak_slate_layers=2, peak_nl_layers=2, cand_set_layers=3, dropout=0.15,
    ).to(device)
    nn.init.zeros_(model.score_head[-1].weight)
    nn.init.zeros_(model.score_head[-1].bias)
    ema = copy.deepcopy(model).eval()

    epochs = 25
    bs = 16
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(42)

    best_val = -1.0
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(fit_slates))
        rl, al, nb = 0.0, 0.0, 0
        t_ep = time.time()
        for i in range(0, len(fit_slates), bs):
            sub = [fit_slates[j] for j in perm[i : i + bs]]
            b = collate_slates(sub, device, train_aug=True, rng=rng, absent_prob=0.25)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sc, ab = model(
                    b["align_feat"], b["cand_feat"], b["anchor_z"],
                    b["pk_mz"], b["pk_int"], b["pk_valid"], b["cand_valid"], b["pk_best_expl"],
                )
                pres = b["t_pos"] >= 0
                if pres.any():
                    sc_p = sc[pres].float()
                    tp_p = b["t_pos"][pres]
                    cv_p = b["cand_valid"][pres]
                    loss_ce = masked_smooth_ce(sc_p, tp_p, cv_p, eps=0.03)
                    pos_s = sc_p.gather(1, tp_p.unsqueeze(1)).squeeze(1)
                    sc_neg = sc_p.masked_fill(~cv_p, -1e9).clone()
                    sc_neg.scatter_(1, tp_p.unsqueeze(1), -1e9)
                    hard_neg = sc_neg.max(dim=1).values
                    loss_pair = F.softplus(1.0 - (pos_s - hard_neg)).mean()
                    loss_rank = loss_ce + 0.30 * loss_pair
                else:
                    loss_rank = sc.sum() * 0.0
                loss_abs = F.binary_cross_entropy_with_logits(ab.float(), b["is_abs"], pos_weight=torch.tensor(2.0, device=device))
                loss = loss_rank + 0.35 * loss_abs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(pm, alpha=0.015)
            rl += float(loss_rank.item())
            al += float(loss_abs.item())
            nb += 1
        sched.step()

        sc_v, ab_v = score_slates(ema, val_slates, device)
        v_mrr, v_t1, _ = solo_mrr(val_slates, sc_v)
        mark = "*" if v_mrr > best_val else " "
        if ep in (1, 5, 10, 15, 20, 25) or v_mrr > best_val:
            print(f"  Ep {ep:02d}{mark} | rankL={rl/nb:.4f} absL={al/nb:.4f} | ema_val_MRR={v_mrr:.5f} T1={v_t1:.4f} ({time.time()-t_ep:.1f}s)", flush=True)
        if v_mrr > best_val:
            best_val = v_mrr
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    torch.save(dict(cfg=model.cfg, state_dict=best_sd, best_val_mrr=best_val), OUT_DIR / "best_c3_clean_v2.pt")
    ema.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    # Evaluate cleanly on P0-1485 & np246 STRICT_0LEAK_202!
    sc_p0, ab_p0 = score_slates(ema, p0_slates, device, shuffle_align=False)
    sc_p0_sh, _ = score_slates(ema, p0_slates, device, shuffle_align=True)
    sc_np, ab_np = score_slates(ema, np_slates, device, shuffle_align=False)
    sc_np_sh, _ = score_slates(ema, np_slates, device, shuffle_align=True)

    p0_c3, p0_t1, n_h = solo_mrr(p0_slates, sc_p0)
    p0_sh, p0_sht1, _ = solo_mrr(p0_slates, sc_p0_sh)
    p0_avg, p0_avt1, _ = solo_mrr(p0_slates, {r["mid"]: 0.5 * r["anchor_z"][:, 0] + 0.5 * r["anchor_z"][:, 1] for r in p0_slates})

    df_p0 = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    cls_map = df_p0.groupby("molecule_id")["true_class"].first().to_dict()
    y_all = [1 if str(cls_map[r["mid"]]) == "class3" else 0 for r in p0_slates]
    s_all = [ab_p0[r["mid"]] for r in p0_slates]
    y_23 = [1 if str(cls_map[r["mid"]]) == "class3" else 0 for r in p0_slates if str(cls_map[r["mid"]]) in ("class2", "class3")]
    s_23 = [ab_p0[r["mid"]] for r in p0_slates if str(cls_map[r["mid"]]) in ("class2", "class3")]

    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    np_st = [r for r in np_slates if r["mid"][:14] in jn_excl]
    n_c3, n_t1, nn_h = solo_mrr(np_st, sc_np)
    n_sh, _, _ = solo_mrr(np_st, sc_np_sh)
    n_av, _, _ = solo_mrr(np_st, {r["mid"]: 0.5 * r["anchor_z"][:, 0] + 0.5 * r["anchor_z"][:, 1] for r in np_st})

    print("\n" + "=" * 84)
    print(f"CLEAN V2 REGIOSLATE-HEAD RESULTS (elapsed {time.time()-t0:.1f}s)")
    print("=" * 84)
    print(f"  P0-1485 Solo (n={n_h}): Avg(V12+V14)={p0_avg:.5f}(T1={p0_avt1:.4f}) -> C3_v2={p0_c3:.5f}(T1={p0_t1:.4f}, d={p0_c3-p0_avg:+.5f}) | SHUF={p0_sh:.5f}")
    print(f"  P0 Absent AUROC: Class3 vs All={roc_auc_score(y_all, s_all):.4f} | Class3 vs Class2={roc_auc_score(y_23, s_23):.4f}")
    print(f"  np246 STRICT202 (n={nn_h}): Avg(V12+V14)={n_av:.5f} -> C3_v2={n_c3:.5f}(T1={n_t1:.4f}, d={n_c3-n_av:+.5f}) | SHUF={n_sh:.5f}")

    # Save updated P0 & np246 C3 v2 scores
    p0_items = build_p0_items()
    np_items = build_np246_items()
    p0_rows = [(r["mid"], s, float(v), float(sh), float(ab_p0[r["mid"]]))
               for r, it in zip(p0_slates, p0_items)
               for s, v, sh in zip(it["smis"], sc_p0[r["mid"]], sc_p0_sh[r["mid"]])]
    pd.DataFrame(p0_rows, columns=["molecule_id", "smiles", "c3_v2", "c3_v2_shuf", "c3_v2_abs"]).to_parquet(
        OUT_DIR / "p0_c3_v2_scores.parquet", index=False
    )
    np_rows = [(r["mid"], s, float(v), float(sh), float(ab_np[r["mid"]]))
               for r, it in zip(np_slates, np_items)
               for s, v, sh in zip(it["smis"], sc_np[r["mid"]], sc_np_sh[r["mid"]])]
    pd.DataFrame(np_rows, columns=["molecule_id", "smiles", "c3_v2", "c3_v2_shuf", "c3_v2_abs"]).to_parquet(
        OUT_DIR / "np246_c3_v2_scores.parquet", index=False
    )


if __name__ == "__main__":
    main()
