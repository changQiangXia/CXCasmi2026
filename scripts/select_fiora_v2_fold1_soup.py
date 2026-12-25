#!/usr/bin/env python3
"""Strict Fold-1 Dev Selection for Bet A `FIORA-timsTOF-v2` (Stage-1 / Stage-2 / Linear Trajectory Soups).
NEVER touches Fold-0, NP250, or P_CB!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import load_fiora_bundle
from fiora_timstof_core import set_pure_fp32_determinism
from src.finetune_fiora_v2_curriculum import (
    FIORA_ROOT,
    SITE_DIR,
    V1_COLD_SEED42,
    V2_ROOT,
    Fold1V2DevEvaluator,
)


def load_sd(p: Path) -> dict[str, torch.Tensor]:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    return ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck


def make_soup(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor], wa: float) -> dict[str, torch.Tensor]:
    wb = 1.0 - wa
    return {
        k: (wa * sd_a[k].float() + wb * sd_b[k].float()).to(sd_b[k].dtype) if sd_b[k].is_floating_point() else sd_b[k]
        for k in sd_b
    }


def main() -> None:
    set_pure_fp32_determinism(42)
    bundle = load_fiora_bundle(FIORA_ROOT, SITE_DIR, device="cuda", state_pt=None)
    model = bundle["model"]
    ev = Fold1V2DevEvaluator(bundle, V2_ROOT / "manifest_f1_dev_extra.parquet", num_workers=10)

    sd_v1 = load_sd(V1_COLD_SEED42)
    model.load_state_dict(sd_v1, strict=True)
    r_v1, rr_v1 = ev.evaluate(model, baseline_rrs=None)
    ec1 = r_v1["extra_cells"]
    print(
        f"[V1_ColdSeed42   ] M={r_v1['M_fold1_step']:.5f} comp={r_v1['composite_fold1']:.5f} ent={r_v1['macro_ent_extra']:.4f} kl={r_v1['macro_kl_extra']:.4f} | "
        f"PH={r_v1['panels']['P_HARD']['mrr']:.5f} P2={r_v1['panels']['P_2K']['mrr']:.5f} | "
        f"NP_kl=({ec1['NP_lib_[M+H]+']['kl']:.3f}/{ec1['NP_lib_[M-H]-']['kl']:.3f}) "
        f"TS_kl=({ec1['timsTOF_step_[M+H]+']['kl']:.3f}/{ec1['timsTOF_step_[M-H]-']['kl']:.3f})",
        flush=True,
    )

    sd_s1 = load_sd(V2_ROOT / "stage1_all_seed42/stage1_all_ep2_ema_state.pt")
    sd_s2_r = load_sd(V2_ROOT / "stage2_timstof_seed42/stage2_timstof_ep3_state.pt")
    sd_s2_e = load_sd(V2_ROOT / "stage2_timstof_seed42/stage2_timstof_ep3_ema_state.pt")

    cands = [
        ("S1_ep2_EMA", sd_s1),
        ("S2_ep3_RAW", sd_s2_r),
        ("S2_ep3_EMA", sd_s2_e),
        ("Soup_25S1_75S2R", make_soup(sd_s1, sd_s2_r, 0.25)),
        ("Soup_50S1_50S2R", make_soup(sd_s1, sd_s2_r, 0.50)),
        ("Soup_75S1_25S2R", make_soup(sd_s1, sd_s2_r, 0.75)),
        ("Soup_35S1_65S2E", make_soup(sd_s1, sd_s2_e, 0.35)),
        ("Soup_50S1_50S2E", make_soup(sd_s1, sd_s2_e, 0.50)),
    ]

    out = {"V1_ColdSeed42": r_v1}
    for name, sd in cands:
        model.load_state_dict(sd, strict=True)
        r, _ = ev.evaluate(model, baseline_rrs=rr_v1)
        ec = r["extra_cells"]
        out[name] = r
        print(
            f"[{name:16s}] M={r['M_fold1_step']:.5f} comp={r['composite_fold1']:.5f} ent={r['macro_ent_extra']:.4f} kl={r['macro_kl_extra']:.4f} | "
            f"PH={r['panels']['P_HARD']['mrr']:.5f} P2={r['panels']['P_2K']['mrr']:.5f} | "
            f"NP_kl=({ec['NP_lib_[M+H]+']['kl']:.3f}/{ec['NP_lib_[M-H]-']['kl']:.3f}) "
            f"TS_kl=({ec['timsTOF_step_[M+H]+']['kl']:.3f}/{ec['timsTOF_step_[M-H]-']['kl']:.3f}) | "
            f"vsV1={r['comb_boot_vs_v1']['delta']:+.5f}(p={r['comb_boot_vs_v1']['p_gt0']:.3f})",
            flush=True,
        )
        if name.startswith("Soup_"):
            torch.save(sd, V2_ROOT / f"stage2_timstof_seed42/{name.lower()}_state.pt")

    out_path = V2_ROOT / "fold1_soup_selection.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf8")
    print("Saved ->", out_path, flush=True)


if __name__ == "__main__":
    main()
