#!/usr/bin/env python3
"""Evaluate frozen Fold-0 S39 (2-seed) + S38 (2-seed) on the EXACT SAME `dev_*` strata
in `fold0_timstof_eval_and_guard.npz` used by S55-DreaMS-FT, so every S55 improvement is
measured 100% apples-to-apples (NEVER touches `guard_*`!)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from src.s39_dreams_backbone import (
    DreaMS, S39DreaMSAdapterModel, deserialize_ssl_args,
    extract_dreams_h_prec_h_frag,
)
from src.s55_dreams_ft_model import build_dreams_input_l61_gpu

S19_CACHE = ROOT / "data/s19_h1p_cache"
S39_CACHE = ROOT / "data/s39_dreams_cache"
EVAL_NPZ = ROOT / "experiments/s54_breakthrough/fold0_timstof_eval_and_guard.npz"
OUT_JSON = ROOT / "experiments/s54_breakthrough/s39_frozen_baseline_on_s55_dev.json"

# Map s19 ADDUCT_VOCAB_29 ID -> s38 27-adduct ID (exact test10 alignment!)
S19_TO_S38_AID = {
    1: 1,   # [M+H]+
    2: 2,   # [M-H]-
    3: 3,   # [M+Na]+
    4: 4,   # [M+K]+
    5: 5,   # [M+NH4]+
    6: 6,   # [M+Cl]-
    7: 7,   # [M+CH2O2-H]-
    8: 17,  # [M+C2H4O2-H]-
    9: 8,   # [M-H2O+H]+
    10: 11, # [M-2H2O+H]+
    12: 12, # [M-H-H2O]-
}


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda")
    eval_data = dict(np.load(EVAL_NPZ))
    strata = ("dev_tims_all", "dev_tims_neg", "dev_all_np")

    fp_packed = np.load(S39_CACHE / "multifp_3238_packed.npy")
    fp_bits = np.unpackbits(fp_packed, axis=1)[:, :3238]
    fp_gpu = torch.from_numpy(fp_bits).to(dev)
    del fp_packed, fp_bits

    idx19 = np.load(S19_CACHE / "spec_idx.npz")
    n_spec = len(idx19["mol_idx"])
    len_ram = idx19["lengths"]
    aid19 = idx19["adduct_id"]
    mz_mm = np.memmap(S19_CACHE / "peaks_mz.bin", mode="r", dtype="<f8", shape=(n_spec, 96))
    it_mm = np.memmap(S19_CACHE / "peaks_it.bin", mode="r", dtype="<f4", shape=(n_spec, 96))
    pr_mm = np.memmap(S19_CACHE / "prec_mz.bin", mode="r", dtype="<f8", shape=(n_spec,))
    mt_mm = np.memmap(S19_CACHE / "meta.bin", mode="r", dtype="<f4", shape=(n_spec, 18))

    # Load frozen DreaMS FP16 + Fold-0 S39 (2-seed)
    bb_ck = torch.load(ROOT / "data/dreams_ssl/dreams_backbone_fp16.pt", map_location="cpu", weights_only=False)
    bb = DreaMS(deserialize_ssl_args(bb_ck["ssl_args"])).to(dev)
    bb.load_state_dict({k: v.float() for k, v in bb_ck["state_dict"].items()}, strict=True)
    bb.eval()

    s39_models = []
    for cp in [
        ROOT / "experiments/s39_dreams/s39_f0_v2_h1024_s42/best_validation_model.pt",
        ROOT / "experiments/s39_dreams/s39_f0_v2_h1280_s137/best_validation_model.pt",
    ]:
        ck = torch.load(cp, map_location=dev, weights_only=True)
        m = S39DreaMSAdapterModel(ck["cfg"]).to(dev)
        m.load_state_dict(ck["state_dict"]); m.eval()
        s39_models.append(m)

    u_mols = np.unique(np.concatenate([eval_data[f"{s}_cands"].reshape(-1) for s in strata]))
    g2l = np.full(len(fp_gpu), -1, dtype=np.int32)
    g2l[u_mols] = np.arange(len(u_mols), dtype=np.int32)
    u_t = torch.from_numpy(u_mols).to(dev, dtype=torch.long)

    mol_embs = []
    for m in s39_models:
        cs = []
        for s in range(0, len(u_t), 16384):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cs.append(m.encode_molecules(fp_gpu[u_t[s : s + 16384]].float()).float())
        mol_embs.append(torch.cat(cs, dim=0))

    res = {}
    for sname in strata:
        rows = eval_data[f"{sname}_rows"]
        owner = eval_data[f"{sname}_owner"]
        aidw = eval_data[f"{sname}_aidw"]
        cands_g = eval_data[f"{sname}_cands"]
        cands_l = torch.from_numpy(g2l[cands_g]).to(dev, dtype=torch.long)
        n_q = len(cands_g)

        hp_l, hf_l, mt4_l, aid38_l = [], [], [], []
        for s in range(0, len(rows), 256):
            r = rows[s : s + 256]
            mz_b = torch.from_numpy(np.array(mz_mm[r], copy=True)).to(dev)
            it_b = torch.from_numpy(np.array(it_mm[r], copy=True)).to(dev)
            pr_b = torch.from_numpy(np.array(pr_mm[r], copy=True)).to(dev)
            ln_b = torch.from_numpy(np.array(len_ram[r], copy=True)).to(dev)
            spec_l61, _ = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hp, hf = extract_dreams_h_prec_h_frag(bb, spec_l61)
            hp_l.append(hp.float()); hf_l.append(hf.float())

            mt18 = np.array(mt_mm[r], copy=True)
            # s39 expects meta4: [prec/1000, ce_mean, ce_known, pol]
            mt4 = np.stack([mt18[:, 0], mt18[:, 2], mt18[:, 6], mt18[:, 7]], axis=1).astype(np.float32)
            mt4_l.append(torch.from_numpy(mt4).to(dev))
            a38 = np.array([S19_TO_S38_AID.get(int(a), 0) for a in aid19[r]], dtype=np.int64)
            aid38_l.append(torch.from_numpy(a38).to(dev))

        hp_all = torch.cat(hp_l, dim=0)
        hf_all = torch.cat(hf_l, dim=0)
        mt4_all = torch.cat(mt4_l, dim=0)
        aid38_all = torch.cat(aid38_l, dim=0)
        own_t = torch.from_numpy(owner).to(dev, dtype=torch.long)
        cnt_t = torch.bincount(own_t, minlength=n_q).clamp_min(1).float().unsqueeze(-1)

        q_embs = []
        for m in s39_models:
            zs = []
            for s in range(0, len(hp_all), 1024):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z, _ = m.encode_spectra_from_dreams(hp_all[s:s+1024], hf_all[s:s+1024], mt4_all[s:s+1024], aid38_all[s:s+1024])
                zs.append(z.float())
            za = torch.cat(zs, dim=0)
            qm = torch.zeros((n_q, za.shape[1]), device=dev).index_add_(0, own_t, za) / cnt_t
            q_embs.append(F.normalize(qm, dim=-1))

        # Score 2-seed ensemble (and single seed M1)
        ranks_ens, ranks_m1 = [], []
        for b in range(0, n_q, 256):
            cl = cands_l[b : b + 256]
            sc0 = (mol_embs[0][cl] @ q_embs[0][b : b + 256, :, None]).squeeze(-1)
            sc1 = (mol_embs[1][cl] @ q_embs[1][b : b + 256, :, None]).squeeze(-1)
            sc = 0.5 * (sc0 + sc1)
            ranks_ens.append((1 + (sc[:, 1:] >= sc[:, :1]).sum(dim=1)).cpu().numpy())
            ranks_m1.append((1 + (sc0[:, 1:] >= sc0[:, :1]).sum(dim=1)).cpu().numpy())

        for tag, rks in [("s39_2seed", np.concatenate(ranks_ens)), ("s39_m1", np.concatenate(ranks_m1))]:
            rr = np.where(rks <= 25, 1.0 / rks, 0.0)
            q_w = np.bincount(owner, weights=aidw, minlength=n_q) / np.maximum(np.bincount(owner, minlength=n_q), 1)
            w_mrr = float(np.sum(rr * q_w) / np.maximum(np.sum(q_w), 1e-12))
            res.setdefault(tag, {})[sname] = {
                "n": int(n_q),
                "mrr25": round(float(rr.mean()), 4),
                "w_mrr25": round(w_mrr, 4),
                "r1": round(float((rks == 1).mean()), 4),
                "r5": round(float((rks <= 5).mean()), 4),
                "r25": round(float((rks <= 25).mean()), 4),
            }

    for tag in ("s39_m1", "s39_2seed"):
        m = res[tag]
        comp = 0.45 * m["dev_tims_all"]["w_mrr25"] + 0.30 * m["dev_tims_neg"]["w_mrr25"] + 0.25 * m["dev_all_np"]["w_mrr25"]
        res[f"{tag}_comp"] = round(comp, 4)
        print(
            f"[Frozen {tag:9s}] comp={comp:.4f} | "
            f"tims_all: wMRR={m['dev_tims_all']['w_mrr25']:.4f} R1={m['dev_tims_all']['r1']*100:.1f}% R25={m['dev_tims_all']['r25']*100:.1f}% | "
            f"tims_neg: wMRR={m['dev_tims_neg']['w_mrr25']:.4f} R1={m['dev_tims_neg']['r1']*100:.1f}% | "
            f"all_np: wMRR={m['dev_all_np']['w_mrr25']:.4f} R1={m['dev_all_np']['r1']*100:.1f}%",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
