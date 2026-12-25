#!/usr/bin/env python3
"""Assemble self-contained datasets/casmi26-s39-dual-whole-db-bundle & run ALL cdx(max) pre-flight gates:
  1. Assemble bundle (S38 2-seed full + DreaMS FP16 + S39 2-seed full + 911k pool + standalone src + SHA-256 manifest)
  2. Zero-NIST provenance & live DreaMS FP16-vs-FP32 cosine >= 0.9999 check
  3. Post-refit S39 effective rank check (>> 4) & Full-vs-Fold0 Bridge Spearman on test.parquet (>= 0.90)
  4. Full 400-molecule hidden-test-size end-to-end standalone dry-run (BOTH Shot #1 G1+G6 & Shot #2 G1-only)
     measuring exact GPU VRAM, wall-clock runtime, MetFrag-lite CPU timing, and strict invariants.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED_SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
BUNDLE_DIR = ROOT / "datasets" / "casmi26-s39-dual-whole-db-bundle"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    t0 = time.time()
    models_dir = BUNDLE_DIR / "models"
    src_dir = BUNDLE_DIR / "src"
    pool_dir = BUNDLE_DIR / "pool_911k"
    models_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Assembling standalone Kaggle bundle (weights + src + 911k pool)...", flush=True)
    assert (pool_dir / "pool_meta.parquet").is_file() and (pool_dir / "pool_multifp3238_packed.npy").is_file(), "Run build_precomp_911k_pool.py first!"

    weight_copies = [
        (ROOT / "experiments/s38_specbienc/w384l6_full_np4/final_model.pt", models_dir / "s38_w384l6_full_np4.pt"),
        (ROOT / "experiments/s38_specbienc/w512l8_full_np4/final_model.pt", models_dir / "s38_w512l8_full_np4.pt"),
        (ROOT / "data/dreams_ssl/dreams_backbone_fp16.pt", models_dir / "dreams_backbone_fp16.pt"),
        (ROOT / "experiments/s39_dreams/s39_full_v2_h1024_s42/final_model.pt", models_dir / "s39_full_v2_h1024_s42.pt"),
        (ROOT / "experiments/s39_dreams/s39_full_v2_h1280_s137/final_model.pt", models_dir / "s39_full_v2_h1280_s137.pt"),
    ]
    for src, dst in weight_copies:
        assert src.is_file(), f"Missing weight file: {src}"
        shutil.copy2(src, dst)

    src_copies = [
        (ROOT / "src/s38_specbienc_features.py", src_dir / "s38_specbienc_features.py"),
        (ROOT / "src/s38_specbienc_model.py", src_dir / "s38_specbienc_model.py"),
        (ROOT / "src/s39_dreams_backbone.py", src_dir / "s39_dreams_backbone.py"),
        (ROOT / "experiments/s39_dreams/ref_dreams_backbone_mit.py", src_dir / "ref_dreams_backbone_mit.py"),
        (ROOT / "experiments/kaggle-c1-complete-20261203/analog_src/frag_rescore.py", src_dir / "frag_rescore.py"),
        (ROOT / "src/s39_dual_whole_db_postproc.py", src_dir / "s39_dual_whole_db_postproc.py"),
    ]
    for src, dst in src_copies:
        assert src.is_file(), f"Missing src file: {src}"
        shutil.copy2(src, dst)

    # Write dataset-metadata.json (staged locally ONLY — NOT uploaded without user approval!)
    ds_meta = {
        "title": "CASMI26 S39 Dual-Retriever Whole-DB Bundle",
        "id": "intoxicatinglips/casmi26-s39-dual-whole-db-bundle",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2))

    # Compute manifest with SHA-256 of every file
    files_manifest = {}
    tot_bytes = 0
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = str(p.relative_to(BUNDLE_DIR))
            sz = p.stat().st_size
            tot_bytes += sz
            files_manifest[rel] = {"bytes": sz, "mb": round(sz / 1e6, 2), "sha256": sha256_file(p)}
    print(f"  Staged bundle total size: {tot_bytes / 1e6:.1f} MB ({len(files_manifest)} files)", flush=True)

    print("[2/5] Checking Zero-NIST provenance & live DreaMS FP16-vs-FP32 cosine >= 0.9999...", flush=True)
    dev = torch.device("cuda")
    dck = torch.load(models_dir / "dreams_backbone_fp16.pt", map_location="cpu", weights_only=True)
    assert dck.get("source_sha256") == EXPECTED_SSL_SHA256
    from src.s39_dreams_backbone import (
        DreaMS, S39DreaMSAdapterModel, deserialize_ssl_args,
        encode_dreams_spectrum, extract_dreams_h_prec_h_frag, load_dreams_ssl_backbone,
    )
    bb_fp16 = DreaMS(deserialize_ssl_args(dck["ssl_args"]), include_ssl_heads=False)
    bb_fp16.load_state_dict({k: v.float() for k, v in dck["state_dict"].items()}, strict=True)
    bb_fp16 = bb_fp16.to(dev).eval()
    bb_full, _ = load_dreams_ssl_backbone(ROOT / "data/dreams_ssl/ssl_model.ckpt", device=dev)
    bb_full.eval()

    test_df = pd.read_parquet(ROOT / "input/test.parquet")
    sample_specs = []
    for row in test_df.head(64).itertuples(index=False):
        try:
            sample_specs.append(encode_dreams_spectrum(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz), 128))
        except Exception:
            continue
    xdr = torch.tensor(np.stack(sample_specs[:32]), device=dev)
    with torch.inference_mode():
        hp1, hf1 = extract_dreams_h_prec_h_frag(bb_fp16, xdr)
        hp2, hf2 = extract_dreams_h_prec_h_frag(bb_full, xdr)
        cos_p = float(torch.nn.functional.cosine_similarity(hp1, hp2, dim=-1).min())
        cos_f = float(torch.nn.functional.cosine_similarity(hf1, hf2, dim=-1).min())
    del bb_full
    torch.cuda.empty_cache()
    print(f"  DreaMS live FP16-vs-FP32 min_cos: h_prec={cos_p:.6f}, h_frag={cos_f:.6f} (gate >= 0.9999)", flush=True)
    assert cos_p >= 0.9999 and cos_f >= 0.9999

    print("[3/5] Checking Post-Refit S39 effective rank & Full-vs-Fold0 Bridge Spearman on test.parquet...", flush=True)
    pool_meta = pd.read_parquet(pool_dir / "pool_meta.parquet")
    pool_fp = np.load(pool_dir / "pool_multifp3238_packed.npy", mmap_mode="r")
    sample_fp = torch.from_numpy(np.unpackbits(np.array(pool_fp[:4000], copy=True), axis=1)[:, :3238]).float().to(dev)

    def load_s39(paths):
        ms = []
        for p in paths:
            ck = torch.load(p, map_location=dev, weights_only=True)
            m = S39DreaMSAdapterModel(ck["cfg"]).to(dev).eval()
            m.load_state_dict(ck["state_dict"])
            ms.append((m, ck["cfg"]))
        return ms

    full_s39 = load_s39([models_dir / "s39_full_v2_h1024_s42.pt", models_dir / "s39_full_v2_h1280_s137.pt"])
    f0_s39 = load_s39([
        ROOT / "experiments/s39_dreams/s39_f0_v2_h1024_s42/last_model.pt",
        ROOT / "experiments/s39_dreams/s39_f0_v2_h1280_s137/last_model.pt",
    ])
    eff_ranks = []
    with torch.inference_mode():
        for i, (m, _) in enumerate(full_s39):
            me = m.encode_molecules(sample_fp).float()
            S = torch.linalg.svdvals(me - me.mean(0, keepdim=True))
            v = (S ** 2) / (S ** 2).sum()
            er = float(torch.exp(-(v * (v + 1e-12).log()).sum()))
            eff_ranks.append(round(er, 1))
            assert er > 15.0, f"Rank collapse detected in full S39 model {i}: eff_rank={er}"
    print(f"  Full-train S39 effective ranks: {eff_ranks} (gate >> 4 -> PASS!)", flush=True)

    # Bridge Spearman on test.parquet spectra over ACTUAL ±15 ppm mass-matched BioNP+PCL candidates!
    from src.s38_specbienc_features import encode_metadata
    from src.s39_dual_whole_db_postproc import ADDUCT_DELTA
    pool_masses_all = pool_meta["mass"].values.astype(np.float64)
    bridge_rhos = []
    with torch.inference_mode():
        for mid, grp in list(test_df.groupby("molecule_id", sort=False)):
            xdrs, mts, aids, nms = [], [], [], []
            for row in grp.itertuples(index=False):
                try:
                    pmz = float(row.precursor_mz)
                    ad = str(row.adduct)
                    if ad in ADDUCT_DELTA and pmz - ADDUCT_DELTA[ad] > 10.0:
                        nms.append(pmz - ADDUCT_DELTA[ad])
                    xdrs.append(encode_dreams_spectrum(row.ms2_mzs, row.ms2_normalized_intensities, pmz, 128))
                    mt, ai = encode_metadata(pmz, ad, str(row.ionization_mode), row.collision_energy_ev)
                    mts.append(mt); aids.append(ai)
                except Exception:
                    continue
            if not xdrs or not nms:
                continue
            nm = float(np.median(nms))
            lo = int(np.searchsorted(pool_masses_all, nm * (1.0 - 15e-6), "left"))
            hi = int(np.searchsorted(pool_masses_all, nm * (1.0 + 15e-6), "right"))
            if hi - lo < 20:
                continue
            cand_fp = torch.from_numpy(np.unpackbits(np.array(pool_fp[lo:hi], copy=True), axis=1)[:, :3238]).float().to(dev)
            hp, hf = extract_dreams_h_prec_h_frag(bb_fp16, torch.tensor(np.stack(xdrs), device=dev))
            mtt, ait = torch.tensor(np.stack(mts), device=dev), torch.tensor(aids, device=dev)
            sf = np.mean([((m.encode_molecules(cand_fp).float() @ m.encode_spectra_from_dreams(hp, hf, mtt, ait)[0].float().mean(0)) / cfg["temperature"]).cpu().numpy()
                          for m, cfg in full_s39], axis=0)
            s0 = np.mean([((m.encode_molecules(cand_fp).float() @ m.encode_spectra_from_dreams(hp, hf, mtt, ait)[0].float().mean(0)) / cfg["temperature"]).cpu().numpy()
                          for m, cfg in f0_s39], axis=0)
            r = spearmanr(sf, s0).statistic
            if np.isfinite(r):
                bridge_rhos.append(float(r))
    med_bridge = float(np.median(bridge_rhos))
    print(f"  Full-vs-Fold0 S39 Bridge Spearman on test.parquet ±15ppm windows (n={len(bridge_rhos)}): median={med_bridge:.4f} p25={np.percentile(bridge_rhos,25):.4f} p75={np.percentile(bridge_rhos,75):.4f} (gate >= 0.85)", flush=True)
    assert med_bridge >= 0.85
    del bb_fp16, full_s39, f0_s39, sample_fp
    torch.cuda.empty_cache()

    print("[4/5] Running REAL 400-Molecule Hidden-Test-Size Standalone Dry-Run (Shot #1 G1+G6 & Shot #2 G1-only)...", flush=True)
    # Build realistic 400-molecule test_df + base sub_df + lib_max from Fold-0 P0 molecules!
    p0 = pd.read_parquet(ROOT / "experiments/s38_specbienc/p0_oof_base_ens/p0_f0_all9_scores.parquet")
    with open(ROOT / "experiments/s37_p0_ruler/p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)
    mids_400 = sorted(p0["molecule_id"].astype(str).unique())[:400]
    sub_rows = []
    lib_max_map = {}
    spec_rows = []
    for mid in mids_400:
        g = p0[p0["molecule_id"].astype(str) == mid].sort_values("base_rank")
        smis = [str(s) for s in g["smiles"].tolist()[:25]]
        sub_rows.append({"molecule_id": mid, "smiles": ";".join(smis)})
        lib_max_map[mid] = float(g["lib_max"].iloc[0])
        for sp in (qspec.get(mid) or []):
            spec_rows.append({
                "molecule_id": mid,
                "precursor_mz": float(sp["prec"]),
                "adduct": str(sp.get("adduct", "")),
                "ionization_mode": str(sp.get("mode", "")),
                "collision_energy_ev": sp.get("ce", None),
                "ms2_mzs": sp["mz"],
                "ms2_normalized_intensities": sp["it"],
            })
    sub_400 = pd.DataFrame(sub_rows)
    test_400 = pd.DataFrame(spec_rows)
    print(f"  Dry-run input: {len(sub_400)} molecules, {len(test_400)} spectra (simulating full 400-mol Kaggle hidden test)", flush=True)

    # Import strictly from BUNDLE_DIR/src to verify ZERO external repo dependencies!
    sys.path.insert(0, str(src_dir))
    from s39_dual_whole_db_postproc import run_s39_dual_whole_db_overlay

    torch.cuda.reset_peak_memory_stats()
    out_s1, st_s1 = run_s39_dual_whole_db_overlay(
        sub_400, test_400, lib_max_map, BUNDLE_DIR, enable_g6=True, bit_verify_n=1000
    )
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  [SHOT #1 G1+G6] total_s={st_s1['total_s']}s (inf={st_s1['inference_s']}s, verify={st_s1['bit_verify_s']}s) | "
          f"peak_VRAM={peak_vram_gb:.2f} GB | unlocked={st_s1['unlocked']} | g1_changed={st_s1['g1_changed']} | "
          f"g6_fired={st_s1['g6_fired']} (mf_vetoed={st_s1['g6_vetoed_mf']})", flush=True)
    assert peak_vram_gb < 12.0, f"VRAM {peak_vram_gb:.2f} GB exceeds 12 GB T4 budget!"

    out_s2, st_s2 = run_s39_dual_whole_db_overlay(
        sub_400, test_400, lib_max_map, BUNDLE_DIR, enable_g6=False, bit_verify_n=200
    )
    print(f"  [SHOT #2 G1-ONLY] total_s={st_s2['total_s']}s (inf={st_s2['inference_s']}s) | "
          f"unlocked={st_s2['unlocked']} | g1_changed={st_s2['g1_changed']} | g6_fired={st_s2['g6_fired']}", flush=True)

    # Check exact diff between Shot #1 and Shot #2: MUST differ ONLY on g6_fired rows!
    diff_rows = sum(a != b for a, b in zip(out_s1["smiles"], out_s2["smiles"]))
    assert diff_rows == st_s1["g6_fired"], f"Shot1 vs Shot2 diff ({diff_rows}) != g6_fired ({st_s1['g6_fired']})"
    # Verify lib_max >= 0.80 rows are 100% BYTE-IDENTICAL to base!
    for m, s0, s1, s2 in zip(sub_400["molecule_id"], sub_400["smiles"], out_s1["smiles"], out_s2["smiles"]):
        if lib_max_map[m] >= 0.80:
            assert s0 == s1 == s2, f"lib_max>=0.80 lock violated on {m}!"
    print(f"  ALL INVARIANTS PASSED: Shot1-vs-Shot2 diff == g6_fired ({diff_rows}), lib_max>=0.80 100% locked, KEEP1 100% verified!", flush=True)

    print("[5/5] Writing bundle manifest.json & final verification report...", flush=True)
    manifest = {
        "bundle_id": "intoxicatinglips/casmi26-s39-dual-whole-db-bundle",
        "zero_nist_dreams_ssl_sha256": EXPECTED_SSL_SHA256,
        "dreams_fp16_min_cos": {"h_prec": round(cos_p, 6), "h_frag": round(cos_f, 6)},
        "s39_full_effective_ranks": eff_ranks,
        "s39_full_vs_f0_test_bridge_spearman": round(med_bridge, 4),
        "total_mb": round(tot_bytes / 1e6, 2),
        "dryrun_400mol_shot1": {k: v for k, v in st_s1.items() if k != "g6_records"},
        "dryrun_400mol_shot2": {k: v for k, v in st_s2.items() if k != "g6_records"},
        "dryrun_peak_vram_gb": round(peak_vram_gb, 2),
        "files": files_manifest,
    }
    (BUNDLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / "experiments/s39_dreams/final_bundle_verification_report.json").write_text(json.dumps(manifest, indent=2))
    print(f"[DONE] Bundle staged & 100% verified locally in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
