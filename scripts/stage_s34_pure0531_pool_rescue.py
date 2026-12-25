#!/usr/bin/env python3
"""Stage `S34-Pure0531-PoolRescue` Production Candidate **100% LOCALLY** (ZERO Kaggle upload/push/submit!).

Architecture:
  - `Outer[7]` (`FROZEN_B64`): **100.000% BYTE-IDENTICAL** to live-verified `0.531` `S28b`!
  - `Outer[0..42]` & `Outer[44]` (V66AG Proof Cell): **100.000% BYTE-IDENTICAL** to T4-verified GREEN `S33b`!
  - `Outer[43]`: Trusted-bootstrap loader embedding ALL verified SHA-256 hashes directly in-cell (zero
    circular manifest trust, zero `.pyc` loading) and invoking `s34_kaggle_runner.py` from `casmi26-s34-meta`.
  - Local meta dataset `kaggle_datasets/casmi26-s34-meta/` (clean, zero bytecode, total ~6.1 MB):
      * Verified `S32` + `S33` modules & signed configs
      * `s34_downstream_rescue.py` + `s34_kaggle_runner.py` + signed `s34_pool_rescue_config.json`
      * `lotus_extra_meta.parquet` (317 KB) + `lotus_extra_fp10226.npy` (5.5 MB)
  - Total serialized `.ipynb` strictly asserted `< 990,000` bytes!
  - Strictly read-only on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import shutil
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from src.s34_downstream_rescue import make_signed_rescue_config, verify_signed_rescue_config

S28B_NB = ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4/casmi26-s28b-0531-s20-g4.ipynb"
EXPECTED_S28B_SHA = "30730b244d0056d4e0d97e1416946a811128e3ac81034f637f8f683b59fd9c7b"

S33B_DIR = ROOT / "notebooks/submission/candidate-s33b-pure0531-adaptive-r1"
S33B_NB = S33B_DIR / "casmi26-s33b-pure0531-adaptive-r1.ipynb"
S33_META_DIR = ROOT / "notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-meta"

S34_META_DIR = ROOT / "kaggle_datasets/casmi26-s34-meta"
DST_DIR = ROOT / "notebooks/submission/candidate-s34-pure0531-pool-rescue"
DST_NB_NAME = "casmi26-s34-pure0531-pool-rescue.ipynb"
MAX_IPYNB_BYTES = 990_000

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
POOL_DIR = ASSETS / "casmi26-v2-pool"

# Known pinned external dataset asset SHAs (P0-3 & P0-4: 100% SHA-authenticated!)
EXTERNAL_SHAS = {
    "train_structs.parquet": "f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656",
    "pool_meta.parquet": "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0",
    "pool_fp.npy": "f02d91eeb4e2be5687ce678c199aa09a3acda1e821478372fc23fd1c7edf55e8",
    "fp_bits.npy": "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677",
    "wave10_pubchem_d2_dnx.py": "c5b19e4f86c90661869acf37a41a776cd385e1d87d8ffb98564444ddfddf7ae8",
    "s20_xphys_scores.py": "cc192776db305e1656313d606e669b3069605ce3ef0ce92b0d02034e0e93e4b5",
    "dreamsfp_d2.pt": "262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6",
    "dreamsnx_s1_15k_seed42.pt": "d0bdadc96e89abdf83f3d9ef5e61e550ac76ba9193fdc495c5d83eead444289f",
    "dreamsnx_s1_15k_seed1337.pt": "5e76330ad738f8069899c439ba6d026feab7ebaa117de26961b82a52c4361f8a",
    "s22_xphys_np384_s1.pt": "c5780fbd4e71e6e5aa13d683b47bb21eb7875d824fe8baf4762e04b4a467e0f7",
    "s22_xphys_np384_s2.pt": "2f411e17bef554e7d366c13917d407c9c6276b6977972b363d3958fa740b3a81",
    "final_v10_fwdfrag.pt": "64275fe972a2e47180866d695f7bcdc7dbbd5bb87d8fbc3f99e1a8b5496198db",
    "best_validation_v10_fwdfrag.pt": "40ca55569984f443db3ce755ef4120185a815a920b7b7013771056d1d7b4bef1",
    "final_v9_fwdfrag.pt": "34824f223cb349bab5bd91ffdf481815bfca3820a4fdf2e80da37a541c0fdd72",
}


def build_outer43_source(expected_shas: dict[str, str]) -> str:
    shas_json = json.dumps(expected_shas, indent=4, sort_keys=True)
    src = f'''# ===== S34-Pure0531-PoolRescue (Outer[43]): Trusted-Bootstrap Loader over Verified GREEN S33b =====
# Architecture & Invariants:
#   - Outer[7] is 100.000% byte-identical to live-verified 0.531 S28b.
#   - Outer[0..42] & Proof Cell Outer[44] are 100.000% byte-identical to T4-verified GREEN S33b.
#   - All trusted SHA-256 hashes are embedded directly here (zero circular manifest trust, zero .pyc).
#   - Exact Parity Toggles:
#       S32_LISTWISE_ALPHA=0 -> TRUE NO-WRITE S31a
#       S33_R1_ENABLED=0 & S34_RESCUE_ENABLED=0 -> bit-exact S32b
#       S34_RESCUE_ENABLED=0 -> bit-exact S33b
import hashlib as _s34h, os as _s34os, types as _s34t
from pathlib import Path as _s34P

_S34_EXPECTED_SHAS = {shas_json}


def _s34_find(fname: str, pref: str, env_k: str, root: _s34P) -> _s34P:
    ev = _s34os.environ.get(env_k, "").strip()
    if ev:
        p = _s34P(ev)
        p = (p / fname) if p.is_dir() else p
        if p.is_file():
            return p
        raise FileNotFoundError(f"S34 env override {{env_k}} missing {{fname}}: {{p}}")
    hits = sorted(p for p in root.rglob(fname) if p.is_file())
    if pref:
        ph = [p for p in hits if pref in str(p)]
        if len(ph) == 1:
            return ph[0]
        if len(ph) > 1:
            raise RuntimeError(f"Ambiguous S34 asset {{fname}} under {{pref}}: {{ph}}")
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 hit for {{fname}} under {{root}}, got {{len(hits)}}: {{hits}}")
    return hits[0]


def _s34_bootstrap(_fault_hook=None):
    in_root = _s34P(_s34os.environ.get("S34_INPUT_ROOT", "/kaggle/input"))
    meta_files = (
        "s32_blacktech_molnet.py",
        "s32_listwise_mrr.py",
        "s32_l0_r2only_model.json",
        "s33_adaptive_r1.py",
        "s33_adaptive_r1_config.json",
        "s34_downstream_rescue.py",
        "s34_pool_rescue_config.json",
        "s34_kaggle_runner.py",
        "lotus_extra_meta.parquet",
        "lotus_extra_fp10226.npy",
    )
    paths = {{fn: _s34_find(fn, "casmi26-s34-meta", "S34_META_DIR", in_root) for fn in meta_files}}
    paths["train_structs.parquet"] = _s34_find("train_structs.parquet", "casmi26-v2-pool", "S32_TRAIN_STRUCTS", in_root)
    r_p = paths["s34_kaggle_runner.py"]
    raw_runner = r_p.read_bytes()
    r_sha = _s34h.sha256(raw_runner).hexdigest()
    if r_sha != _S34_EXPECTED_SHAS["s34_kaggle_runner.py"]:
        raise RuntimeError(f"S34 runner SHA mismatch: {{r_sha}} != {{_S34_EXPECTED_SHAS['s34_kaggle_runner.py']}}")
    mod = _s34t.ModuleType("_s34_runner_mod")
    mod.__file__ = str(r_p)
    exec(compile(raw_runner.decode("utf-8"), str(r_p), "exec"), mod.__dict__)
    return mod.run_s34_pool_rescue(
        globals_dict=globals(),
        expected_shas=_S34_EXPECTED_SHAS,
        asset_paths=paths,
        input_root=in_root,
        _fault_hook=_fault_hook,
    )


if __name__ != "_s34_unit_test":
    _s34_bootstrap()
'''
    ast.parse(src)
    return src


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA, "cv50_slates SHA mismatch!"
    assert sha256_file(S28B_NB) == EXPECTED_S28B_SHA, f"S28b SHA mismatch: {sha256_file(S28B_NB)}"
    assert S33B_NB.is_file(), f"Missing S33b notebook: {S33B_NB}"

    # Verify external asset SHAs on local disk
    assert sha256_file(POOL_DIR / "train_structs.parquet") == EXTERNAL_SHAS["train_structs.parquet"]
    assert sha256_file(POOL_DIR / "pool_meta.parquet") == EXTERNAL_SHAS["pool_meta.parquet"]
    assert sha256_file(POOL_DIR / "fp_bits.npy") == EXTERNAL_SHAS["fp_bits.npy"]
    assert sha256_file(ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/wave10_pubchem_d2_dnx.py") == EXTERNAL_SHAS["wave10_pubchem_d2_dnx.py"]
    assert sha256_file(ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt") == EXTERNAL_SHAS["s22_xphys_np384_s1.pt"]
    assert sha256_file(ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt") == EXTERNAL_SHAS["s22_xphys_np384_s2.pt"]

    # 1) Build clean local meta dataset directory `kaggle_datasets/casmi26-s34-meta/` (ZERO bytecode!)
    if S34_META_DIR.exists():
        shutil.rmtree(S34_META_DIR)
    S34_META_DIR.mkdir(parents=True, exist_ok=True)

    copies = [
        (S33_META_DIR / "s32_blacktech_molnet.py", S34_META_DIR / "s32_blacktech_molnet.py"),
        (S33_META_DIR / "s32_listwise_mrr.py", S34_META_DIR / "s32_listwise_mrr.py"),
        (S33_META_DIR / "s32_l0_r2only_model.json", S34_META_DIR / "s32_l0_r2only_model.json"),
        (S33_META_DIR / "s33_adaptive_r1.py", S34_META_DIR / "s33_adaptive_r1.py"),
        (S33_META_DIR / "s33_adaptive_r1_config.json", S34_META_DIR / "s33_adaptive_r1_config.json"),
        (ROOT / "src/s34_downstream_rescue.py", S34_META_DIR / "s34_downstream_rescue.py"),
        (ROOT / "src/s34_kaggle_runner.py", S34_META_DIR / "s34_kaggle_runner.py"),
        (ROOT / "experiments/s34_research/lotus_extra_meta.parquet", S34_META_DIR / "lotus_extra_meta.parquet"),
        (ROOT / "experiments/s34_research/lotus_extra_fp10226.npy", S34_META_DIR / "lotus_extra_fp10226.npy"),
    ]
    for src_p, dst_p in copies:
        assert src_p.is_file(), f"Missing source file: {src_p}"
        shutil.copy2(src_p, dst_p)

    # Write signed locked Pillar 1 config (`C2_3of4_m10_req_4p_xp` per cdx(max) Section C!)
    cfg_p1 = make_signed_rescue_config(
        version="s34_pillar1_c2_3of4_m10_req4pxp_v1",
        k_fish=12,
        ppm_tol=10.0,
        min_mass_tol_da=0.002,
        lib_max_cap=0.85,
        max_replace=3,
        min_fams=3,
        min_margin=1.00,
        req_4p_xp=True,
        min_insert_pos=1,
        weights={"z4": 0.30, "zx": 0.30, "zd": 0.25, "zb": 0.15},
        breaker_min_mols=25,
        breaker_max_frac=0.85,
        max_tautomers=64,
        max_transforms=64,
    )
    verify_signed_rescue_config(cfg_p1)
    cfg_p1_path = S34_META_DIR / "s34_pool_rescue_config.json"
    cfg_p1_path.write_text(json.dumps(cfg_p1, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compute exact SHA-256 map for all meta + external assets
    s32_mdl = json.loads((S34_META_DIR / "s32_l0_r2only_model.json").read_text(encoding="utf-8"))
    s33_cfg = json.loads((S34_META_DIR / "s33_adaptive_r1_config.json").read_text(encoding="utf-8"))

    expected_shas: dict[str, str] = dict(EXTERNAL_SHAS)
    expected_shas["model_inner_sha256"] = str(s32_mdl["model_sha256"])
    expected_shas["config_inner_sha256"] = str(s33_cfg["config_sha256"])
    expected_shas["s34_config_inner_sha256"] = str(cfg_p1["config_sha256"])

    sha_lines = []
    for p in sorted(S34_META_DIR.iterdir()):
        if p.is_file():
            h = sha256_file(p)
            expected_shas[p.name] = h
            sha_lines.append(f"{h}  {p.name}")
    (S34_META_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (S34_META_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "CASMI26 S34 Meta (Pure0531 PoolRescue)",
                "id": "intoxicatinglips/casmi26-s34-meta",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert not list(S34_META_DIR.rglob("*.pyc")) and not list(S34_META_DIR.rglob("__pycache__"))

    # 2) Build `casmi26-s34-pure0531-pool-rescue.ipynb` (Outer[0..42] & Outer[44] 100% BYTE-IDENTICAL to S33b!)
    nb_s28b = json.loads(S28B_NB.read_text(encoding="utf-8"))
    nb_s33b = json.loads(S33B_NB.read_text(encoding="utf-8"))
    nb_s34 = json.loads(S33B_NB.read_text(encoding="utf-8"))

    outer43_src = build_outer43_source(expected_shas)
    nb_s34["cells"][43]["source"] = outer43_src

    # Hard byte-identity assertions on EVERY cell!
    assert len(nb_s34["cells"]) == 45
    assert nb_s34["cells"][7] == nb_s28b["cells"][7], "FATAL: Outer[7] != live-verified 0.531 S28b!"
    for ci in range(45):
        if ci == 43:
            continue
        assert nb_s34["cells"][ci] == nb_s33b["cells"][ci], f"FATAL: Cell {ci} unexpectedly differs from S33b!"
    assert "000-v66ag-proof.json" in "".join(nb_s34["cells"][44]["source"])
    assert "_S34_EXPECTED_SHAS" in "".join(nb_s34["cells"][43]["source"])

    c7_s = "".join(nb_s34["cells"][7]["source"])
    body7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7_s).group(1))).decode("utf-8")
    assert "pc_logits_gpu" not in body7 and "apply_wave10_pubchem_dnx" not in body7, "Upstream B2 leaked into Outer[7]!"

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst_nb_path = DST_DIR / DST_NB_NAME
    nb_bytes = (json.dumps(nb_s34, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    assert len(nb_bytes) < MAX_IPYNB_BYTES, f"Staged S34 notebook too large: {len(nb_bytes)} >= {MAX_IPYNB_BYTES} B!"
    dst_nb_path.write_bytes(nb_bytes)
    dst_nb_sha = sha256_file(dst_nb_path)

    # 3) Write local kernel-metadata.json (swapping casmi26-s33-meta -> casmi26-s34-meta; DO NOT PUSH!)
    km_s33b = json.loads((S33B_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    km_s34 = dict(km_s33b)
    km_s34["id"] = "intoxicatinglips/casmi26-s34-pure0531-pool-rescue"
    km_s34["title"] = "CASMI26 S34 Pure0531 PoolRescue"
    km_s34["code_file"] = DST_NB_NAME
    km_s34["enable_gpu"] = True
    km_s34["enable_internet"] = False
    km_s34["dataset_sources"] = [
        ("intoxicatinglips/casmi26-s34-meta" if ds == "intoxicatinglips/casmi26-s33-meta" else ds)
        for ds in km_s33b["dataset_sources"]
    ]
    assert "intoxicatinglips/casmi26-s34-meta" in km_s34["dataset_sources"]
    assert "intoxicatinglips/casmi26-s33-meta" not in km_s34["dataset_sources"]
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(km_s34, indent=2) + "\n", encoding="utf-8")

    manifest = dict(
        candidate="S34-Pure0531-PoolRescue",
        local_only_not_pushed=True,
        staged_nb=str(dst_nb_path),
        staged_nb_bytes=len(nb_bytes),
        headroom_bytes=MAX_IPYNB_BYTES - len(nb_bytes),
        staged_nb_sha256=dst_nb_sha,
        outer7_byte_identical_to_s28b_0531=True,
        outer0_to_42_and_44_byte_identical_to_s33b=True,
        meta_dir=str(S34_META_DIR),
        meta_total_bytes=sum(p.stat().st_size for p in S34_META_DIR.iterdir() if p.is_file()),
        rescue_config=cfg_p1,
        expected_shas=expected_shas,
    )
    (DST_DIR / "s34_staging_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[STAGED LOCALLY — ZERO KAGGLE PUSH] {dst_nb_path}")
    print(f"  Size: {len(nb_bytes):,} B (headroom {MAX_IPYNB_BYTES - len(nb_bytes):,} B < {MAX_IPYNB_BYTES:,} B)")
    print(f"  SHA256: {dst_nb_sha}")
    print(f"  Outer[7] == S28b 0.531: TRUE | Outer[0..42, 44] == S33b GREEN: TRUE")
    print(f"  Meta Dir: {S34_META_DIR} ({manifest['meta_total_bytes'] / (1024*1024):.2f} MB, 0 .pyc)")


if __name__ == "__main__":
    main()
