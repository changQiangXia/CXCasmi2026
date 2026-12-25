#!/usr/bin/env python3
"""Stage `S33-AdaptiveR1` Private Kaggle Dataset (`intoxicatinglips/casmi26-s33-meta`)
and Production Notebook (`casmi26-s33-adaptive-r1.ipynb`).

Strictly obeys Codex (`cdx(max)`) Q5 Binding Packaging Spec:
  - Parent is verified GREEN `casmi26-s32-l0-r2only.ipynb` (exact SHA asserted).
  - Cells `0..42` AND Proof Cell `Outer[44]` are 100.00% BYTE-FOR-BYTE IDENTICAL to `S32-L0-R2ONLY`!
  - ONLY `Outer[43]` is replaced with a tiny (<2.5 KB) bootstrap loader embedding ALL 7 trusted
    SHA-256 hashes directly inside `Outer[43]` (ZERO circular trust of dataset manifests!).
  - Total staged `.ipynb` strictly asserted `< 990,000` bytes!
  - `kernel-metadata.json` mounts `intoxicatinglips/casmi26-s33-meta` (replacing `casmi26-s32-meta`,
    keeping exact 28 datasets, `enable_gpu: true`, `enable_internet: false`).
  - Strictly read-only on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from src.s33_adaptive_r1 import build_signed_config, verify_signed_config

S32_DIR = ROOT / "notebooks/submission/candidate-s32-l0-r2only"
S32_NB = S32_DIR / "casmi26-s32-l0-r2only.ipynb"
EXPECTED_S32_SHA = "14bba894d1373a0b5c47385e2537ec2360ea01134f879fa5076ed47128d6f6ca"
EXPECTED_TRAIN_STRUCTS_SHA = "f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656"

DST_DIR = ROOT / "notebooks/submission/candidate-s33-adaptive-r1"
META_DIR = DST_DIR / "casmi26-s33-meta"
DST_NB_NAME = "casmi26-s33-adaptive-r1.ipynb"

MAX_IPYNB_BYTES = 990_000


def build_outer43_s33_loader(shas: dict[str, str]) -> str:
    """Tiny (<2.5 KB) trusted-bootstrap Outer[43] cell with ALL expected SHA-256 hashes hardcoded."""
    shas_lit = json.dumps(shas, indent=4, sort_keys=True)
    code = f'''# ===== S33-AdaptiveR1 (Outer[43]): Trusted-Bootstrap Loader over Verified GREEN S32-L0-R2ONLY =====
# Codex Q2-Q5 Binding Spec:
#   - Cells 0..42 & Proof Cell 44 are 100% byte-identical to verified GREEN S32-L0-R2ONLY.
#   - All trusted SHA-256 hashes are embedded directly here (no circular manifest trust).
#   - S32_LISTWISE_ALPHA=0 -> bit-exact S31a (true no-write); S33_R1_ENABLED=0 -> bit-exact S32-L0-R2ONLY.
import hashlib as _s33h, os as _s33os, types as _s33t
from pathlib import Path as _s33P

_S33_EXPECTED_SHAS = {shas_lit}


def _s33_find(fname: str, pref: str, env_k: str, root: _s33P) -> _s33P:
    ev = _s33os.environ.get(env_k, "").strip()
    if ev:
        p = _s33P(ev)
        p = (p / fname) if p.is_dir() else p
        if p.is_file():
            return p
        raise FileNotFoundError(f"S33 env override {{env_k}} missing {{fname}}: {{p}}")
    hits = sorted(p for p in root.rglob(fname) if p.is_file())
    if pref:
        ph = [p for p in hits if pref in str(p)]
        if len(ph) == 1:
            return ph[0]
        if len(ph) > 1:
            raise RuntimeError(f"Ambiguous S33 asset {{fname}} under {{pref}}: {{ph}}")
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 hit for {{fname}} under {{root}}, got {{len(hits)}}: {{hits}}")
    return hits[0]


def _s33_bootstrap(_fault_hook=None):
    in_root = _s33P(_s33os.environ.get("S33_INPUT_ROOT", "/kaggle/input"))
    meta_files = (
        "s32_blacktech_molnet.py",
        "s32_listwise_mrr.py",
        "s32_l0_r2only_model.json",
        "s33_adaptive_r1.py",
        "s33_adaptive_r1_config.json",
        "s33_kaggle_runner.py",
    )
    paths = {{fn: _s33_find(fn, "casmi26-s33-meta", "S33_META_DIR", in_root) for fn in meta_files}}
    paths["train_structs.parquet"] = _s33_find("train_structs.parquet", "casmi26-v2-pool", "S32_TRAIN_STRUCTS", in_root)
    r_p = paths["s33_kaggle_runner.py"]
    raw_runner = r_p.read_bytes()
    r_sha = _s33h.sha256(raw_runner).hexdigest()
    if r_sha != _S33_EXPECTED_SHAS["s33_kaggle_runner.py"]:
        raise RuntimeError(f"Runner SHA mismatch: {{r_sha}} != {{_S33_EXPECTED_SHAS['s33_kaggle_runner.py']}}")
    mod = _s33t.ModuleType("_s33_runner_mod")
    mod.__file__ = str(r_p)
    exec(compile(raw_runner.decode("utf-8"), str(r_p), "exec"), mod.__dict__)
    return mod.run_s33_adaptive_r1(
        globals_dict=globals(),
        expected_shas=_S33_EXPECTED_SHAS,
        asset_paths=paths,
        input_root=in_root,
        _fault_hook=_fault_hook,
    )


if __name__ != "_s33_unit_test":
    _s33_bootstrap()
'''
    ast.parse(code)
    return code


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA, "cv50_slates SHA mismatch!"
    assert sha256_file(S32_NB) == EXPECTED_S32_SHA, f"Parent S32 SHA mismatch: {sha256_file(S32_NB)}"

    # 1) Clean-wipe & populate private dataset directory `casmi26-s33-meta` (ZERO __pycache__ / .pyc allowed!)
    if META_DIR.exists():
        shutil.rmtree(META_DIR)
    META_DIR.mkdir(parents=True, exist_ok=True)
    src_files = {
        "s32_blacktech_molnet.py": ROOT / "src/s32_blacktech_molnet.py",
        "s32_listwise_mrr.py": ROOT / "src/s32_listwise_mrr.py",
        "s32_l0_r2only_model.json": ROOT / "experiments/s32_research/s32_l0_r2only_model.json",
        "s33_adaptive_r1.py": ROOT / "src/s33_adaptive_r1.py",
        "s33_kaggle_runner.py": ROOT / "src/s33_kaggle_runner.py",
    }
    for fn, src_p in src_files.items():
        assert src_p.is_file(), f"Missing source file: {src_p}"
        shutil.copy2(src_p, META_DIR / fn)

    cfg = build_signed_config()
    verify_signed_config(cfg)
    cfg_path = META_DIR / "s33_adaptive_r1_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Dataset metadata for `intoxicatinglips/casmi26-s33-meta` (private!)
    ds_meta = {
        "title": "CASMI26 S33 AdaptiveR1 Meta Assets",
        "id": "intoxicatinglips/casmi26-s33-meta",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (META_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    # Compute trusted SHA-256 map to embed directly in Outer[43]!
    mdl_inner_sha = json.loads((META_DIR / "s32_l0_r2only_model.json").read_text(encoding="utf-8"))["model_sha256"]
    cfg_inner_sha = cfg["config_sha256"]
    expected_shas = {
        "s32_blacktech_molnet.py": sha256_file(META_DIR / "s32_blacktech_molnet.py"),
        "s32_listwise_mrr.py": sha256_file(META_DIR / "s32_listwise_mrr.py"),
        "s32_l0_r2only_model.json": sha256_file(META_DIR / "s32_l0_r2only_model.json"),
        "s33_adaptive_r1.py": sha256_file(META_DIR / "s33_adaptive_r1.py"),
        "s33_adaptive_r1_config.json": sha256_file(cfg_path),
        "s33_kaggle_runner.py": sha256_file(META_DIR / "s33_kaggle_runner.py"),
        "train_structs.parquet": EXPECTED_TRAIN_STRUCTS_SHA,
        "model_inner_sha256": mdl_inner_sha,
        "config_inner_sha256": cfg_inner_sha,
    }

    # Also write informational SHA256SUMS.txt (never trusted without hardcoded hashes in Outer[43]!)
    sums_lines = [f"{expected_shas[k]}  {k}" for k in sorted(expected_shas) if not k.endswith("_inner_sha256") and k != "train_structs.parquet"]
    (META_DIR / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    # Enforce strict allowlist on `META_DIR` — ZERO __pycache__, ZERO .pyc, ZERO stray files!
    EXPECTED_META_FILES = {
        "s32_blacktech_molnet.py",
        "s32_listwise_mrr.py",
        "s32_l0_r2only_model.json",
        "s33_adaptive_r1.py",
        "s33_adaptive_r1_config.json",
        "s33_kaggle_runner.py",
        "SHA256SUMS.txt",
        "dataset-metadata.json",
    }
    actual_rel = {str(p.relative_to(META_DIR)) for p in META_DIR.rglob("*")}
    assert actual_rel == EXPECTED_META_FILES, f"Unexpected files in {META_DIR}: {actual_rel ^ EXPECTED_META_FILES}"
    assert not list(META_DIR.rglob("*.pyc")) and not list(META_DIR.rglob("__pycache__"))

    # 2) Stage `casmi26-s33-adaptive-r1.ipynb`: keep cells 0..42 AND 44 100% BYTE-IDENTICAL to S32!
    nb_s32 = json.loads(S32_NB.read_text(encoding="utf-8"))
    assert len(nb_s32["cells"]) == 45, f"Expected 45 cells in S32, got {len(nb_s32['cells'])}"
    assert "000-v66ag-proof.json" in "".join(nb_s32["cells"][44]["source"])
    assert "_S32_CELL43_Z" in "".join(nb_s32["cells"][43]["source"])

    nb_s33 = json.loads(S32_NB.read_text(encoding="utf-8"))
    c43_loader = build_outer43_s33_loader(expected_shas)
    nb_s33["cells"][43]["source"] = c43_loader

    # Verify cells 0..42 and 44 are 100% byte-identical!
    for ci in list(range(43)) + [44]:
        assert nb_s33["cells"][ci] == nb_s32["cells"][ci], f"Cell {ci} unexpectedly modified!"

    dst_nb_path = DST_DIR / DST_NB_NAME
    nb_bytes = (json.dumps(nb_s33, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    assert len(nb_bytes) < MAX_IPYNB_BYTES, f"Staged S33 notebook too large: {len(nb_bytes)} >= {MAX_IPYNB_BYTES} B!"
    dst_nb_path.write_bytes(nb_bytes)
    dst_nb_sha = sha256_file(dst_nb_path)

    # 3) Write `kernel-metadata.json` (replacing casmi26-s32-meta -> casmi26-s33-meta, exact 28 datasets!)
    km_s32 = json.loads((S32_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    ds_list = [
        ("intoxicatinglips/casmi26-s33-meta" if d == "intoxicatinglips/casmi26-s32-meta" else d)
        for d in km_s32["dataset_sources"]
    ]
    assert "intoxicatinglips/casmi26-s33-meta" in ds_list
    assert "intoxicatinglips/casmi26-s32-meta" not in ds_list
    assert len(ds_list) == len(km_s32["dataset_sources"]) == 28

    km_s33 = dict(km_s32)
    km_s33["id"] = "intoxicatinglips/casmi26-s33-adaptive-r1"
    km_s33["title"] = "CASMI26 S33 AdaptiveR1 (S32 + Unanimous 3-Family Rank-1)"
    km_s33["code_file"] = DST_NB_NAME
    km_s33["enable_gpu"] = True
    km_s33["enable_internet"] = False
    km_s33["dataset_sources"] = ds_list
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(km_s33, indent=2) + "\n", encoding="utf-8")

    manifest = dict(
        parent_s32_sha256=EXPECTED_S32_SHA,
        staged_nb_path=str(dst_nb_path),
        staged_nb_bytes=len(nb_bytes),
        headroom_under_990k_bytes=MAX_IPYNB_BYTES - len(nb_bytes),
        staged_nb_sha256=dst_nb_sha,
        n_cells=len(nb_s33["cells"]),
        byte_identical_cells="0..42 and 44 (44/45 cells identical to S32!)",
        outer43_loader_bytes=len(c43_loader.encode("utf-8")),
        n_datasets=len(ds_list),
        expected_shas=expected_shas,
    )
    (DST_DIR / "s33_staging_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
