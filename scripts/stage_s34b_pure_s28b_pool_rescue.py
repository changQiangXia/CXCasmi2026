#!/usr/bin/env python3
"""
P1 Local Staging Script for `S34b-PureS28b-PoolRescue-A` (100% LOCAL — ZERO Kaggle upload/push/submit!).

Guarantees (`cdx(max)` Design A Binding Spec):
  1. Loads live-verified `0.531` `S28b` (`casmi26-s28b-0531-s20-g4.ipynb`), asserting exact file SHA-256.
  2. Hard-asserts `Cells[0..42]` AND `Proof Cell` are 100.000% BYTE-IDENTICAL to live `0.531` `S28b`!
  3. Builds clean `kaggle_datasets/casmi26-s34b-meta/` (ZERO `.pyc`, ZERO `W1`/`S31a`/`S32`/`S33`/`BT-4`).
  4. Inserts trusted-bootstrap `Cell[43]` embedding ALL 21 SHA-256 hashes (meta + external models/pools/scripts),
     keeping `S28b`'s `Proof Cell` byte-identical at `Cell[44]`.
  5. Writes `notebooks/submission/candidate-s34b-pure-s28b-pool-rescue/` + `kernel-metadata.json`
     adding ONLY 4 datasets on top of `S28b`'s exact `dataset_sources`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s34b_pure_s28b_rescue import make_signed_s34b_config, verify_signed_s34b_config

S28B_DIR = ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4"
S28B_NB = S28B_DIR / "casmi26-s28b-0531-s20-g4.ipynb"
S28B_KM = S28B_DIR / "kernel-metadata.json"

EXPECTED_S28B_FILE_SHA = "30730b244d0056d4e0d97e1416946a811128e3ac81034f637f8f683b59fd9c7b"
EXPECTED_S28B_CELLS_0_42_SHA = "4581d478dbdbea9efa85ada94fc59de8b7e4f1e92f93828cad46968fe3afb614"
EXPECTED_S28B_PROOF_CELL_SHA = "08bc72c227e0d7b04cca8ce7df8a38e00fa4dc6ca17e7d6510147c1314706e86"

CV42_MANIFEST = ROOT / "experiments/cv42_ruler/cv42_manifest.json"
EXPECTED_CV42_SHA = "7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a"
CV50_SLATES = ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet"
EXPECTED_CV50_SHA = "1ed49096d3cdb867cccc7d087777ef6f8575385ae34971288bceacd87b733b86"

META_DIR = ROOT / "kaggle_datasets/casmi26-s34b-meta"
OUT_DIR = ROOT / "notebooks/submission/candidate-s34b-pure-s28b-pool-rescue"
OUT_NB = OUT_DIR / "casmi26-s34b-pure-s28b-pool-rescue.ipynb"
OUT_KM = OUT_DIR / "kernel-metadata.json"

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"

EXTERNAL_ASSETS = {
    "wave10_pubchem_d2_dnx.py": ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/wave10_pubchem_d2_dnx.py",
    "dreamsfp_d2.pt": ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt",
    "dreamsnx_s1_15k_seed42.pt": ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt",
    "dreamsnx_s1_15k_seed1337.pt": ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt",
    "fp_bits.npy": ASSETS / "casmi26-v2-pool/fp_bits.npy",
    "pool_meta.parquet": ASSETS / "casmi26-v2-pool/pool_meta.parquet",
    "pool_fp.npy": ASSETS / "casmi26-v2-pool/pool_fp.npy",
    "s22_xphys_np384_s1.pt": ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt",
    "s22_xphys_np384_s2.pt": ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt",
    "s20_xphys_physics.py": ROOT / "datasets/casmi26-s20-xphys/s20_xphys_physics.py",
    "s20_xphys_model.py": ROOT / "datasets/casmi26-s20-xphys/s20_xphys_model.py",
    "s20_xphys_scores.py": ROOT / "datasets/casmi26-s20-xphys/s20_xphys_scores.py",
    "final_v10_fwdfrag.pt": ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/final_v10_fwdfrag.pt",
    "best_validation_v10_fwdfrag.pt": ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt",
    "final_v9_fwdfrag.pt": ROOT / "data/quarantine_dec7/jnliang_v9_fwdfrag/final_v9_fwdfrag.pt",
    "v6_phys_kit.py": ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/v6_phys_kit.py",
    "magma_v2_kit.py": ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/magma_v2_kit.py",
    "v10_fwdfrag_kit.py": ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/v10_fwdfrag_kit.py",
    "v9_fwdfrag_kit.py": ROOT / "data/quarantine_dec7/jnliang_v9_fwdfrag/v9_fwdfrag_kit.py",
    "fuse.py": ASSETS / "casmi26-iceberg/fuse.py",
    "gl_fuse.py": ASSETS / "casmi26-glacier/gl_fuse.py",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def hash_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def build_cell43_source(expected_shas: dict[str, str]) -> str:
    shas_json = json.dumps(expected_shas, indent=4, sort_keys=True)
    return f'''# ===== S34b-PureS28b-PoolRescue-A (cdx(max) Design A): Pure 0.531 S28b + Real ICE/GL-Gated Pool Rescue =====
# ZERO S31a, ZERO S32-L0-R2ONLY, ZERO S33-AdaptiveR1, ZERO BT-4, ZERO W1!
# Cells[0..42] & Proof Cell[44] are 100.000% BYTE-IDENTICAL to live-verified 0.531 S28b!
import hashlib as _s34b_hl, json as _s34b_json, os as _s34b_os, traceback as _s34b_tb, types as _s34b_types
from pathlib import Path as _s34b_Path

_S34B_EXPECTED_SHAS = {shas_json}


def _s34b_bootstrap():
    _work = _s34b_Path(_s34b_os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
    _inp = _s34b_Path(_s34b_os.environ.get("CASMI26_INPUT_ROOT", "/kaggle/input"))
    _env_rr_raw = _s34b_os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    _env_rr = (_env_rr_raw.strip().lower() not in ("", "0", "false")) if _env_rr_raw is not None else None
    _S_rr = globals().get("_C2_E160_STATE")
    _state_rr = bool(_S_rr["_is_rerun"]) if (isinstance(_S_rr, dict) and "_is_rerun" in _S_rr) else None
    if (_env_rr is not None) and (_state_rr is not None) and (_env_rr != _state_rr):
        raise RuntimeError(f"S34b bootstrap rerun disagreement: env={{_env_rr}} vs _C2_E160_STATE['_is_rerun']={{_state_rr}}")
    _is_rerun = _state_rr if (_state_rr is not None) else (_env_rr if (_env_rr is not None) else bool(globals().get("IS_RERUN", False)))
    _enabled = _s34b_os.environ.get("S34B_RESCUE_ENABLED", "1").strip().lower() not in ("0", "false", "")
    _sub_p = _work / "submission.csv"
    _orig_sha = _s34b_hl.sha256(_sub_p.read_bytes()).hexdigest() if _sub_p.is_file() else ""
    _rec_p = _work / "000-s34b-pure-s28b-rescue-receipt.json"

    if not _enabled:
        _rec = dict(
            schema="s34b_pure_s28b_rescue_receipt_v1",
            status="skipped_rescue_disabled",
            is_rerun=_is_rerun,
            rescue_enabled=False,
            fallback_reason="S34B_RESCUE_ENABLED==0",
            orig_s28b_submission_sha256=_orig_sha,
            submission_sha256=_orig_sha,
            rescue_off_s28b_parity_ok=True,
            rank1_changed=0,
            n_mols_rescued=0,
            n_uncovered_above_slot23=0,
        )
        _rec_p.write_text(_s34b_json.dumps(_rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S34b-PureS28b SKIP]", _s34b_json.dumps(_rec, sort_keys=True), flush=True)
        return _rec

    try:
        _ov = _s34b_os.environ.get("S34B_META_DIR", "").strip()
        if _ov:
            _meta = _s34b_Path(_ov)
        else:
            _hits = sorted(p.parent for p in _inp.rglob("s34b_kaggle_runner.py") if p.is_file())
            if len(_hits) != 1:
                raise RuntimeError(f"Expected 1 casmi26-s34b-meta dir under {{_inp}}, got {{len(_hits)}}: {{_hits}}")
            _meta = _hits[0]

        _runner_p = _meta / "s34b_kaggle_runner.py"
        _raw = _runner_p.read_bytes()
        _got = _s34b_hl.sha256(_raw).hexdigest()
        _exp = _S34B_EXPECTED_SHAS["s34b_kaggle_runner.py"]
        if _got != _exp:
            raise RuntimeError(f"S34b runner SHA mismatch: got={{_got}}, expected={{_exp}}")

        _rmod = _s34b_types.ModuleType("_s34b_runner_live")
        _rmod.__file__ = str(_runner_p)
        exec(compile(_raw.decode("utf-8"), str(_runner_p), "exec"), _rmod.__dict__)

        _assets = {{
            fn: (_meta / fn)
            for fn in (
                "s34_downstream_rescue.py",
                "s34b_pure_s28b_rescue.py",
                "s34b_rescue_config.json",
                "lotus_extra_meta.parquet",
                "lotus_extra_fp10226.npy",
            )
        }}
        return _rmod.run_s34b_pure_s28b_rescue(
            globals_dict=globals(),
            expected_shas=_S34B_EXPECTED_SHAS,
            asset_paths=_assets,
            work_dir=_work,
            is_rerun=_is_rerun,
            rescue_enabled=True,
            input_root=_inp,
        )
    except Exception as _exc:
        _cur_sha = _s34b_hl.sha256(_sub_p.read_bytes()).hexdigest() if _sub_p.is_file() else _orig_sha
        _rec = dict(
            schema="s34b_pure_s28b_rescue_receipt_v1",
            status="preserved_s28b",
            is_rerun=_is_rerun,
            rescue_enabled=True,
            fallback_reason=f"bootstrap_exception:{{type(_exc).__name__}}:{{_exc}}",
            traceback=_s34b_tb.format_exc()[-1500:],
            orig_s28b_submission_sha256=_orig_sha,
            submission_sha256=_cur_sha,
            rank1_changed=0,
            n_mols_rescued=0,
            n_uncovered_above_slot23=0,
        )
        try:
            _rec_p.write_text(_s34b_json.dumps(_rec, indent=2, sort_keys=True), encoding="utf-8")
        except Exception:
            pass
        print("[S34b-PureS28b BOOTSTRAP FALLBACK]", _s34b_json.dumps(_rec, sort_keys=True), flush=True)
        if not _is_rerun:
            raise
        return _rec


_S34B_RECEIPT = _s34b_bootstrap()
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-replace", type=int, default=1, choices=[1, 2, 3], help="Max fished replacements per query (default=1 per cdx Design A spec)")
    ap.add_argument("--entry-tail-k", type=int, default=1, choices=[1, 2, 3], help="Tail window size for entry gate (default=1 matching max_replace=1)")
    ap.add_argument("--min-margin", type=float, default=1.20, help="Unanimous 3-of-3 EV margin threshold (default=1.20)")
    ap.add_argument("--lib-max-cap", type=float, default=0.85, help="Strict library_max guard threshold")
    ap.add_argument("--breaker-max-frac", type=float, default=0.45, help="Max rescued fraction circuit breaker (default=0.45)")
    args = ap.parse_args()

    # 1) Hard-verify live 0.531 S28b & frozen rulers BEFORE touching anything!
    assert S28B_NB.is_file(), f"Missing live S28b notebook: {S28B_NB}"
    got_s28b_file = sha256_file(S28B_NB)
    assert got_s28b_file == EXPECTED_S28B_FILE_SHA, f"S28b file SHA mismatch: {got_s28b_file} != {EXPECTED_S28B_FILE_SHA}"
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "Frozen CV42_MANIFEST modified!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA, "Frozen CV50_SLATES modified!"

    nb_src = json.loads(S28B_NB.read_text(encoding="utf-8"))
    cells_src = nb_src["cells"]
    assert len(cells_src) == 44, f"Expected 44 cells in S28b, got {len(cells_src)}"
    got_0_42 = hash_obj(cells_src[:43])
    got_proof = hash_obj(cells_src[43])
    assert got_0_42 == EXPECTED_S28B_CELLS_0_42_SHA, f"S28b Cells[0..42] hash mismatch: {got_0_42}"
    assert got_proof == EXPECTED_S28B_PROOF_CELL_SHA, f"S28b Proof Cell hash mismatch: {got_proof}"

    # 2) Build clean local meta dataset kaggle_datasets/casmi26-s34b-meta/ (ZERO .pyc!)
    if META_DIR.exists():
        shutil.rmtree(META_DIR)
    META_DIR.mkdir(parents=True, exist_ok=True)

    meta_copies = {
        "s34_downstream_rescue.py": ROOT / "src/s34_downstream_rescue.py",
        "s34b_pure_s28b_rescue.py": ROOT / "src/s34b_pure_s28b_rescue.py",
        "s34b_kaggle_runner.py": ROOT / "src/s34b_kaggle_runner.py",
        "lotus_extra_meta.parquet": ROOT / "experiments/s34_research/lotus_extra_meta.parquet",
        "lotus_extra_fp10226.npy": ROOT / "experiments/s34_research/lotus_extra_fp10226.npy",
    }
    for dst_name, src_p in meta_copies.items():
        assert src_p.is_file(), f"Missing meta source: {src_p}"
        shutil.copy2(src_p, META_DIR / dst_name)

    cfg = make_signed_s34b_config(
        version=f"s34b_pure_s28b_designA_3of3_max{args.max_replace}_tk{args.entry_tail_k}_m{int(round(args.min_margin * 100))}_icegl_v1",
        max_replace=int(args.max_replace),
        entry_tail_k=int(args.entry_tail_k),
        min_margin=float(args.min_margin),
        lib_max_cap=float(args.lib_max_cap),
        breaker_max_frac=float(args.breaker_max_frac),
        require_icegl_veto=True,
        uncovered_tail_only=True,
    )
    verify_signed_s34b_config(cfg)
    (META_DIR / "s34b_rescue_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compute ALL embedded SHA-256 hashes (meta + config inner + external assets)
    expected_shas: dict[str, str] = {"s34b_config_inner_sha256": cfg["config_sha256"]}
    sha_lines = []
    for fn in sorted(list(meta_copies.keys()) + ["s34b_rescue_config.json"]):
        h = sha256_file(META_DIR / fn)
        expected_shas[fn] = h
        sha_lines.append(f"{h}  {fn}")
    (META_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    for fn, p in sorted(EXTERNAL_ASSETS.items()):
        assert p.is_file(), f"Missing external asset: {fn} -> {p}"
        expected_shas[fn] = sha256_file(p)

    (META_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "CASMI26 S34b Pure S28b Pool Rescue Meta",
                "id": "intoxicatinglips/casmi26-s34b-meta",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Assert ZERO .pyc / __pycache__ in META_DIR
    bad_files = [p for p in META_DIR.rglob("*") if "__pycache__" in p.parts or p.suffix == ".pyc"]
    assert not bad_files, f"Found forbidden bytecode files in {META_DIR}: {bad_files}"

    # 3) Build staged notebook: S28b Cells[0..42] untouched + Cell[43] S34b + S28b Proof Cell[44] untouched!
    nb_out = copy.deepcopy(nb_src)
    c43_src = build_cell43_source(expected_shas)
    c43 = {
        "cell_type": "code",
        "execution_count": None,
        "id": "s34b-pure-s28b-pool-rescue-a",
        "metadata": {},
        "outputs": [],
        "source": c43_src.splitlines(keepends=True),
    }
    nb_out["cells"] = cells_src[:43] + [c43, cells_src[43]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb_out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 4) Write local kernel-metadata.json (S28b exact sources + ONLY 4 clean datasets!)
    km_src = json.loads(S28B_KM.read_text(encoding="utf-8"))
    add_ds = [
        "ahmedberatozer/casmi26-dreamsfp-d2",
        "intoxicatinglips/casmi26-wave10-dreamsnx",
        "intoxicatinglips/casmi26-s22-xphys-np",
        "intoxicatinglips/casmi26-s34b-meta",
    ]
    ds_list = list(km_src["dataset_sources"])
    for d in add_ds:
        if d not in ds_list:
            ds_list.append(d)

    km_out = copy.deepcopy(km_src)
    km_out["id"] = "intoxicatinglips/casmi26-s34b-pure-s28b-pool-rescue"
    km_out["title"] = "CASMI26 S34b Pure S28b Pool Rescue"
    km_out["code_file"] = OUT_NB.name
    km_out["dataset_sources"] = ds_list
    OUT_KM.write_text(json.dumps(km_out, indent=2) + "\n", encoding="utf-8")

    # 5) Re-read and hard-verify ALL invariants!
    nb_re = json.loads(OUT_NB.read_text(encoding="utf-8"))
    assert len(nb_re["cells"]) == 45
    assert hash_obj(nb_re["cells"][:43]) == EXPECTED_S28B_CELLS_0_42_SHA, "FATAL: Cells[0..42] drifted from S28b!"
    assert hash_obj(nb_re["cells"][44]) == EXPECTED_S28B_PROOF_CELL_SHA, "FATAL: Proof Cell drifted from S28b!"
    nb_size = OUT_NB.stat().st_size
    assert nb_size < 990_000, f"Staged notebook exceeds Kaggle size budget: {nb_size:,d} B >= 990,000 B"

    # Assert ZERO forbidden S32/S33/BT-4 references in Cell[43] or meta code
    for forbidden in ("s32_l0_r2only_model", "bt4_molnet", "s33_adaptive_r1", "casmi26-s32-", "casmi26-s33-"):
        assert forbidden not in c43_src, f"Forbidden token {forbidden!r} in Cell[43]!"
        for ds in ds_list:
            assert forbidden not in ds, f"Forbidden dataset {ds!r} in kernel-metadata.json!"

    meta_bytes = sum(p.stat().st_size for p in META_DIR.rglob("*") if p.is_file())
    print(f"[STAGE OK] S34b-PureS28b-PoolRescue-A staged locally (ZERO Kaggle uploads/pushes!):")
    print(f"  Notebook : {OUT_NB} ({nb_size:,d} B, 45 cells)")
    print(f"  S28b[0..42] SHA : {EXPECTED_S28B_CELLS_0_42_SHA} (100% BYTE-IDENTICAL!)")
    print(f"  S28b Proof SHA  : {EXPECTED_S28B_PROOF_CELL_SHA} (100% BYTE-IDENTICAL!)")
    print(f"  Meta dataset    : {META_DIR} ({meta_bytes / (1024*1024):.2f} MB, {len(expected_shas)} SHAs pinned)")
    print(f"  Config          : max_replace={cfg['max_replace']}, min_margin={cfg['min_margin']}, lib_max_cap={cfg['lib_max_cap']}, icegl_veto=True, uncov_tail_only=True")
    print(f"  Datasets added  : {add_ds} (total={len(ds_list)})")


if __name__ == "__main__":
    main()
