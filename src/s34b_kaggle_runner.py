"""S34b Production Kaggle Runner: `S34b-PureS28b-PoolRescue-A` (Pure `0.531` `S28b` + Real `ICE/GL`-Gated Pool Rescue).

Strict Guarantees (`cdx(max)` Design A Binding Spec):
  - `Cells[0..42]` & `Proof Cell[44]` are **100.000% BYTE-IDENTICAL** to live-verified `0.531` `S28b`!
  - ZERO `A1`, ZERO `S31a`, ZERO `S32-L0-R2ONLY`, ZERO `S33-AdaptiveR1`, ZERO `BT-4`, ZERO `W1`!
  - Exact Toggle: `S34B_RESCUE_ENABLED=0` -> TRUE NO-WRITE (exact `S28b 0.531` inode/mtime/SHA untouched!).
  - REAL `ICEBERG 2.1 + GLACIER` Veto on Step-4 passing fish candidates (reusing `/kaggle/working/ice_site`).
  - Uncovered fish candidates are STRICTLY locked to Tier 2 (slots `23..25`, ZERO uncovered insertions above slot 23!).
  - `0` Rank-1 flips (`fin[0] == s28b[0]`), kept incumbents preserve exact `S28b` order.
  - 100% SHA-256 authenticated modules, configs, pools (`909 MB pool_fp.npy`), and checkpoints (zero `.pyc`).
  - Exception-safe atomic commit: `tmp` -> re-read -> validate -> backup -> `os.replace` VERY LAST;
    any pre-commit error/timeout/breaker falls back cleanly to **100.000% BIT-EXACT `S28b (0.531)`**!
"""
from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

S34B_START_MAX_H = 7.25
S34B_TOTAL_BUDGET_S = 1200.0
S34B_MIN_MEM_AVAIL_MB = 3072.0
S34B_MIN_FREE_DISK_MB = 512.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def mem_stats() -> dict[str, float]:
    vm_rss = vm_hwm = mem_avail = -1.0
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("VmRSS:"):
                vm_rss = round(float(ln.split()[1]) / 1024.0, 1)
            elif ln.startswith("VmHWM:"):
                vm_hwm = round(float(ln.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("MemAvailable:"):
                mem_avail = round(float(ln.split()[1]) / 1024.0, 1)
                break
    except Exception:
        pass
    return dict(vm_rss_mb=vm_rss, proc_vmhwm_mb=vm_hwm, mem_avail_mb=mem_avail)


def free_disk_mb(path: Path) -> float:
    try:
        return round(float(shutil.disk_usage(str(path)).free) / (1024.0 * 1024.0), 1)
    except Exception:
        return -1.0


def load_authenticated_module(mod_name: str, path: Path, expected_sha: str):
    """Read raw source bytes ONCE, authenticate SHA-256 directly, and exec in memory (immune to .pyc)."""
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if not expected_sha or got != expected_sha:
        raise RuntimeError(f"SHA mismatch for {path.name}: got={got}, expected={expected_sha}")
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(path)
    exec(compile(raw.decode("utf-8"), str(path), "exec"), mod.__dict__)
    return mod, got


def _resolve_unique_asset(
    fname: str,
    pref_sub: str,
    env_k: str,
    input_root: Path,
    *,
    want_dir: bool = False,
) -> Path:
    ev = os.environ.get(env_k, "").strip()
    if ev:
        p = Path(ev)
        if (not want_dir) and p.is_dir():
            p = p / fname
        if (want_dir and p.is_dir()) or ((not want_dir) and p.is_file()):
            return p
        raise FileNotFoundError(f"S34b env override {env_k} missing {fname}: {p}")
    hits = sorted(p for p in input_root.rglob(fname) if (p.is_dir() if want_dir else p.is_file()))
    if pref_sub:
        ph = [p for p in hits if pref_sub in str(p)]
        if len(ph) == 1:
            return ph[0]
        if len(ph) > 1:
            raise RuntimeError(f"Ambiguous S34b asset {fname} under {pref_sub}: {ph}")
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 hit for {fname} under {input_root}, got {len(hits)}: {hits}")
    return hits[0]


def _load_libmax_map(work_dir: Path, globals_dict: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        try:
            ev = pd.read_parquet(str(ev_p), columns=["molecule_id", "library_max"])
            for k, v in ev.groupby("molecule_id")["library_max"].max().items():
                if v is not None and math.isfinite(float(v)):
                    out[str(k)] = float(v)
        except Exception:
            pass
    lg = globals_dict.get("LIB_MAX")
    if isinstance(lg, dict):
        for k, v in lg.items():
            try:
                fv = float(v)
                if math.isfinite(fv):
                    out[str(k)] = max(out.get(str(k), -1.0), fv)
            except Exception:
                pass
    return out


def _resolve_test_parquet(globals_dict: dict[str, Any], input_root: Path) -> Path:
    ev = os.environ.get("S34B_TEST_PQ", "").strip()
    if ev:
        p = Path(ev)
        if p.is_file():
            return p
        raise FileNotFoundError(f"S34B_TEST_PQ missing: {p}")
    comp = globals_dict.get("COMP")
    if comp is not None and (Path(str(comp)) / "test.parquet").is_file():
        return Path(str(comp)) / "test.parquet"
    hits = sorted(
        [p for p in input_root.rglob("test.parquet") if "sample_submission" not in str(p)],
        key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))),
    )
    if not hits:
        raise FileNotFoundError(f"Could not locate test.parquet under {input_root}")
    return hits[0]


def run_s34b_pure_s28b_rescue(
    *,
    globals_dict: dict[str, Any],
    expected_shas: dict[str, str],
    asset_paths: dict[str, Path],
    work_dir: Path | None = None,
    is_rerun: bool | None = None,
    rescue_enabled: bool | None = None,
    input_root: Path = Path("/kaggle/input"),
    _fault_hook: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute pure-downstream `S34b-PureS28b-PoolRescue-A` strictly over live-verified `0.531` `S28b`."""
    t0 = time.time()
    work = Path(work_dir) if work_dir is not None else Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
    rec_path = work / "000-s34b-pure-s28b-rescue-receipt.json"
    _env_rerun_raw = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    _env_rerun = (_env_rerun_raw.strip().lower() not in ("", "0", "false")) if _env_rerun_raw is not None else None
    _S_pre = globals_dict.get("_C2_E160_STATE")
    _state_rerun = bool(_S_pre["_is_rerun"]) if (isinstance(_S_pre, dict) and "_is_rerun" in _S_pre) else None
    if is_rerun is not None:
        rerun = bool(is_rerun)
    else:
        if (_env_rerun is not None) and (_state_rerun is not None) and (_env_rerun != _state_rerun):
            raise RuntimeError(
                f"Rerun flag disagreement: env KAGGLE_IS_COMPETITION_RERUN={_env_rerun} vs _C2_E160_STATE['_is_rerun']={_state_rerun}!"
            )
        if _state_rerun is not None:
            rerun = _state_rerun
        elif _env_rerun is not None:
            rerun = _env_rerun
        else:
            rerun = bool(globals_dict.get("IS_RERUN", False))
    rescue_on = bool(rescue_enabled) if rescue_enabled is not None else (
        os.environ.get("S34B_RESCUE_ENABLED", "1").strip().lower() not in ("0", "false", "")
    )
    force_fp16 = os.environ.get("S34B_FORCE_FP16", "").strip().lower() in ("1", "true")
    fh = _fault_hook or {}

    sub_path = work / "submission.csv"
    orig_sha = sha256_file(sub_path) if sub_path.is_file() else ""
    ms0 = mem_stats()
    entry_rss_mb = ms0["vm_rss_mb"]
    peak_rss_mb = entry_rss_mb
    disk0 = free_disk_mb(work)

    t_sess0 = globals_dict.get("NB_T0") or globals_dict.get("_SESSION_T0")
    sess_h = round((time.time() - float(t_sess0)) / 3600.0, 4) if isinstance(t_sess0, (int, float)) else -1.0

    rec: dict[str, Any] = dict(
        schema="s34b_pure_s28b_rescue_receipt_v1",
        status="init",
        is_rerun=rerun,
        rescue_enabled=rescue_on,
        session_start_h=sess_h,
        entry_rss_mb=entry_rss_mb,
        peak_rss_mb=peak_rss_mb,
        s34b_delta_rss_mb=0.0,
        mem_avail_mb=ms0["mem_avail_mb"],
        free_disk_mb=disk0,
        orig_s28b_submission_sha256=orig_sha,
        rank1_changed=0,
        n_mols_rescued=0,
        total_slots_replaced=0,
        n_uncovered_above_slot23=0,
        breaker_tripped=False,
    )
    committed_new_sub = False

    def _update_mem(tag: str) -> dict[str, float]:
        nonlocal peak_rss_mb
        ms = mem_stats()
        if ms["vm_rss_mb"] > peak_rss_mb:
            peak_rss_mb = ms["vm_rss_mb"]
        rec["peak_rss_mb"] = peak_rss_mb
        rec["s34b_delta_rss_mb"] = round(max(0.0, peak_rss_mb - entry_rss_mb), 1) if (entry_rss_mb >= 0 and peak_rss_mb >= 0) else -1.0
        rec["mem_avail_mb"] = ms["mem_avail_mb"]
        rec[f"mem_{tag}_mb"] = ms["vm_rss_mb"]
        return ms

    def _safe_write_receipt() -> None:
        try:
            if fh.get("fail_receipt_write"):
                raise OSError("Injected receipt write failure")
            rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        except Exception as _rexc:
            print(f"[S34b RECEIPT WRITE WARN] {type(_rexc).__name__}: {_rexc}", flush=True)
        try:
            print("[S34b-PureS28b RECEIPT]", json.dumps(rec, sort_keys=True), flush=True)
        except Exception:
            pass

    try:
        # 1) Exact NO-WRITE toggle -> 100.000% bit-exact S28b (0.531) untouched!
        if not rescue_on:
            rec.update(
                status="skipped_rescue_disabled",
                fallback_reason="S34B_RESCUE_ENABLED==0",
                submission_sha256=orig_sha,
                rescue_off_s28b_parity_ok=True,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        # 2) Pre-entry time & resource guards
        if rerun and sess_h >= 0.0 and sess_h > S34B_START_MAX_H:
            rec.update(status="preserved_s28b", fallback_reason=f"late_session:{sess_h}h>{S34B_START_MAX_H}h", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec
        if rerun and ((ms0["mem_avail_mb"] >= 0 and ms0["mem_avail_mb"] < S34B_MIN_MEM_AVAIL_MB) or (disk0 >= 0 and disk0 < S34B_MIN_FREE_DISK_MB)):
            rec.update(status="preserved_s28b", fallback_reason=f"low_resources:mem={ms0['mem_avail_mb']}MB,disk={disk0}MB", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        if not sub_path.is_file():
            raise FileNotFoundError(f"Missing S28b submission.csv at {sub_path}")

        if fh.get("fail_early"):
            raise RuntimeError("Injected S34b early failure")

        # 3) Verify ALL required meta SHA-256 hashes (embedded in Outer[43], zero circular trust!)
        meta_req = (
            "s34_downstream_rescue.py",
            "s34b_pure_s28b_rescue.py",
            "s34b_rescue_config.json",
            "lotus_extra_meta.parquet",
            "lotus_extra_fp10226.npy",
        )
        verified_shas: dict[str, str] = {}
        for fn in meta_req:
            p = asset_paths.get(fn)
            if p is None or not Path(p).is_file():
                raise FileNotFoundError(f"Missing verified S34b asset {fn}: {p}")
            got = sha256_file(Path(p))
            exp = expected_shas.get(fn, "")
            if not exp or got != exp:
                raise RuntimeError(f"SHA mismatch for {fn}: got={got}, expected={exp}")
            verified_shas[fn] = got
        rec["asset_shas"] = verified_shas

        mod_core, _ = load_authenticated_module("_s34b_mod_core", asset_paths["s34_downstream_rescue.py"], expected_shas["s34_downstream_rescue.py"])
        mod_p1, _ = load_authenticated_module("_s34b_mod_p1", asset_paths["s34b_pure_s28b_rescue.py"], expected_shas["s34b_pure_s28b_rescue.py"])

        cfg_dict = json.loads(asset_paths["s34b_rescue_config.json"].read_text(encoding="utf-8"))
        if cfg_dict.get("config_sha256") != expected_shas.get("s34b_config_inner_sha256"):
            raise RuntimeError("S34b config inner SHA mismatch!")
        cfg = mod_p1.verify_signed_s34b_config(cfg_dict)
        rec["config"] = cfg

        # 4) Verify S28b Outer[37] handoff (`_C2_E160_STATE` with _v10_out, _v9_out, _ice_out, _gl_out)
        S = globals_dict.get("_C2_E160_STATE")
        if not isinstance(S, dict):
            raise RuntimeError("Missing globals()['_C2_E160_STATE'] from S28b Outer[37]!")
        v10_inc = S.get("_v10_out") or {}
        v9_inc = S.get("_v9_out") or {}
        ice_inc = S.get("_ice_out") or {}
        gl_inc = S.get("_gl_out") or {}

        sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        if not rerun:
            dry_p = work / "s28b_d6_dryrun.csv"
            base_df = pd.read_csv(dry_p, dtype=str, keep_default_na=False) if dry_p.is_file() else sub_df.copy()
        else:
            base_df = sub_df.copy()

        expected_ids = None
        comp = globals_dict.get("COMP")
        if comp is not None and (Path(str(comp)) / "sample_submission.csv").is_file():
            expected_ids = pd.read_csv(Path(str(comp)) / "sample_submission.csv", dtype=str, keep_default_na=False)["molecule_id"].tolist()

        lib_max_map = _load_libmax_map(work, globals_dict)
        # In smoke dry-run, if all 12 smoke mols are exact library hits (lib_max=1.0), test full pipeline
        # cleanly by evaluating active_mids with lib_max < cap (or if smoke & 0 active, run dryrun on scored_mids with synthetic lib_max=0.40 ONLY in non-writing dryrun!)
        s28b_by_mid: dict[str, list[str]] = {}
        active_mids: list[str] = []
        scored_smoke_mids: list[str] = []
        for mid, raw_s in base_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
            s28b_by_mid[m] = cs[:25]
            if len(cs) >= 6 and m in v10_inc and m in v9_inc:
                scored_smoke_mids.append(m)
                lm = lib_max_map.get(m)
                if lm is not None and math.isfinite(float(lm)) and float(lm) < float(cfg["lib_max_cap"]):
                    active_mids.append(m)

        smoke_forced_dryrun = False
        if (not rerun) and (not active_mids) and scored_smoke_mids:
            # All 12 public smoke molecules are exact library hits (lib_max=1.0); exercise full GPU+ICE/GL codepath in non-writing dryrun!
            active_mids = list(scored_smoke_mids)
            smoke_forced_dryrun = True

        rec["n_active_mols"] = len(active_mids)
        rec["n_libmax_loaded"] = len(lib_max_map)
        rec["smoke_forced_dryrun"] = smoke_forced_dryrun

        if not active_mids:
            rec.update(
                status=("commit_dryrun_ok" if not rerun else "preserved_s28b_no_active"),
                submission_sha256=orig_sha,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        # 5) Resolve & SHA-pin ALL external assets (including 909 MB pool_fp.npy, s20_xphys_scores.py, V10/V9 ckpts!)
        deadline = t0 + S34B_TOTAL_BUDGET_S
        w10_p = _resolve_unique_asset("wave10_pubchem_d2_dnx.py", "", "S33B_W10_MOD", input_root)
        d2_p = _resolve_unique_asset("dreamsfp_d2.pt", "", "S33B_D2_PT", input_root)
        dnx42_p = _resolve_unique_asset("dreamsnx_s1_15k_seed42.pt", "", "S33B_DNX42_PT", input_root)
        dnx13_p = _resolve_unique_asset("dreamsnx_s1_15k_seed1337.pt", "", "S33B_DNX1337_PT", input_root)
        v4code_p = _resolve_unique_asset("code", "casmi26-v4b-models", "S33B_V4CODE", input_root, want_dir=True)
        bits_p = _resolve_unique_asset("fp_bits.npy", "casmi26-v2-pool", "S33B_FP_BITS", input_root)
        pool_meta_p = _resolve_unique_asset("pool_meta.parquet", "casmi26-v2-pool", "S34_POOL_META", input_root)
        pool_fp_p = _resolve_unique_asset("pool_fp.npy", "casmi26-v2-pool", "S34_POOL_FP", input_root)
        s22_s1_p = _resolve_unique_asset("s22_xphys_np384_s1.pt", "", "S34_S22_S1_PT", input_root)
        s22_s2_p = _resolve_unique_asset("s22_xphys_np384_s2.pt", "", "S34_S22_S2_PT", input_root)
        s20_mod_p = _resolve_unique_asset("s20_xphys_scores.py", "", "S34_S20_MOD", input_root)
        v10_fn = _resolve_unique_asset("final_v10_fwdfrag.pt", "", "S34_V10_FINAL_PT", input_root)
        v10_cv = _resolve_unique_asset("best_validation_v10_fwdfrag.pt", "", "S34_V10_CV_PT", input_root)
        v10_ckpts = [v10_fn, v10_cv]
        v9_fn = _resolve_unique_asset("final_v9_fwdfrag.pt", "", "S34_V9_FINAL_PT", input_root)
        v6_ov = os.environ.get("S34_V6_KIT", "").strip()
        v6_kit_p = Path(v6_ov) if v6_ov else (v10_fn.parent / "v6_phys_kit.py")
        if not v6_kit_p.is_file():
            v6_kit_p = _resolve_unique_asset("v6_phys_kit.py", "v10-fwdfrag", "S34_V6_KIT", input_root)
        magma_kit_p = v10_fn.parent / "magma_v2_kit.py"
        v10_kit_p = v10_fn.parent / "v10_fwdfrag_kit.py"
        v9_kit_p = v9_fn.parent / "v9_fwdfrag_kit.py"
        kit_dirs = [v10_fn.parent, v9_fn.parent, v6_kit_p.parent]

        w10_mod, _ = load_authenticated_module("_s34b_w10_mod", w10_p, expected_shas["wave10_pubchem_d2_dnx.py"])
        # Authenticate & register s20_xphys_physics + s20_xphys_model before s20_xphys_scores (imports `from src.s20_xphys_*`)
        s20_dir = s20_mod_p.parent
        s20_phys_p = s20_dir / "s20_xphys_physics.py"
        s20_mdl_p = s20_dir / "s20_xphys_model.py"
        if "src" not in sys.modules:
            _src_pkg = types.ModuleType("src")
            _src_pkg.__path__ = [str(s20_dir)]
            sys.modules["src"] = _src_pkg
        _m_phys, _ = load_authenticated_module("src.s20_xphys_physics", s20_phys_p, expected_shas["s20_xphys_physics.py"])
        sys.modules["src.s20_xphys_physics"] = _m_phys
        _m_mdl, _ = load_authenticated_module("src.s20_xphys_model", s20_mdl_p, expected_shas["s20_xphys_model.py"])
        sys.modules["src.s20_xphys_model"] = _m_mdl
        s20_mod, _ = load_authenticated_module("_s34b_s20_mod", s20_mod_p, expected_shas["s20_xphys_scores.py"])
        for _an, _ap in (
            ("fp_bits.npy", bits_p),
            ("pool_meta.parquet", pool_meta_p),
            ("pool_fp.npy", pool_fp_p),
            ("v6_phys_kit.py", v6_kit_p),
            ("magma_v2_kit.py", magma_kit_p),
            ("v10_fwdfrag_kit.py", v10_kit_p),
            ("v9_fwdfrag_kit.py", v9_kit_p),
        ):
            _eh = expected_shas.get(_an, "")
            if not _ap.is_file() or not _eh or sha256_file(_ap) != _eh:
                raise RuntimeError(f"External SHA mismatch or missing file for {_an}: {_ap}!")

        # P0 #1 FIX: Resolve test.parquet FIRST! Pure S28b (0.531) never writes effective_query_spectra.parquet,
        # so fall back cleanly to test_pq directly (exact same required columns verified by load_effective_query_spectra)!
        test_pq = _resolve_test_parquet(globals_dict, input_root)
        eff_ov = os.environ.get("S33B_EFF_SPEC_PQ", "").strip()
        if eff_ov:
            spec_pq = Path(eff_ov)
            spec_src = "env_override"
        elif (work / "effective_query_spectra.parquet").is_file():
            spec_pq = work / "effective_query_spectra.parquet"
            spec_src = "effective_query_spectra.parquet"
        else:
            spec_pq = test_pq
            spec_src = "test.parquet"
        rec["query_spectra_source"] = spec_src

        specs_by_mid, eff_st = mod_core.load_effective_query_spectra(spec_pq, set(active_mids), is_rerun=rerun)
        rec["eff_stats"] = eff_st
        if (not rerun) and int(eff_st.get("n_bad_spectra", 0)) > 0:
            raise RuntimeError(f"Commit smoke detected bad spectra: {eff_st}")

        test_df = pd.read_parquet(str(test_pq))
        spec_rows_by_mid = {
            str(m): list(g.itertuples(index=False))
            for m, g in test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))].groupby("molecule_id", sort=False)
        }

        sk_fn = mod_core.SafeTautScoreKey(max_tautomers=int(cfg["max_tautomers"]), max_transforms=int(cfg["max_transforms"]))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        is_cuda = (dev == "cuda")
        alloc0 = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2) if is_cuda else 0.0

        # 6) Step A: Per-CE D2+DNX Fishing from v2_pool U LOTUS (scores BOTH incumbents & fish on exact same scale!)
        fish_by_mid, d2_union, dnx_union, fish_st = mod_core.fish_and_score_dd_v2pool_lotus(
            active_mids=active_mids,
            post_s33_by_mid=s28b_by_mid,
            specs_by_mid=specs_by_mid,
            w10_mod=w10_mod,
            d2_pt=d2_p,
            dnx42_pt=dnx42_p,
            dnx13_pt=dnx13_p,
            v4code_dir=v4code_p,
            fp_bits_path=bits_p,
            pool_meta_path=pool_meta_p,
            pool_fp_path=pool_fp_p,
            lotus_meta_path=asset_paths["lotus_extra_meta.parquet"],
            lotus_fp_path=asset_paths["lotus_extra_fp10226.npy"],
            expected_shas=expected_shas,
            score_key_fn=sk_fn,
            k_fish=int(cfg["k_fish"]),
            ppm_tol=float(cfg["ppm_tol"]),
            min_mass_tol_da=float(cfg["min_mass_tol_da"]),
            device=dev,
            force_fp16=force_fp16,
        )
        rec["fish_stats"] = fish_st
        nonempty_fish = {m: cs for m, cs in fish_by_mid.items() if cs}
        if not nonempty_fish or time.time() > deadline:
            if not rerun:
                raise RuntimeError(f"Commit smoke degraded at Step A: nonempty_fish={len(nonempty_fish)}, timed_out={time.time() > deadline}")
            rec.update(status="preserved_s28b_no_fish_or_timeout", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 7) Step B: Score ONLY fish candidates with SHA-pinned 2-seed V10 + V9
        v10_f, v9_f, v109_st = mod_core.score_fish_v10_v9_gpu(
            nonempty_fish, spec_rows_by_mid,
            v10_ckpts=v10_ckpts, v9_ckpt=v9_fn, kit_dirs=kit_dirs,
            expected_shas=expected_shas, deadline_ts=deadline,
            device=dev, force_fp16=force_fp16,
        )
        rec["v10_v9_stats"] = v109_st
        if v109_st.get("timed_out") or time.time() > deadline:
            if not rerun:
                raise RuntimeError(f"Commit smoke timed out in Step B (V10/V9): {v109_st}")
            rec.update(status="preserved_s28b_timeout_v10_v9", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 8) Step C: Score BOTH incumbents & fish on exact same SHA-pinned 2xS22-NP384 scale!
        t_s22 = time.time()
        union_cands = {m: list(dict.fromkeys(s28b_by_mid[m] + nonempty_fish[m])) for m in nonempty_fish}
        m_s22_1 = m_s22_2 = None
        try:
            m_s22_1, _ = s20_mod.load_s20_xphys_model(s22_s1_p, device=dev, expected_sha256=expected_shas["s22_xphys_np384_s1.pt"])
            m_s22_2, _ = s20_mod.load_s20_xphys_model(s22_s2_p, device=dev, expected_sha256=expected_shas["s22_xphys_np384_s2.pt"])
            fwd_l, s22_st = s20_mod.score_molecules_xphys_fwd_multi(
                {m: spec_rows_by_mid.get(m, []) for m in nonempty_fish},
                union_cands, [m_s22_1, m_s22_2], device=dev, max_specs_fwd=12,
            )
            s22_1_u_all, s22_2_u_all = fwd_l[0], fwd_l[1]
        finally:
            m_s22_1 = m_s22_2 = None
            gc.collect()
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        rec["s22_stats"] = dict(secs=round(time.time() - t_s22, 2), n_mols=int(s22_st.get("n_mols_scored", 0)))
        if time.time() > deadline:
            rec.update(status="preserved_s28b_timeout_s22", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 9) Step D: Pre-filter passing fish candidates via 3-of-3 unanimous `{4P, XPhys, DD}` entry gate!
        passing_for_icegl: dict[str, list[str]] = {}
        for m in nonempty_fish:
            lm_use = 0.40 if smoke_forced_dryrun else lib_max_map.get(m)
            passing, _ = mod_p1.select_step4_passing_fish(
                s28b_by_mid[m],
                nonempty_fish[m],
                v10_u={**v10_inc.get(m, {}), **v10_f.get(m, {})},
                v9_u={**v9_inc.get(m, {}), **v9_f.get(m, {})},
                s22_1_u=s22_1_u_all.get(m, {}),
                s22_2_u=s22_2_u_all.get(m, {}),
                d2_u=d2_union.get(m, {}),
                dnx_u=dnx_union.get(m, {}),
                lib_max=lm_use,
                score_key_fn=sk_fn,
                cfg=cfg,
            )
            if passing:
                passing_for_icegl[m] = passing
        rec["n_mols_passing_3of3"] = len(passing_for_icegl)
        rec["n_fish_passing_3of3"] = sum(len(v) for v in passing_for_icegl.values())

        # 10) Step E: REAL ICEBERG 2.1 + GLACIER scoring on ONLY the tiny Step-D passing fish set!
        rem_left = deadline - time.time()
        if rem_left <= 15.0:
            rec.update(status="preserved_s28b_timeout_before_icegl", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec
        rem_bgt = min(240.0, rem_left)
        ice_fish, gl_fish, icegl_st = mod_p1.score_passing_fish_ice_gl(
            passing_by_mid=passing_for_icegl,
            test_df=test_df,
            work_dir=work,
            input_root=input_root,
            expected_shas=expected_shas,
            device=dev,
            budget_s=rem_bgt,
        )
        rec["icegl_fish_stats"] = icegl_st
        if (not rerun) and passing_for_icegl and icegl_st.get("status") != "applied":
            raise RuntimeError(f"Commit smoke requires live ICE/GL scoring on passing fish, got: {icegl_st}")
        if time.time() > deadline:
            if not rerun:
                raise RuntimeError("Commit smoke exceeded deadline after Step E (ICE/GL)")
            rec.update(status="preserved_s28b_timeout_after_icegl", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 11) Step F: Apply `cdx(max)` Design A ICE/GL-Gated Rescue Gate per molecule!
        new_rows: list[str] = []
        rescued_records: list[dict[str, Any]] = []
        counts = collections.Counter()
        total_slots_rep = 0
        n_uncov_above23 = 0

        for mid, raw_s in base_df.itertuples(index=False, name=None):
            m = str(mid)
            if m not in passing_for_icegl:
                counts["passthrough"] += 1
                new_rows.append(str(raw_s))
                continue
            cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
            top25 = cs[:25]
            tail_ext = cs[25:]

            lm_use = 0.40 if smoke_forced_dryrun else lib_max_map.get(m)
            ice_u = {**(ice_inc.get(m, {}) if isinstance(ice_inc.get(m), dict) else {}), **(ice_fish.get(m, {}) if isinstance(ice_fish.get(m), dict) else {})}
            gl_u = {**(gl_inc.get(m, {}) if isinstance(gl_inc.get(m), dict) else {}), **(gl_fish.get(m, {}) if isinstance(gl_fish.get(m), dict) else {})}

            fin25, rmeta = mod_p1.apply_s34b_icegl_gated_rescue_slate(
                top25,
                nonempty_fish[m],
                v10_u={**v10_inc.get(m, {}), **v10_f.get(m, {})},
                v9_u={**v9_inc.get(m, {}), **v9_f.get(m, {})},
                s22_1_u=s22_1_u_all.get(m, {}),
                s22_2_u=s22_2_u_all.get(m, {}),
                d2_u=d2_union.get(m, {}),
                dnx_u=dnx_union.get(m, {}),
                ice_u=ice_u,
                gl_u=gl_u,
                lib_max=lm_use,
                score_key_fn=sk_fn,
                cfg=cfg,
            )
            counts[rmeta["reason"]] += 1
            if rmeta["applied"]:
                total_slots_rep += int(rmeta["n_replaced"])
                for rk, t_lbl in rmeta.get("inserted_tiers", []):
                    if t_lbl == "tier2_tail_23_25" and rk < max(2, len(top25) - 2):
                        n_uncov_above23 += 1
                rescued_records.append(dict(mid=m, n_replaced=rmeta["n_replaced"], inserted_ranks=rmeta["inserted_ranks"], inserted_tiers=rmeta.get("inserted_tiers", []), tier=rmeta["tier"], ev_top_new=rmeta.get("ev_top_new")))
                new_rows.append(";".join(fin25 + tail_ext))
            else:
                new_rows.append(str(raw_s))

        if n_uncov_above23 != 0:
            raise RuntimeError(f"FATAL: {n_uncov_above23} uncovered insertions above slot 23!")
        n_mols_rescued = len(rescued_records)
        breaker_lim = max(int(cfg["breaker_min_mols"]), int(math.floor(float(cfg["breaker_max_frac"]) * len(active_mids))))
        breaker_tripped = bool(n_mols_rescued > breaker_lim)

        out_df = base_df.copy()
        if not breaker_tripped:
            out_df["smiles"] = new_rows
        val = mod_core.validate_s34_vs_s33_df(out_df, base_df, expected_ids=expected_ids, max_replace=int(cfg["max_replace"]))
        if val["pillar1_rank1_changed"] != 0:
            raise RuntimeError(f"FATAL: Rank-1 changed on {val['pillar1_rank1_changed']} molecules!")

        alloc_after = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2) if is_cuda else 0.0
        _update_mem("end")

        # 12) Commit Smoke vs Active Rerun
        if not rerun:
            out_df.to_csv(work / "s34b_pure_s28b_rescue_dryrun.csv", index=False)
            after_sha = sha256_file(sub_path)
            if after_sha != orig_sha:
                raise RuntimeError("Commit smoke unexpectedly modified submission.csv!")
            rec.update(
                status="commit_dryrun_ok",
                counts=dict(counts),
                validation=val,
                rank1_changed=0,
                n_mols_rescued=int(val["n_mols_rescued"]),
                total_slots_replaced=int(val["total_slots_replaced"]),
                n_uncovered_above_slot23=0,
                breaker_tripped=breaker_tripped,
                rescued_records=rescued_records[:30],
                cuda_alloc_delta_mb=round(alloc_after - alloc0, 2),
                submission_sha256=after_sha,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        if breaker_tripped or out_df.equals(sub_df):
            rec.update(
                status=("preserved_s28b_breaker" if breaker_tripped else "preserved_s28b_zero_changes"),
                counts=dict(counts),
                validation=val,
                breaker_tripped=breaker_tripped,
                breaker_limit=breaker_lim,
                submission_sha256=orig_sha,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        # Exception-safe atomic commit (os.replace VERY LAST!)
        tmp_p = work / "submission.s34b.tmp"
        if fh.get("fail_csv_serialize"):
            raise OSError("Injected CSV serialize failure")
        out_df.to_csv(tmp_p, index=False)
        re_df = pd.read_csv(tmp_p, dtype=str, keep_default_na=False)
        if not re_df.equals(out_df):
            raise RuntimeError("Re-read submission.s34b.tmp mismatch!")
        mod_core.validate_s34_vs_s33_df(re_df, sub_df, expected_ids=expected_ids, max_replace=int(cfg["max_replace"]))
        expected_new_sha = sha256_file(tmp_p)
        sub_df.to_csv(work / "submission_pre_s34b.csv", index=False)

        if fh.get("fail_before_replace"):
            raise RuntimeError("Injected pre-replace failure")

        os.replace(tmp_p, sub_path)
        committed_new_sub = True

        post_sha = expected_new_sha
        post_reread_ok = False
        try:
            if fh.get("fail_after_replace"):
                raise RuntimeError("Injected post-replace failure")
            post_sha = sha256_file(sub_path)
            post_reread_ok = bool(pd.read_csv(sub_path, dtype=str, keep_default_na=False).equals(out_df) and post_sha == expected_new_sha)
        except Exception as _pexc:
            rec["post_commit_warn"] = f"{type(_pexc).__name__}:{_pexc}"

        rec.update(
            status="applied_s34b_pure_s28b_rescue",
            counts=dict(counts),
            validation=val,
            rank1_changed=0,
            n_mols_rescued=int(val["n_mols_rescued"]),
            total_slots_replaced=int(val["total_slots_replaced"]),
            n_uncovered_above_slot23=0,
            breaker_tripped=False,
            rescued_records=rescued_records[:40],
            cuda_alloc_delta_mb=round(alloc_after - alloc0, 2),
            submission_sha256=post_sha,
            post_reread_ok=post_reread_ok,
            elapsed_s=round(time.time() - t0, 2),
        )
        return rec

    except Exception as _exc:
        _update_mem("err")
        if committed_new_sub:
            rec.update(
                status="applied_with_post_warn",
                post_commit_warn=f"exception:{type(_exc).__name__}:{_exc}",
                submission_sha256=sha256_file(sub_path) if sub_path.is_file() else "",
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec
        cur_sha = sha256_file(sub_path) if sub_path.is_file() else orig_sha
        rec.update(
            status="preserved_s28b",
            fallback_reason=f"exception:{type(_exc).__name__}:{_exc}",
            traceback=traceback.format_exc()[-1500:],
            submission_sha256=cur_sha,
            elapsed_s=round(time.time() - t0, 2),
        )
        assert cur_sha == orig_sha, "Pre-commit exception failed to preserve exact S28b submission.csv!"
        if not rerun:
            _safe_write_receipt()
            raise
        return rec
    finally:
        gc.collect()
        _safe_write_receipt()
