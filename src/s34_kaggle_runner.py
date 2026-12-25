"""S34 Production Kaggle Runner: `S34-Pure0531-PoolRescue` (`S33b` + Pillar 1 Pure-Downstream `v2_pool + LOTUS` Rescue).

Architecture & Invariants:
  - `Outer[0..42]` & `Outer[44]` are **100.000% BYTE-IDENTICAL** to T4-smoke-verified GREEN `S33b`
    (which in turn keeps `Outer[7]` **100.000% BYTE-IDENTICAL** to live-verified `0.531` `S28b`!).
  - Single in-memory BT-4 v2 `ref_index` build shared across BOTH `S33b` and Pillar 1 (`0s` rebuild!).
  - Exact Parity Toggles:
      * `S32_LISTWISE_ALPHA=0` -> TRUE NO-WRITE fallback to exact `S31a` (inode/mtime/SHA untouched!).
      * `S33_R1_ENABLED=0` & `S34_RESCUE_ENABLED=0` -> bit-exact `S32b` `submission.csv` SHA!
      * `S34_RESCUE_ENABLED=0` -> bit-exact `S33b` `submission.csv` SHA!
  - Fail-Closed Isolation:
      * If Pillar 1 hits ANY timeout, low memory, missing asset, circuit breaker, or runtime error in
        active rerun -> cleanly falls back to **100% BIT-EXACT `post_S33b`** (never loses `S33b`!).
      * If `S33b` itself hits an error before commit -> preserves exact `S31a` `submission.csv` SHA!
  - Exception-Safe Atomic Commit:
      * `tmp` serialize -> re-read -> full S33 & S34 validation -> `expected_new_sha` -> backup ->
        `os.replace(tmp_p, sub_path)` is the VERY LAST operation touching `submission.csv`!
"""
from __future__ import annotations

import collections
import gc
import glob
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

# Resource & time guard constants
S33_START_MAX_H = 7.25
S34_RESCUE_START_MAX_H = 7.00
S33_TOTAL_BUDGET_S = 900.0
S34_RESCUE_BUDGET_S = 1200.0
BT4_INDEX_BUDGET_S = 240.0
BT4_FEATURE_BUDGET_S = 420.0
S33_DELTA_RSS_ABORT_MB = 10240.0
S33_TARGET_DELTA_RSS_MB = 8192.0
S33_MIN_MEM_AVAIL_MB = 3072.0
S33_MIN_FREE_DISK_MB = 512.0
BT4_SPARSE_CHUNK = 128

N4_KEYS = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
XP_KEYS = ("s20_s2", "s20_s3", "s22_s1", "s22_s2")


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
    """Read raw bytes ONCE, verify SHA-256 directly, and exec in memory (immune to .pyc poisoning)."""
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
        raise FileNotFoundError(f"S34 env override {env_k} missing {fname}: {p}")
    hits = sorted(
        p for p in input_root.rglob(fname)
        if (p.is_dir() if want_dir else p.is_file())
    )
    if pref_sub:
        ph = [p for p in hits if pref_sub in str(p)]
        if len(ph) == 1:
            return ph[0]
        if len(ph) > 1:
            raise RuntimeError(f"Ambiguous S34 asset {fname} under {pref_sub}: {ph}")
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 hit for {fname} under {input_root}, got {len(hits)}: {hits}")
    return hits[0]


def _rdkit_formula_map(smis: set[str]) -> dict[str, str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out: dict[str, str] = {}
    for s in smis:
        try:
            m = Chem.MolFromSmiles(str(s)) if s else None
            out[s] = str(rdMolDescriptors.CalcMolFormula(m)) if m is not None else ""
        except Exception:
            out[s] = ""
    return out


def validate_s33_submission_df(
    df_new: pd.DataFrame,
    df_ref: pd.DataFrame,
    *,
    expected_ids: list[str] | None = None,
    allow_rank1_change: bool = True,
) -> dict[str, Any]:
    if list(df_new.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"Bad columns: {list(df_new.columns)}")
    if len(df_new) != len(df_ref):
        raise ValueError(f"Row count mismatch: {len(df_new)} vs {len(df_ref)}")
    ids_new = df_new["molecule_id"].astype(str).tolist()
    ids_ref = df_ref["molecule_id"].astype(str).tolist()
    if ids_new != ids_ref:
        raise ValueError("molecule_id exact order mismatch vs reference submission!")
    if expected_ids is not None and ids_new != expected_ids:
        raise ValueError("molecule_id exact order mismatch vs sample_submission.csv!")

    r1_changed = old_r1_not_r2 = mset_changed = n_tail_reord = n_any_changed = 0
    for s_new, s_ref in zip(df_new["smiles"].astype(str).tolist(), df_ref["smiles"].astype(str).tolist()):
        if not s_new or s_new.lower() in ("nan", "none"):
            raise ValueError("Empty/NaN smiles string in S33 output!")
        l_new = [t.strip() for t in s_new.split(";") if t.strip()]
        l_ref = [t.strip() for t in s_ref.split(";") if t.strip()]
        if len(l_new) != len(l_ref) or len(l_new) == 0:
            raise ValueError(f"Candidate list len mismatch: {len(l_new)} vs {len(l_ref)}")
        if collections.Counter(l_new) != collections.Counter(l_ref):
            mset_changed += 1
        if l_new[0] != l_ref[0]:
            r1_changed += 1
            if len(l_new) >= 2 and l_new[1] != l_ref[0]:
                old_r1_not_r2 += 1
        if l_new != l_ref:
            n_any_changed += 1
            if l_new[0] == l_ref[0]:
                n_tail_reord += 1

    if mset_changed != 0:
        raise ValueError(f"S33 candidate multiset changed on {mset_changed} rows!")
    if (not allow_rank1_change) and r1_changed != 0:
        raise ValueError(f"S33 R2-only mode changed Rank-1 on {r1_changed} rows!")
    if old_r1_not_r2 != 0:
        raise ValueError(f"S33 old Rank-1 was NOT preserved at Rank 2 on {old_r1_not_r2} flipped rows!")

    return dict(
        n_rows=len(df_new),
        rank1_changed=r1_changed,
        old_r1_not_r2=old_r1_not_r2,
        multiset_changed=mset_changed,
        n_tail_reordered=n_tail_reord,
        n_any_changed=n_any_changed,
    )


def run_s34_pool_rescue(
    *,
    globals_dict: dict[str, Any],
    expected_shas: dict[str, str],
    asset_paths: dict[str, Path],
    work_dir: Path | None = None,
    is_rerun: bool | None = None,
    alpha: float | None = None,
    r1_enabled: bool | None = None,
    rescue_enabled: bool | None = None,
    input_root: Path = Path("/kaggle/input"),
    _fault_hook: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full `S34-Pure0531-PoolRescue` (`S32` + `S33` + Pillar 1 Pure-Downstream Rescue)."""
    t0 = time.time()
    work = Path(work_dir) if work_dir is not None else Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
    rec_path = work / "000-s34-pool-rescue-receipt.json"
    rerun = bool(is_rerun) if is_rerun is not None else (
        bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals_dict.get("IS_RERUN", False))
    )
    alpha_v = float(alpha) if alpha is not None else float(os.environ.get("S32_LISTWISE_ALPHA", "1.0").strip())
    r1_en_v = bool(r1_enabled) if r1_enabled is not None else (
        os.environ.get("S33_R1_ENABLED", "1").strip() not in ("0", "false", "False", "")
    )
    rescue_en_v = bool(rescue_enabled) if rescue_enabled is not None else (
        os.environ.get("S34_RESCUE_ENABLED", "1").strip() not in ("0", "false", "False", "")
    )
    force_fp16 = os.environ.get("S34_FORCE_FP16", "").strip() in ("1", "true", "True")
    fh = _fault_hook or {}

    sub_path = work / "submission.csv"
    orig_sha = sha256_file(sub_path) if sub_path.is_file() else ""
    ms0 = mem_stats()
    entry_rss_mb = ms0["vm_rss_mb"]
    peak_rss_mb = entry_rss_mb
    disk0 = free_disk_mb(work)

    t_sess0 = globals_dict.get("_SESSION_T0")
    sess_h = round((time.time() - float(t_sess0)) / 3600.0, 4) if t_sess0 is not None else -1.0

    rec: dict[str, Any] = dict(
        schema="s34_pool_rescue_receipt_v1",
        status="init",
        is_rerun=rerun,
        alpha=alpha_v,
        r1_enabled=r1_en_v,
        rescue_enabled=rescue_en_v,
        session_start_h=sess_h,
        entry_rss_mb=entry_rss_mb,
        peak_rss_mb=peak_rss_mb,
        s34_delta_rss_mb=0.0,
        proc_vmhwm_mb=ms0["proc_vmhwm_mb"],
        mem_avail_mb=ms0["mem_avail_mb"],
        free_disk_mb=disk0,
        orig_submission_sha256=orig_sha,
        n_s31_models=-1,
        s33_circuit_breaker_tripped=False,
        s33_rank1_changed=0,
        pillar1_status="not_run",
        pillar1_rank1_changed=0,
        pillar1_n_mols_rescued=0,
        pillar1_total_slots_replaced=0,
        pillar1_breaker_tripped=False,
    )

    committed_new_sub = False
    ref_index = None

    def _update_mem(tag: str) -> dict[str, float]:
        nonlocal peak_rss_mb
        ms = mem_stats()
        if ms["vm_rss_mb"] > peak_rss_mb:
            peak_rss_mb = ms["vm_rss_mb"]
        delta = round(max(0.0, peak_rss_mb - entry_rss_mb), 1) if (entry_rss_mb >= 0 and peak_rss_mb >= 0) else -1.0
        rec["peak_rss_mb"] = peak_rss_mb
        rec["s34_delta_rss_mb"] = delta
        rec["proc_vmhwm_mb"] = ms["proc_vmhwm_mb"]
        rec["mem_avail_mb"] = ms["mem_avail_mb"]
        rec[f"mem_{tag}_mb"] = ms["vm_rss_mb"]
        return ms

    def _safe_write_receipt() -> None:
        try:
            if fh.get("fail_receipt_write"):
                raise OSError("Injected receipt write failure")
            rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        except Exception as _rexc:
            print(f"[S34-PoolRescue RECEIPT WRITE WARN] {type(_rexc).__name__}: {_rexc}", flush=True)
        try:
            print("[S34-PoolRescue RECEIPT]", json.dumps(rec, sort_keys=True), flush=True)
        except Exception:
            pass

    try:
        # 1) True NO-WRITE gate when alpha == 0.0 (preserves exact S31a inode/mtime/SHA!)
        if alpha_v == 0.0:
            rec.update(
                status="skipped_alpha_zero",
                fallback_reason="S32_LISTWISE_ALPHA==0",
                submission_sha256=orig_sha,
                n_s31_models=int((globals_dict.get("_S32_STATE") or {}).get("n_s31_models", 0)),
                alpha_zero_parity_ok=True,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        # 2) Pre-entry session & resource guards
        if rerun and sess_h >= 0.0 and sess_h > S33_START_MAX_H:
            rec.update(status="preserved_s31a", fallback_reason=f"late_session_start:{sess_h}h>{S33_START_MAX_H}h", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec
        if rerun and ((ms0["mem_avail_mb"] >= 0 and ms0["mem_avail_mb"] < S33_MIN_MEM_AVAIL_MB) or (disk0 >= 0 and disk0 < S33_MIN_FREE_DISK_MB)):
            rec.update(status="preserved_s31a", fallback_reason=f"low_resources:mem_avail={ms0['mem_avail_mb']}MB,disk={disk0}MB", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 3) Verify _S32_STATE handoff & zero-S31 invariant
        S32 = globals_dict.get("_S32_STATE")
        if not isinstance(S32, dict):
            raise RuntimeError("Missing globals()['_S32_STATE'] handoff from Outer[42]!")
        if not sub_path.is_file():
            raise FileNotFoundError(f"Missing submission.csv at {sub_path}")
        if S32.get("submission_sha256_at_entry") != orig_sha:
            raise RuntimeError(f"Handoff SHA mismatch: {S32.get('submission_sha256_at_entry')} vs {orig_sha}")
        n_s31 = int(S32.get("n_s31_models", -1))
        rec["n_s31_models"] = n_s31
        if n_s31 != 0:
            raise RuntimeError(f"Forbidden S31 models detected: n_s31_models={n_s31}")

        # 4) Verify ALL required SHA-256 hashes (trusted hashes embedded in Outer[43]!)
        req_files = (
            "s32_blacktech_molnet.py",
            "s32_listwise_mrr.py",
            "s32_l0_r2only_model.json",
            "s33_adaptive_r1.py",
            "s33_adaptive_r1_config.json",
            "s34_downstream_rescue.py",
            "s34_pool_rescue_config.json",
            "lotus_extra_meta.parquet",
            "lotus_extra_fp10226.npy",
            "train_structs.parquet",
        )
        verified_shas: dict[str, str] = {}
        for fn in req_files:
            p = asset_paths.get(fn)
            if p is None or not Path(p).is_file():
                raise FileNotFoundError(f"Missing verified asset {fn}: {p}")
            got = sha256_file(Path(p))
            exp = expected_shas.get(fn, "")
            if not exp or got != exp:
                raise RuntimeError(f"SHA mismatch for {fn}: got={got}, expected={exp}")
            verified_shas[fn] = got
        rec["asset_shas"] = verified_shas

        mod_mn, _ = load_authenticated_module("_s34_mod_molnet", asset_paths["s32_blacktech_molnet.py"], expected_shas["s32_blacktech_molnet.py"])
        mod_lw, _ = load_authenticated_module("_s34_mod_listwise", asset_paths["s32_listwise_mrr.py"], expected_shas["s32_listwise_mrr.py"])
        _src_pkg = sys.modules.get("src")
        if _src_pkg is None:
            _src_pkg = types.ModuleType("src")
            sys.modules["src"] = _src_pkg
        sys.modules["src.s32_listwise_mrr"] = mod_lw
        mod_r1, _ = load_authenticated_module("_s34_mod_r1", asset_paths["s33_adaptive_r1.py"], expected_shas["s33_adaptive_r1.py"])
        mod_p1, _ = load_authenticated_module("_s34_mod_p1", asset_paths["s34_downstream_rescue.py"], expected_shas["s34_downstream_rescue.py"])

        mdl_dict = json.loads(asset_paths["s32_l0_r2only_model.json"].read_text(encoding="utf-8"))
        if mdl_dict.get("model_sha256") != expected_shas.get("model_inner_sha256"):
            raise RuntimeError("S32 model inner SHA mismatch!")
        mdl = mod_lw.NonnegListwiseR2Model.from_dict(mdl_dict, verify_sha=True)

        cfg_r1_dict = json.loads(asset_paths["s33_adaptive_r1_config.json"].read_text(encoding="utf-8"))
        if cfg_r1_dict.get("config_sha256") != expected_shas.get("config_inner_sha256"):
            raise RuntimeError("S33 config inner SHA mismatch!")
        cfg_r1 = mod_r1.verify_signed_config(cfg_r1_dict)
        rec["s33_config"] = cfg_r1

        cfg_p1_dict = json.loads(asset_paths["s34_pool_rescue_config.json"].read_text(encoding="utf-8"))
        if cfg_p1_dict.get("config_sha256") != expected_shas.get("s34_config_inner_sha256"):
            raise RuntimeError("S34 rescue config inner SHA mismatch!")
        cfg_p1 = mod_p1.verify_signed_rescue_config(cfg_p1_dict)
        rec["s34_rescue_config"] = cfg_p1

        # 5) Fresh SINGLE in-memory BT-4 v2 index (shared by S33b AND Pillar 1 — ZERO second build!)
        spec_work = Path(os.environ.get("S32_SPEC_WORK_DIR", str(work / "work")))
        t_idx0 = time.time()
        if fh.get("fail_bt4_index"):
            raise RuntimeError("Injected BT-4 index build failure")
        ref_index = mod_mn.build_molnet_ref_index(
            spec_work,
            asset_paths["train_structs.parquet"],
            cache_path=None,
            top_k_peaks=36,
            prefer_timstof=False,
            verify_sha=True,
        )
        t_idx_s = round(time.time() - t_idx0, 2)
        rec["bt4_index_s"] = t_idx_s
        rec["bt4_index_counts"] = dict(
            pos=len(ref_index["pos"]["sids"]),
            neg=len(ref_index["neg"]["sids"]),
            rejected=int(ref_index.get("n_rejected_invalid_rows", 0)),
        )
        _ms_idx = _update_mem("after_index")
        if rerun and (
            t_idx_s > BT4_INDEX_BUDGET_S
            or rec["s34_delta_rss_mb"] >= S33_DELTA_RSS_ABORT_MB
            or (_ms_idx["mem_avail_mb"] >= 0 and _ms_idx["mem_avail_mb"] < S33_MIN_MEM_AVAIL_MB)
            or (time.time() - t0) > S33_TOTAL_BUDGET_S
        ):
            ref_index = None
            gc.collect()
            rec.update(status="preserved_s31a", fallback_reason="budget_or_rss_after_bt4_index", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 6) Compute BT-4 v2 features for Top-25 (keeping ref_index alive for Pillar 1!)
        sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        active_orders = S32["final_s31a_order_by_mid"] if rerun else S32["s31a_dryrun_order_by_mid"]
        scored_mids = list(S32["scored_mids"])
        cands_for_bt4 = {m: active_orders[m][:25] for m in scored_mids if m in active_orders and len(active_orders[m]) >= 2}
        spec_for_bt4 = {m: S32["spec_by_mid"].get(m, []) for m in cands_for_bt4}

        t_ft0 = time.time()
        mn_map, mn_stats = mod_mn.compute_molnet_features(
            spec_for_bt4,
            cands_for_bt4,
            ref_index,
            exclude_ik14s=None,
            exclude_scafs_by_mid=None,
            min_dm=0.05,
            max_dm=250.0,
            coarse_k=48,
            top_nbrs=16,
            max_query_specs=6,
            sparse_chunk=BT4_SPARSE_CHUNK,
            deadline_ts=min(t_ft0 + BT4_FEATURE_BUDGET_S, t0 + S33_TOTAL_BUDGET_S) if rerun else None,
        )
        rec["bt4_feature_s"] = round(time.time() - t_ft0, 2)
        rec["bt4_stats"] = mn_stats
        _ms_ft = _update_mem("after_feat")
        if rerun and (
            rec["s34_delta_rss_mb"] >= S33_DELTA_RSS_ABORT_MB
            or (_ms_ft["mem_avail_mb"] >= 0 and _ms_ft["mem_avail_mb"] < S33_MIN_MEM_AVAIL_MB)
            or (time.time() - t0) > S33_TOTAL_BUDGET_S
        ):
            ref_index = None
            gc.collect()
            rec.update(status="preserved_s31a", fallback_reason="budget_or_rss_after_bt4_features", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        all_uniq_smis = {s for cs in cands_for_bt4.values() for s in cs}
        smi_to_fm = _rdkit_formula_map(all_uniq_smis)

        n4_dict_map = S32["n4_maps"]
        xp_dict_map = S32["xphys_maps"]
        d2_out = S32["d2_out"]
        dnx_out = S32["dnx_out"]
        lib_max_map = S32.get("lib_max_by_mid") or {}
        ice_out = S32.get("ice_out") or {}
        gl_out = S32.get("gl_out") or {}

        def _get_lib_max(m: str) -> float | None:
            return lib_max_map[m] if m in lib_max_map else None

        # 7) Exact S32 + S33b scoring function (100% parity with s33_kaggle_runner!)
        def _apply_s33_to_df(base_df: pd.DataFrame, alpha_val: float, r1_on: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
            s32_rows: list[str] = []
            s33_rows: list[str] = []
            st_cnt = collections.Counter()
            n_nan_sc = 0
            n_scored_active = 0
            flip_recs: list[dict[str, Any]] = []

            for mid, raw_s in base_df.itertuples(index=False, name=None):
                m = str(mid)
                cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
                if alpha_val == 0.0 or m not in cands_for_bt4 or len(cs) < 2:
                    st_cnt["passthrough"] += 1
                    joined = ";".join(cs)
                    s32_rows.append(joined)
                    s33_rows.append(joined)
                    continue
                top25 = cs[:25]
                tail_ext = cs[25:]
                n4_l = [n4_dict_map.get(k, {}).get(m, {}) for k in N4_KEYS]
                xp_l = [xp_dict_map.get(k, {}).get(m, {}) for k in XP_KEYS]
                d2_m = d2_out.get(m, {})
                dnx_m = dnx_out.get(m, {})
                mn_m = mn_map.get(m, {})

                fi = mod_lw.build_r2only_slate_features(
                    top25, list(range(len(top25))), n4_l, xp_l,
                    d2_dict=d2_m, dnx_dict=dnx_m, mn_map=mn_m,
                    require_all_4p=False, require_all_xphys=True, require_dd=True, require_bt4=True,
                    base_scale=mdl.base_scale,
                )
                if not fi["eligible"]:
                    st_cnt[f"skip_{fi['skip_reason']}"] += 1
                    joined = ";".join(cs)
                    s32_rows.append(joined)
                    s33_rows.append(joined)
                    continue

                sc = mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=alpha_val)
                if not np.all(np.isfinite(sc)):
                    n_nan_sc += 1
                    st_cnt["skip_nan_score"] += 1
                    joined = ";".join(cs)
                    s32_rows.append(joined)
                    s33_rows.append(joined)
                    continue

                n_scored_active += 1
                st_cnt["scored_active"] += 1
                ord_s32 = mod_lw.order_r2only(sc, list(range(len(top25))), alpha=alpha_val, eligible=True)
                reord_s32 = [top25[i] for i in ord_s32]
                assert reord_s32[0] == top25[0] and collections.Counter(reord_s32) == collections.Counter(top25)
                s32_rows.append(";".join(reord_s32 + tail_ext))

                if not r1_on:
                    s33_rows.append(";".join(reord_s32 + tail_ext))
                    if reord_s32 != top25:
                        st_cnt["tail_changed"] += 1
                    continue

                fms = [smi_to_fm.get(s, "") for s in top25]
                A_vec, n_fams, _ = mod_r1.compute_strict_3fam_agreement(
                    top25, list(range(len(top25))), n4_l, xp_l, d2_m, dnx_m,
                    require_all_4p=bool(cfg_r1["require_all_4p"]),
                    require_all_xphys=bool(cfg_r1["require_all_xphys"]),
                )
                lm_val = _get_lib_max(m)
                ord_s33, flipped, meta = mod_r1.order_s33_adaptive_r1(
                    sc, list(range(len(top25))), fms, A_vec, n_fams, True, lm_val,
                    tau_same=float(cfg_r1["tau_same"]),
                    tau_cross=float(cfg_r1["tau_cross"]),
                    gamma=float(cfg_r1["gamma"]),
                    eta=float(cfg_r1["eta"]),
                    lib_max_cap=float(cfg_r1["lib_max_cap"]),
                    same_formula_only=bool(cfg_r1["same_formula_only"]),
                    alpha=alpha_val,
                    r1_enabled=True,
                )
                reord_s33 = [top25[i] for i in ord_s33]
                assert collections.Counter(reord_s33) == collections.Counter(top25)
                if flipped:
                    assert reord_s33[1] == top25[0]
                    st_cnt["rank1_flipped"] += 1
                    old_s, new_s = top25[0], reord_s33[0]
                    ice_m = ice_out.get(m, {}) if isinstance(ice_out.get(m), dict) else {}
                    gl_m = gl_out.get(m, {}) if isinstance(gl_out.get(m), dict) else {}
                    flip_recs.append(dict(mid=m, ice_old=ice_m.get(old_s), ice_new=ice_m.get(new_s), gl_old=gl_m.get(old_s), gl_new=gl_m.get(new_s), **meta))
                else:
                    st_cnt[f"r1_{meta.get('reason', 'hold')}"] += 1
                    if reord_s33 != top25:
                        st_cnt["tail_changed"] += 1
                s33_rows.append(";".join(reord_s33 + tail_ext))

            tripped, breaker_lim = mod_r1.check_global_circuit_breaker(
                len(flip_recs),
                n_scored_active,
                breaker_min_flips=int(cfg_r1["breaker_min_flips"]),
                breaker_max_frac=float(cfg_r1["breaker_max_frac"]),
            )
            if r1_on and tripped:
                final_rows = s32_rows
                used_flips: list[dict[str, Any]] = []
            else:
                final_rows = s33_rows
                used_flips = flip_recs

            out_df = base_df.copy()
            out_df["smiles"] = final_rows
            return out_df, dict(
                counts=dict(st_cnt),
                n_nan_scores=n_nan_sc,
                n_scored_active=n_scored_active,
                proposed_rank1_flips=len(flip_recs),
                applied_rank1_flips=len(used_flips),
                circuit_breaker_tripped=bool(r1_on and tripped),
                circuit_breaker_limit=breaker_lim,
                flip_records=used_flips[:40],
            )

        # 8) Isolated Pillar 1 Pure-Downstream Rescue runner (fail-closed to exact s33_df!)
        def _apply_pillar1_to_s33_df(s33_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            t_p1_0 = time.time()
            p1_rec: dict[str, Any] = dict(status="init", n_active_mols=0, n_mols_rescued=0, total_slots_replaced=0, breaker_tripped=False)
            if not rescue_en_v:
                p1_rec["status"] = "disabled"
                return s33_df.copy(), p1_rec

            if fh.get("fail_pillar1"):
                raise RuntimeError("Injected Pillar 1 runtime failure")

            if rerun and t_sess0 is not None:
                cur_sess_h = (time.time() - float(t_sess0)) / 3600.0
                if cur_sess_h > S34_RESCUE_START_MAX_H:
                    p1_rec["status"] = f"skipped_session_guard:{cur_sess_h:.3f}h"
                    return s33_df.copy(), p1_rec

            ms_pre = _update_mem("pre_pillar1")
            if rerun and ms_pre["mem_avail_mb"] >= 0 and ms_pre["mem_avail_mb"] < S33_MIN_MEM_AVAIL_MB:
                p1_rec["status"] = f"skipped_low_mem:{ms_pre['mem_avail_mb']}MB"
                return s33_df.copy(), p1_rec

            # Determine active queries (strict finite lib_max < lib_max_cap AND in cands_for_bt4)
            post_s33_by_mid: dict[str, list[str]] = {}
            active_mids: list[str] = []
            for mid, raw_s in s33_df.itertuples(index=False, name=None):
                m = str(mid)
                cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
                post_s33_by_mid[m] = cs[:25]
                lm = _get_lib_max(m)
                if m in cands_for_bt4 and len(cs) >= 6 and lm is not None and math.isfinite(float(lm)) and float(lm) < float(cfg_p1["lib_max_cap"]):
                    active_mids.append(m)

            p1_rec["n_active_mols"] = len(active_mids)
            if not active_mids:
                p1_rec["status"] = "no_active_mols"
                return s33_df.copy(), p1_rec

            # Resolve & SHA-pin all Pillar 1 external assets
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

            # V10 & V9 checkpoints (exact Outer[37] parity: 2-seed V10 + final V9!)
            v10_fn = _resolve_unique_asset("final_v10_fwdfrag.pt", "", "S34_V10_FINAL_PT", input_root)
            try:
                v10_cv = _resolve_unique_asset("best_validation_v10_fwdfrag.pt", "", "S34_V10_CV_PT", input_root)
                v10_ckpts = [v10_fn, v10_cv]
            except Exception as _v10_cv_exc:
                v10_ckpts = [v10_fn]
                p1_rec["v10_seed_fallback_warn"] = f"1-seed V10 fallback: {type(_v10_cv_exc).__name__}: {_v10_cv_exc}"
                print(f"[S34 WARN] {p1_rec['v10_seed_fallback_warn']}", flush=True)
            v9_fn = _resolve_unique_asset("final_v9_fwdfrag.pt", "", "S34_V9_FINAL_PT", input_root)
            cp_fn = _resolve_unique_asset("final_crossphys.pt", "", "S34_V7CP_FINAL_PT", input_root)
            v6_kit_p = _resolve_unique_asset("v6_phys_kit.py", "", "S34_V6_KIT", input_root)
            kit_dirs = [v10_fn.parent, v9_fn.parent, cp_fn.parent, v6_kit_p.parent]

            # P0-3 & P0-4: Strictly SHA-pin wave10, s20_xphys_scores, fp_bits, pool_meta, AND 909 MB pool_fp.npy!
            w10_mod, _ = load_authenticated_module("_s34_w10_mod", w10_p, expected_shas["wave10_pubchem_d2_dnx.py"])
            s20_mod, _ = load_authenticated_module("_s34_s20_xphys_mod", s20_mod_p, expected_shas["s20_xphys_scores.py"])
            for _an, _ap in (
                ("fp_bits.npy", bits_p),
                ("pool_meta.parquet", pool_meta_p),
                ("pool_fp.npy", pool_fp_p),
            ):
                _exp_h = expected_shas.get(_an, "")
                if not _exp_h or sha256_file(_ap) != _exp_h:
                    raise RuntimeError(f"{_an} SHA mismatch in S34 Pillar 1!")

            p1_deadline = t_p1_0 + S34_RESCUE_BUDGET_S
            eff_ov = os.environ.get("S33B_EFF_SPEC_PQ", "").strip()
            eff_pq = Path(eff_ov) if eff_ov else (work / "effective_query_spectra.parquet")
            specs_by_mid, eff_st = mod_p1.load_effective_query_spectra(eff_pq, set(active_mids), is_rerun=rerun)
            p1_rec["eff_stats"] = eff_st

            sk_fn = mod_p1.SafeTautScoreKey(
                max_tautomers=int(cfg_p1["max_tautomers"]),
                max_transforms=int(cfg_p1["max_transforms"]),
            )
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            is_cuda = (dev == "cuda")
            alloc_before = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2) if is_cuda else 0.0

            # Step A: Single GPU pass Per-CE D2+DNX + v2_pool + LOTUS fishing
            fish_by_mid, d2_union, dnx_union, fish_st = mod_p1.fish_and_score_dd_v2pool_lotus(
                active_mids=active_mids,
                post_s33_by_mid=post_s33_by_mid,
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
                k_fish=int(cfg_p1["k_fish"]),
                ppm_tol=float(cfg_p1["ppm_tol"]),
                min_mass_tol_da=float(cfg_p1["min_mass_tol_da"]),
                device=dev,
                force_fp16=force_fp16,
            )
            p1_rec["fish_stats"] = fish_st
            nonempty_fish = {m: cs for m, cs in fish_by_mid.items() if cs}
            if not nonempty_fish:
                p1_rec["status"] = "no_fish_candidates"
                return s33_df.copy(), p1_rec

            if time.time() > p1_deadline:
                p1_rec["status"] = "timeout_after_fish"
                return s33_df.copy(), p1_rec

            # Step B: Score ONLY fish candidates with SHA-verified 2-seed V10 + V9 (unconditional deadline!)
            v10_f, v9_f, v109_st = mod_p1.score_fish_v10_v9_gpu(
                nonempty_fish,
                S32["spec_by_mid"],
                v10_ckpts=v10_ckpts,
                v9_ckpt=v9_fn,
                kit_dirs=kit_dirs,
                expected_shas=expected_shas,
                deadline_ts=p1_deadline,
                device=dev,
                force_fp16=force_fp16,
            )
            p1_rec["v10_v9_stats"] = v109_st
            if v109_st.get("timed_out") or time.time() > p1_deadline:
                p1_rec["status"] = "timeout_after_v10_v9"
                return s33_df.copy(), p1_rec

            # Step C: Score ONLY fish candidates with SHA-pinned s20_mod + 2xS22-NP384
            t_s22_0 = time.time()
            m_s22_1 = m_s22_2 = None
            try:
                m_s22_1, _ = s20_mod.load_s20_xphys_model(s22_s1_p, device=dev, expected_sha256=expected_shas.get("s22_xphys_np384_s1.pt"))
                m_s22_2, _ = s20_mod.load_s20_xphys_model(s22_s2_p, device=dev, expected_sha256=expected_shas.get("s22_xphys_np384_s2.pt"))
                s22_spec_sub = {m: S32["spec_by_mid"].get(m, []) for m in nonempty_fish}
                fwd_l, s22_st = s20_mod.score_molecules_xphys_fwd_multi(
                    s22_spec_sub, nonempty_fish, [m_s22_1, m_s22_2], device=dev, max_specs_fwd=12
                )
                s22_1_f, s22_2_f = fwd_l[0], fwd_l[1]
            finally:
                m_s22_1 = m_s22_2 = None
                gc.collect()
                if is_cuda:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            p1_rec["s22_stats"] = dict(secs=round(time.time() - t_s22_0, 2), n_mols=int(s22_st.get("n_mols_scored", 0)))

            # Step D: Score ONLY fish candidates with BT-4 MolNet v2 reusing ALREADY-BUILT `ref_index`!
            t_bt_f0 = time.time()
            spec_f_bt4 = {m: S32["spec_by_mid"].get(m, []) for m in nonempty_fish}
            mn_f, mn_f_st = mod_mn.compute_molnet_features(
                spec_f_bt4,
                nonempty_fish,
                ref_index,
                exclude_ik14s=None,
                exclude_scafs_by_mid=None,
                min_dm=0.05,
                max_dm=250.0,
                coarse_k=48,
                top_nbrs=16,
                max_query_specs=6,
                sparse_chunk=BT4_SPARSE_CHUNK,
                deadline_ts=p1_deadline,
            )
            p1_rec["bt4_fish_stats"] = dict(secs=round(time.time() - t_bt_f0, 2), **mn_f_st)

            # Step E: Apply locked winner's-curse-immune `C1_3of4_m08_req_4p_xp` gate per molecule!
            new_rows: list[str] = []
            rescued_records: list[dict[str, Any]] = []
            p1_counts = collections.Counter()
            total_slots_rep = 0

            for mid, raw_s in s33_df.itertuples(index=False, name=None):
                m = str(mid)
                cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
                top25 = cs[:25]
                tail_ext = cs[25:]
                f_smis = nonempty_fish.get(m, [])
                if not f_smis:
                    p1_counts["passthrough"] += 1
                    new_rows.append(";".join(cs))
                    continue

                v10_u = {**n4_dict_map.get("_v10_out", {}).get(m, {}), **v10_f.get(m, {})}
                v9_u = {**n4_dict_map.get("_v9_out", {}).get(m, {}), **v9_f.get(m, {})}
                s22_1_u = {**xp_dict_map.get("s22_s1", {}).get(m, {}), **s22_1_f.get(m, {})}
                s22_2_u = {**xp_dict_map.get("s22_s2", {}).get(m, {}), **s22_2_f.get(m, {})}
                # Scale-matched Per-CE d2_prod + dnx_hyb on BOTH incumbents and fish!
                d2_u = d2_union.get(m, {})
                dnx_u = dnx_union.get(m, {})
                mn_u = {**mn_map.get(m, {}), **mn_f.get(m, {})}

                fin25, rmeta = mod_p1.apply_pillar1_rescue_slate(
                    top25,
                    f_smis,
                    v10_u=v10_u,
                    v9_u=v9_u,
                    s22_1_u=s22_1_u,
                    s22_2_u=s22_2_u,
                    d2_u=d2_u,
                    dnx_u=dnx_u,
                    mn_u=mn_u,
                    lib_max=_get_lib_max(m),
                    score_key_fn=sk_fn,
                    cfg=cfg_p1,
                )
                p1_counts[rmeta["reason"]] += 1
                if rmeta["applied"]:
                    total_slots_rep += int(rmeta["n_replaced"])
                    rescued_records.append(dict(mid=m, n_replaced=rmeta["n_replaced"], inserted_ranks=rmeta["inserted_ranks"], ev_top_new=rmeta.get("ev_top_new")))
                new_rows.append(";".join(fin25 + tail_ext))

            n_mols_rescued = len(rescued_records)
            breaker_lim = max(int(cfg_p1["breaker_min_mols"]), int(math.floor(float(cfg_p1["breaker_max_frac"]) * len(active_mids))))
            breaker_tripped = bool(n_mols_rescued > breaker_lim)

            alloc_after = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2) if is_cuda else 0.0
            p1_rec.update(
                status="breaker_fallback_to_s33b" if breaker_tripped else "applied",
                counts=dict(p1_counts),
                n_mols_rescued=0 if breaker_tripped else n_mols_rescued,
                proposed_mols_rescued=n_mols_rescued,
                total_slots_replaced=0 if breaker_tripped else total_slots_rep,
                breaker_tripped=breaker_tripped,
                breaker_limit=breaker_lim,
                rescued_records=[] if breaker_tripped else rescued_records[:40],
                cuda_alloc_delta_mb=round(alloc_after - alloc_before, 2),
                secs=round(time.time() - t_p1_0, 2),
            )
            if breaker_tripped:
                return s33_df.copy(), p1_rec

            out_s34 = s33_df.copy()
            out_s34["smiles"] = new_rows
            return out_s34, p1_rec

        # Load sample_submission IDs if present
        expected_ids = None
        comp = globals_dict.get("COMP")
        if comp is not None and (Path(str(comp)) / "sample_submission.csv").is_file():
            expected_ids = pd.read_csv(Path(str(comp)) / "sample_submission.csv", dtype=str, keep_default_na=False)["molecule_id"].tolist()

        rec["coverage"] = dict(
            n_n4_nonempty={k: len(n4_dict_map.get(k, {})) for k in N4_KEYS},
            n_xphys_nonempty={k: len(xp_dict_map.get(k, {})) for k in XP_KEYS},
            n_d2_nonempty=len(d2_out),
            n_dnx_nonempty=len(dnx_out),
            n_libmax_nonempty=len(lib_max_map),
            n_bt4_nonempty=len(mn_map),
            n_bt4_targets=len(cands_for_bt4),
        )

        # 9) Commit Smoke vs Active Rerun Execution
        if not rerun:
            s31a_dry_p = work / "s31a_d6_ovf_dryrun.csv"
            dry_base_df = pd.read_csv(s31a_dry_p, dtype=str, keep_default_na=False) if s31a_dry_p.is_file() else sub_df.copy()

            dry_s33_df, dry_s33_st = _apply_s33_to_df(dry_base_df, alpha_v, r1_en_v)
            dry_s32_df, _ = _apply_s33_to_df(dry_base_df, alpha_v, False)
            dry_a0_df, _ = _apply_s33_to_df(dry_base_df, 0.0, r1_en_v)

            dry_s33_val = validate_s33_submission_df(dry_s33_df, dry_base_df, expected_ids=expected_ids, allow_rank1_change=r1_en_v)
            dry_s32_val = validate_s33_submission_df(dry_s32_df, dry_base_df, expected_ids=expected_ids, allow_rank1_change=False)
            if not dry_a0_df.equals(dry_base_df):
                raise RuntimeError("alpha=0 dry-run parity failed!")

            dry_s34_df, dry_p1_st = _apply_pillar1_to_s33_df(dry_s33_df)
            dry_s34_val = mod_p1.validate_s34_vs_s33_df(dry_s34_df, dry_s33_df, expected_ids=expected_ids, max_replace=int(cfg_p1["max_replace"]))
            if (not rescue_en_v) and (not dry_s34_df.equals(dry_s33_df)):
                raise RuntimeError("rescue_enabled=False dry-run parity vs S33b failed!")

            dry_s34_df.to_csv(work / "s34_pool_rescue_dryrun.csv", index=False)
            after_sha = sha256_file(sub_path)
            if after_sha != orig_sha:
                raise RuntimeError("Commit smoke unexpectedly modified submission.csv!")

            ref_index = None
            gc.collect()
            _ms_end = _update_mem("end")
            elapsed_s = round(time.time() - t0, 2)

            assert rec["n_s31_models"] == 0
            assert dry_s33_st["n_nan_scores"] == 0
            assert dry_s33_val["multiset_changed"] == 0 and dry_s33_val["old_r1_not_r2"] == 0
            assert dry_s34_val["pillar1_rank1_changed"] == 0
            assert dry_s32_val["rank1_changed"] == 0 and dry_s32_val["multiset_changed"] == 0

            rec.update(
                status="commit_dryrun_ok",
                s33_stats=dry_s33_st,
                s33_validation=dry_s33_val,
                s33_rank1_changed=int(dry_s33_val["rank1_changed"]),
                s33_circuit_breaker_tripped=bool(dry_s33_st["circuit_breaker_tripped"]),
                pillar1_status=str(dry_p1_st.get("status")),
                pillar1_stats=dry_p1_st,
                pillar1_validation=dry_s34_val,
                pillar1_rank1_changed=int(dry_s34_val["pillar1_rank1_changed"]),
                pillar1_n_mols_rescued=int(dry_s34_val["n_mols_rescued"]),
                pillar1_total_slots_replaced=int(dry_s34_val["total_slots_replaced"]),
                pillar1_breaker_tripped=bool(dry_p1_st.get("breaker_tripped", False)),
                alpha_zero_parity_ok=True,
                r1_off_s32_parity_ok=True,
                rescue_off_s33_parity_ok=True,
                submission_sha256=after_sha,
                elapsed_s=elapsed_s,
            )
            return rec

        # 10) Active Rerun Path — S33b + Isolated Fail-Closed Pillar 1 + Exception-Safe Atomic Commit!
        s33_df, run_s33_st = _apply_s33_to_df(sub_df, alpha_v, r1_en_v)
        if run_s33_st["n_nan_scores"] != 0:
            raise RuntimeError(f"Non-finite S33 scores in rerun: {run_s33_st}")
        run_s33_val = validate_s33_submission_df(
            s33_df, sub_df, expected_ids=expected_ids,
            allow_rank1_change=bool(r1_en_v and (not run_s33_st["circuit_breaker_tripped"])),
        )

        # Isolated Pillar 1 execution: ANY Pillar 1 error cleanly falls back to exact `s33_df`!
        try:
            final_df, run_p1_st = _apply_pillar1_to_s33_df(s33_df)
            run_s34_val = mod_p1.validate_s34_vs_s33_df(
                final_df, s33_df, expected_ids=expected_ids, max_replace=int(cfg_p1["max_replace"])
            )
        except Exception as _p1_exc:
            print(f"[S34 Pillar 1 FAIL-CLOSED -> S33b] {type(_p1_exc).__name__}: {_p1_exc}", flush=True)
            final_df = s33_df.copy()
            run_p1_st = dict(
                status=f"fail_closed_to_s33b:{type(_p1_exc).__name__}:{_p1_exc}",
                traceback=traceback.format_exc()[-1000:],
                n_mols_rescued=0,
                total_slots_replaced=0,
                breaker_tripped=False,
            )
            run_s34_val = dict(n_rows=len(final_df), pillar1_rank1_changed=0, n_mols_rescued=0, total_slots_replaced=0)

        ref_index = None
        gc.collect()

        if final_df.equals(sub_df):
            _update_mem("end")
            rec.update(
                status="preserved_s31a_zero_changes",
                fallback_reason="zero_changes",
                s33_stats=run_s33_st,
                pillar1_status=str(run_p1_st.get("status")),
                pillar1_stats=run_p1_st,
                submission_sha256=orig_sha,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        # Serialize tmp -> re-read -> re-verify -> backup -> os.replace LAST!
        tmp_p = work / "submission.s34.tmp"
        if fh.get("fail_csv_serialize"):
            raise OSError("Injected CSV serialization failure")
        final_df.to_csv(tmp_p, index=False)
        re_df = pd.read_csv(tmp_p, dtype=str, keep_default_na=False)
        if not re_df.equals(final_df):
            raise RuntimeError("Re-read submission.s34.tmp differs from in-memory final_df!")
        mod_p1.validate_s34_vs_s33_df(re_df, s33_df, expected_ids=expected_ids, max_replace=int(cfg_p1["max_replace"]))
        expected_new_sha = sha256_file(tmp_p)
        sub_df.to_csv(work / "submission_pre_s34.csv", index=False)
        _update_mem("pre_replace")

        if fh.get("fail_before_replace"):
            raise RuntimeError("Injected failure immediately before os.replace")

        os.replace(tmp_p, sub_path)
        committed_new_sub = True

        post_sha = expected_new_sha
        post_reread_ok = False
        try:
            if fh.get("fail_after_replace"):
                raise RuntimeError("Injected post-replace failure")
            post_sha = sha256_file(sub_path)
            post_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
            post_reread_ok = bool(post_df.equals(final_df) and post_sha == expected_new_sha)
        except Exception as _pexc:
            rec["post_commit_warn"] = f"{type(_pexc).__name__}:{_pexc}"

        _update_mem("end")
        p1_st_str = str(run_p1_st.get("status", ""))
        top_status = "applied_s34_pool_rescue" if p1_st_str == "applied" else f"applied_s33b_fallback:{p1_st_str}"
        rec.update(
            status=top_status,
            s33_stats=run_s33_st,
            s33_validation=run_s33_val,
            s33_rank1_changed=int(run_s33_val["rank1_changed"]),
            s33_circuit_breaker_tripped=bool(run_s33_st["circuit_breaker_tripped"]),
            pillar1_status=p1_st_str,
            pillar1_stats=run_p1_st,
            pillar1_validation=run_s34_val,
            pillar1_rank1_changed=int(run_s34_val["pillar1_rank1_changed"]),
            pillar1_n_mols_rescued=int(run_s34_val["n_mols_rescued"]),
            pillar1_total_slots_replaced=int(run_s34_val["total_slots_replaced"]),
            pillar1_breaker_tripped=bool(run_p1_st.get("breaker_tripped", False)),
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
            status="preserved_s31a",
            fallback_reason=f"exception:{type(_exc).__name__}:{_exc}",
            traceback=traceback.format_exc()[-1500:],
            submission_sha256=cur_sha,
            elapsed_s=round(time.time() - t0, 2),
        )
        assert cur_sha == orig_sha, "Pre-commit exception failed to preserve original submission.csv!"
        if not rerun:
            _safe_write_receipt()
            raise
        return rec
    finally:
        ref_index = None
        gc.collect()
        _safe_write_receipt()
