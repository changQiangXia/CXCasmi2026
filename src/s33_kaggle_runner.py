"""S33 Production Kaggle Runner: `S33-AdaptiveR1` on Frozen Verified GREEN `S32-L0-R2ONLY`.

Strictly obeys EVERY Codex (`cdx(max)`) Binding Pre-Lock Requirement (Q2–Q6):
  - Reuses the SINGLE in-memory BT-4 v2 index & 10-feature nonnegative `S32` scoring pass (ZERO second BT-4 pass!).
  - Evaluates exact locked Q2–Q4 adaptive Rank-1 spec:
      `tau_same=1.50, tau_cross=2.00, gamma=0.00, eta=0.00, lib_max_cap=0.85, require_all_4p=True`
  - Strict finite `lib_max` guard: missing/`None`/`NaN`/`+inf`/`-inf`/`>= 0.85` ALL veto (preserve `S32`).
  - Strict 3-family completeness (`4/4` of 4P, `4/4` of XPhys, `2/2` of D2+DNX, plus complete BT-4).
  - Symmetric downside cap: on every flip, old Rank-1 is strictly preserved at Rank 2 (`reord[1] == top25[0]`).
  - Global Flip-Rate Circuit Breaker: computes ALL proposed flips BEFORE writing; if
      `rank1_changed > max(25, floor(0.25 * n_scored))`
    or ANY invariant fails -> discards EVERY adaptive flip and emits bit-exact `S32-L0-R2ONLY` ordering!
  - Exact Toggles:
      * `S32_LISTWISE_ALPHA=0` -> TRUE NO-WRITE fallback to exact `S31a` (inode/mtime/SHA untouched!).
      * `S33_R1_ENABLED=0`     -> bit-exact `S32-L0-R2ONLY` `submission.csv` SHA!
  - Exception-Safe Post-Commit Ordering:
      * ALL validation, backup, and tmp-file re-read/SHA checks occur BEFORE `os.replace(tmp_p, sub_path)`.
      * `os.replace` is the VERY LAST operation touching `submission.csv`; once committed (`committed_new_sub=True`),
        any receipt-writing error NEVER asserts `orig_sha` or invalidates the committed submission!
  - Zero network calls; `n_s31_models == 0` strictly asserted; ICE/GL old & challenger scores logged per flip.
"""
from __future__ import annotations

import collections
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Resource & time guard constants (matching verified GREEN S32-L0-R2ONLY)
S33_START_MAX_H = 7.25
S33_ABORT_H = 7.65
S33_TOTAL_BUDGET_S = 900.0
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
    vm_rss = -1.0
    vm_hwm = -1.0
    mem_avail = -1.0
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


def find_unique_asset(fname: str, pref_sub: str, env_k: str, input_root: Path = Path("/kaggle/input")) -> Path:
    ev = os.environ.get(env_k, "").strip()
    if ev:
        p = Path(ev)
        if p.is_dir():
            p = p / fname
        if p.is_file():
            return p
        raise FileNotFoundError(f"S33 env override {env_k} missing {fname}: {p}")
    hits = sorted(p for p in input_root.rglob(fname) if p.is_file())
    if pref_sub:
        pref = [p for p in hits if pref_sub in str(p)]
        if len(pref) == 1:
            return pref[0]
        if len(pref) > 1:
            raise RuntimeError(f"Ambiguous S33 asset {fname} under {pref_sub}: {pref}")
    if len(hits) != 1:
        raise RuntimeError(f"Expected exactly 1 hit for {fname} under {input_root}, got {len(hits)}: {hits}")
    return hits[0]


def load_authenticated_module(mod_name: str, path: Path, expected_sha: str):
    """Read raw source bytes ONCE, authenticate SHA-256 directly on those bytes, and exec in memory.

    100% immune to `__pycache__/*.pyc` poisoning and TOCTOU races; never reads or writes bytecode files.
    """
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if not expected_sha or got != expected_sha:
        raise RuntimeError(f"SHA mismatch for {path.name}: got={got}, expected={expected_sha}")
    import types as _types
    mod = _types.ModuleType(mod_name)
    mod.__file__ = str(path)
    exec(compile(raw.decode("utf-8"), str(path), "exec"), mod.__dict__)
    return mod, got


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


def validate_submission_df(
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

    r1_changed = 0
    old_r1_not_r2 = 0
    mset_changed = 0
    n_tail_reord = 0
    n_any_changed = 0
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


def run_s33_adaptive_r1(
    *,
    globals_dict: dict[str, Any],
    expected_shas: dict[str, str],
    asset_paths: dict[str, Path],
    work_dir: Path | None = None,
    is_rerun: bool | None = None,
    alpha: float | None = None,
    r1_enabled: bool | None = None,
    input_root: Path = Path("/kaggle/input"),
    # Optional fault-injection hooks for adversarial testing (default None in production!)
    _fault_hook: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute complete S33-AdaptiveR1 overlay (reusing single S32 BT-4 pass + exception-safe atomic write)."""
    t0 = time.time()
    work = Path(work_dir) if work_dir is not None else Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
    rec_path = work / "000-s33-adaptive-r1-receipt.json"
    rerun = bool(is_rerun) if is_rerun is not None else (bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals_dict.get("IS_RERUN", False)))
    alpha_v = float(alpha) if alpha is not None else float(os.environ.get("S32_LISTWISE_ALPHA", "1.0").strip())
    r1_en_v = bool(r1_enabled) if r1_enabled is not None else (os.environ.get("S33_R1_ENABLED", "1").strip() not in ("0", "false", "False", ""))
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
        schema="s33_adaptive_r1_receipt_v1",
        status="init",
        is_rerun=rerun,
        alpha=alpha_v,
        r1_enabled=r1_en_v,
        session_start_h=sess_h,
        entry_rss_mb=entry_rss_mb,
        peak_rss_mb=peak_rss_mb,
        s33_delta_rss_mb=0.0,
        proc_vmhwm_mb=ms0["proc_vmhwm_mb"],
        mem_avail_mb=ms0["mem_avail_mb"],
        free_disk_mb=disk0,
        orig_submission_sha256=orig_sha,
        n_s31_models=-1,
        circuit_breaker_tripped=False,
        rank1_changed=0,
        old_r1_at_rank2_verified=True,
        multiset_changed=0,
        flip_records=[],
    )

    committed_new_sub = False

    def _update_mem(tag: str) -> dict[str, float]:
        nonlocal peak_rss_mb
        ms = mem_stats()
        if ms["vm_rss_mb"] > peak_rss_mb:
            peak_rss_mb = ms["vm_rss_mb"]
        delta = round(max(0.0, peak_rss_mb - entry_rss_mb), 1) if (entry_rss_mb >= 0 and peak_rss_mb >= 0) else -1.0
        rec["peak_rss_mb"] = peak_rss_mb
        rec["s33_delta_rss_mb"] = delta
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
            print(f"[S33-AdaptiveR1 RECEIPT WRITE WARN] {type(_rexc).__name__}: {_rexc}", flush=True)
        try:
            print("[S33-AdaptiveR1 RECEIPT]", json.dumps(rec, sort_keys=True), flush=True)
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

        # 2) Pre-entry session time & resource guards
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

        # 4) Verify ALL required SHA-256 hashes (trusted hashes embedded in Outer[43], NOT from dataset!)
        req_files = (
            "s32_blacktech_molnet.py",
            "s32_listwise_mrr.py",
            "s32_l0_r2only_model.json",
            "s33_adaptive_r1.py",
            "s33_adaptive_r1_config.json",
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

        # Load verified modules strictly from authenticated in-memory bytes (NEVER touches __pycache__/.pyc!)
        mod_mn, _ = load_authenticated_module("_s33_mod_molnet", asset_paths["s32_blacktech_molnet.py"], expected_shas["s32_blacktech_molnet.py"])
        mod_lw, _ = load_authenticated_module("_s33_mod_listwise", asset_paths["s32_listwise_mrr.py"], expected_shas["s32_listwise_mrr.py"])
        # Ensure `src.s32_listwise_mrr` resolves to verified `mod_lw` when loading `s33_adaptive_r1.py`!
        import sys as _sys, types as _types
        _src_pkg = _sys.modules.get("src")
        if _src_pkg is None:
            _src_pkg = _types.ModuleType("src")
            _sys.modules["src"] = _src_pkg
        _sys.modules["src.s32_listwise_mrr"] = mod_lw
        mod_r1, _ = load_authenticated_module("_s33_mod_r1", asset_paths["s33_adaptive_r1.py"], expected_shas["s33_adaptive_r1.py"])

        mdl_dict = json.loads(asset_paths["s32_l0_r2only_model.json"].read_text(encoding="utf-8"))
        if mdl_dict.get("model_sha256") != expected_shas.get("model_inner_sha256"):
            raise RuntimeError("S32 model inner SHA mismatch!")
        mdl = mod_lw.NonnegListwiseR2Model.from_dict(mdl_dict, verify_sha=True)

        cfg_dict = json.loads(asset_paths["s33_adaptive_r1_config.json"].read_text(encoding="utf-8"))
        if cfg_dict.get("config_sha256") != expected_shas.get("config_inner_sha256"):
            raise RuntimeError("S33 config inner SHA mismatch!")
        cfg = mod_r1.verify_signed_config(cfg_dict)
        rec["s33_config"] = cfg

        # 5) Fresh in-memory BT-4 v2 index (EXACT single pass, chunk=128)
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
            or rec["s33_delta_rss_mb"] >= S33_DELTA_RSS_ABORT_MB
            or (_ms_idx["mem_avail_mb"] >= 0 and _ms_idx["mem_avail_mb"] < S33_MIN_MEM_AVAIL_MB)
            or (time.time() - t0) > S33_TOTAL_BUDGET_S
        ):
            del ref_index; gc.collect()
            rec.update(status="preserved_s31a", fallback_reason="budget_or_rss_after_bt4_index", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # 6) Determine target molecules & compute BT-4 v2 features (SINGLE pass!)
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
        if fh.get("drop_bt4_mid"):
            dm = str(fh["drop_bt4_mid"])
            if dm in mn_map and mn_map[dm]:
                first_k = next(iter(mn_map[dm]))
                mn_map[dm].pop(first_k, None)
        rec["bt4_feature_s"] = round(time.time() - t_ft0, 2)
        rec["bt4_stats"] = mn_stats
        del ref_index
        gc.collect()
        _ms_ft = _update_mem("after_feat")
        if rerun and (
            rec["s33_delta_rss_mb"] >= S33_DELTA_RSS_ABORT_MB
            or (_ms_ft["mem_avail_mb"] >= 0 and _ms_ft["mem_avail_mb"] < S33_MIN_MEM_AVAIL_MB)
            or (time.time() - t0) > S33_TOTAL_BUDGET_S
        ):
            rec.update(status="preserved_s31a", fallback_reason="budget_or_rss_after_bt4_features", submission_sha256=orig_sha, elapsed_s=round(time.time() - t0, 2))
            return rec

        # Precompute molecular formulas once for all unique candidate SMILES in cands_for_bt4
        t_r1_0 = time.time()
        all_uniq_smis = {s for cs in cands_for_bt4.values() for s in cs}
        smi_to_fm = _rdkit_formula_map(all_uniq_smis)

        n4_dict_map = S32["n4_maps"]
        xp_dict_map = S32["xphys_maps"]
        d2_out = S32["d2_out"]
        dnx_out = S32["dnx_out"]
        lib_max_map = S32.get("lib_max_by_mid") or {}
        ice_out = S32.get("ice_out") or {}
        gl_out = S32.get("gl_out") or {}

        # Fail-safe library map check in rerun (missing map -> every molecule defaults to 1.0 -> vetoes R1 flips!)
        def _get_lib_max(m: str) -> float | None:
            if m in lib_max_map:
                return lib_max_map[m]
            # Fail-safe: in rerun, missing molecule defaults to None (veto!); in dryrun/smoke, use 0.0 ONLY if lib_max_map empty?
            # Codex Q4: missing lib_max MUST veto R1 flip! So ALWAYS return None when m not in lib_max_map!
            return None

        def _apply_s33_to_df(base_df: pd.DataFrame, alpha_val: float, r1_on: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
            # First pass: compute BOTH exact S32 rows AND proposed S33 rows BEFORE deciding on global circuit breaker!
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
                # Exact S32-L0-R2ONLY ordering
                ord_s32 = mod_lw.order_r2only(sc, list(range(len(top25))), alpha=alpha_val, eligible=True)
                reord_s32 = [top25[i] for i in ord_s32]
                assert reord_s32[0] == top25[0] and collections.Counter(reord_s32) == collections.Counter(top25)
                s32_rows.append(";".join(reord_s32 + tail_ext))

                if not r1_on:
                    s33_rows.append(";".join(reord_s32 + tail_ext))
                    if reord_s32 != top25:
                        st_cnt["tail_changed"] += 1
                    continue

                # Strict Q2-Q4 Adaptive R1 check (require ALL 4 of 4P, ALL 4 XPhys, BOTH D2+DNX, finite lib_max < 0.85!)
                fms = [smi_to_fm.get(s, "") for s in top25]
                A_vec, n_fams, _ = mod_r1.compute_strict_3fam_agreement(
                    top25, list(range(len(top25))), n4_l, xp_l, d2_m, dnx_m,
                    require_all_4p=bool(cfg["require_all_4p"]),
                    require_all_xphys=bool(cfg["require_all_xphys"]),
                )
                lm_val = _get_lib_max(m)
                ord_s33, flipped, meta = mod_r1.order_s33_adaptive_r1(
                    sc, list(range(len(top25))), fms, A_vec, n_fams, True, lm_val,
                    tau_same=float(cfg["tau_same"]),
                    tau_cross=float(cfg["tau_cross"]),
                    gamma=float(cfg["gamma"]),
                    eta=float(cfg["eta"]),
                    lib_max_cap=float(cfg["lib_max_cap"]),
                    same_formula_only=bool(cfg["same_formula_only"]),
                    alpha=alpha_val,
                    r1_enabled=True,
                )
                reord_s33 = [top25[i] for i in ord_s33]
                assert collections.Counter(reord_s33) == collections.Counter(top25)
                if flipped:
                    assert reord_s33[1] == top25[0], "Old Rank-1 not preserved at Rank 2!"
                    st_cnt["rank1_flipped"] += 1
                    old_s, new_s = top25[0], reord_s33[0]
                    ice_m = ice_out.get(m, {}) if isinstance(ice_out.get(m), dict) else {}
                    gl_m = gl_out.get(m, {}) if isinstance(gl_out.get(m), dict) else {}
                    flip_recs.append(dict(
                        mid=m,
                        ice_old=ice_m.get(old_s),
                        ice_new=ice_m.get(new_s),
                        gl_old=gl_m.get(old_s),
                        gl_new=gl_m.get(new_s),
                        **meta,
                    ))
                else:
                    st_cnt[f"r1_{meta.get('reason', 'hold')}"] += 1
                    if reord_s33 != top25:
                        st_cnt["tail_changed"] += 1
                s33_rows.append(";".join(reord_s33 + tail_ext))

            # Global flip-rate circuit breaker BEFORE committing ANY flips (Codex Q4: NO partial breaker fallback!)
            tripped, breaker_lim = mod_r1.check_global_circuit_breaker(
                len(flip_recs),
                n_scored_active,
                breaker_min_flips=int(cfg["breaker_min_flips"]),
                breaker_max_frac=float(cfg["breaker_max_frac"]),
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

        rec["adaptive_r1_overhead_s"] = round(time.time() - t_r1_0, 2)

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
            n_ice_nonempty=sum(1 for v in ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values())),
            n_gl_nonempty=sum(1 for v in gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values())),
            n_bt4_nonempty=len(mn_map),
            n_bt4_targets=len(cands_for_bt4),
        )

        # 7) Commit Smoke vs Active Rerun Execution
        if not rerun:
            s31a_dry_p = work / "s31a_d6_ovf_dryrun.csv"
            dry_base_df = pd.read_csv(s31a_dry_p, dtype=str, keep_default_na=False) if s31a_dry_p.is_file() else sub_df.copy()

            t_apply0 = time.time()
            dry_out_df, dry_st = _apply_s33_to_df(dry_base_df, alpha_v, r1_en_v)
            dry_s32_df, dry_s32_st = _apply_s33_to_df(dry_base_df, alpha_v, False)
            dry_a0_df, _ = _apply_s33_to_df(dry_base_df, 0.0, r1_en_v)
            rec["adaptive_r1_overhead_s"] = round(rec["adaptive_r1_overhead_s"] + (time.time() - t_apply0), 2)

            dry_val = validate_submission_df(dry_out_df, dry_base_df, expected_ids=expected_ids, allow_rank1_change=r1_en_v)
            dry_s32_val = validate_submission_df(dry_s32_df, dry_base_df, expected_ids=expected_ids, allow_rank1_change=False)
            if not dry_a0_df.equals(dry_base_df):
                raise RuntimeError("alpha=0 dry-run parity failed!")
            if (not r1_en_v) and (not dry_out_df.equals(dry_s32_df)):
                raise RuntimeError("r1_enabled=False dry-run parity vs S32 failed!")

            dry_out_df.to_csv(work / "s33_adaptive_r1_dryrun.csv", index=False)
            after_sha = sha256_file(sub_path)
            if after_sha != orig_sha:
                raise RuntimeError("Commit smoke unexpectedly modified submission.csv!")

            elapsed_s = round(time.time() - t0, 2)
            _ms_end = _update_mem("end")

            # Mandatory Kaggle T4 Smoke Assertions (Codex Q6 #9!)
            assert rec["n_s31_models"] == 0
            assert rec["coverage"]["n_d2_nonempty"] >= 12 and rec["coverage"]["n_dnx_nonempty"] >= 12
            assert all(v >= 12 for v in rec["coverage"]["n_xphys_nonempty"].values())
            assert all(v >= 12 for v in rec["coverage"]["n_n4_nonempty"].values())
            assert rec["coverage"]["n_bt4_nonempty"] == len(cands_for_bt4) and len(cands_for_bt4) >= 12
            assert dry_st["n_scored_active"] == len(cands_for_bt4)
            assert dry_st["n_nan_scores"] == 0
            assert dry_val["multiset_changed"] == 0 and dry_val["old_r1_not_r2"] == 0
            assert dry_s32_val["rank1_changed"] == 0 and dry_s32_val["multiset_changed"] == 0
            assert elapsed_s < 300.0, f"S33 smoke exceeded 5-min gate: {elapsed_s}s"
            assert rec["s33_delta_rss_mb"] < S33_TARGET_DELTA_RSS_MB, f"S33 smoke delta RSS exceeded 8 GB: {rec['s33_delta_rss_mb']} MB"
            if _ms_end["mem_avail_mb"] >= 0:
                assert _ms_end["mem_avail_mb"] > S33_MIN_MEM_AVAIL_MB

            rec.update(
                status="commit_dryrun_ok",
                dryrun_stats=dry_st,
                dryrun_validation=dry_val,
                dryrun_s32_off_validation=dry_s32_val,
                rank1_changed=int(dry_val["rank1_changed"]),
                n_tail_reordered=int(dry_val["n_tail_reordered"]),
                circuit_breaker_tripped=bool(dry_st["circuit_breaker_tripped"]),
                flip_records=dry_st["flip_records"],
                alpha_zero_parity_ok=True,
                r1_off_s32_parity_ok=True,
                submission_sha256=after_sha,
                elapsed_s=elapsed_s,
            )
            return rec

        # 8) Active Rerun Path — Exception-Safe Atomic Write (Codex Q5!)
        t_apply0 = time.time()
        out_df, run_st = _apply_s33_to_df(sub_df, alpha_v, r1_en_v)
        rec["adaptive_r1_overhead_s"] = round(rec["adaptive_r1_overhead_s"] + (time.time() - t_apply0), 2)
        if run_st["n_nan_scores"] != 0:
            raise RuntimeError(f"Non-finite S33 scores in rerun: {run_st}")
        run_val = validate_submission_df(
            out_df, sub_df, expected_ids=expected_ids,
            allow_rank1_change=bool(r1_en_v and (not run_st["circuit_breaker_tripped"])),
        )

        if run_val["n_any_changed"] == 0:
            _update_mem("end")
            rec.update(
                status="preserved_s31a",
                fallback_reason="zero_changes",
                run_stats=run_st,
                run_validation=run_val,
                circuit_breaker_tripped=bool(run_st["circuit_breaker_tripped"]),
                submission_sha256=orig_sha,
                elapsed_s=round(time.time() - t0, 2),
            )
            return rec

        # Serialize tmp -> re-read -> re-verify -> compute expected_new_sha -> backup -> os.replace LAST!
        tmp_p = work / "submission.s33.tmp"
        if fh.get("fail_csv_serialize"):
            raise OSError("Injected CSV serialization failure")
        out_df.to_csv(tmp_p, index=False)
        re_df = pd.read_csv(tmp_p, dtype=str, keep_default_na=False)
        if not re_df.equals(out_df):
            raise RuntimeError("Re-read submission.s33.tmp differs from in-memory out_df!")
        validate_submission_df(
            re_df, sub_df, expected_ids=expected_ids,
            allow_rank1_change=bool(r1_en_v and (not run_st["circuit_breaker_tripped"])),
        )
        expected_new_sha = sha256_file(tmp_p)
        sub_df.to_csv(work / "submission_pre_s33.csv", index=False)
        _update_mem("pre_replace")

        if fh.get("fail_before_replace"):
            raise RuntimeError("Injected failure immediately before os.replace")

        # ATOMIC COMMIT POINT — VERY LAST submission-affecting operation!
        os.replace(tmp_p, sub_path)
        committed_new_sub = True

        # Post-commit verification (cannot undo or invalidate committed submission!)
        post_sha = expected_new_sha
        post_reread_ok = False
        try:
            if fh.get("fail_after_replace"):
                raise RuntimeError("Injected post-replace failure")
            post_sha = sha256_file(sub_path)
            post_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
            post_reread_ok = bool(post_df.equals(out_df) and post_sha == expected_new_sha)
        except Exception as _pexc:
            rec["post_commit_warn"] = f"{type(_pexc).__name__}:{_pexc}"

        _update_mem("end")
        rec.update(
            status="applied_s32_breaker_fallback" if run_st["circuit_breaker_tripped"] else ("applied" if r1_en_v else "applied_s32_r1_disabled"),
            run_stats=run_st,
            run_validation=run_val,
            rank1_changed=int(run_val["rank1_changed"]),
            n_tail_reordered=int(run_val["n_tail_reordered"]),
            circuit_breaker_tripped=bool(run_st["circuit_breaker_tripped"]),
            flip_records=run_st["flip_records"],
            submission_sha256=post_sha,
            post_reread_ok=post_reread_ok,
            elapsed_s=round(time.time() - t0, 2),
        )
        return rec

    except Exception as _exc:
        _update_mem("err")
        if committed_new_sub:
            # Submission was ALREADY atomically committed & validated — NEVER assert orig_sha or roll back!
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
        _safe_write_receipt()
