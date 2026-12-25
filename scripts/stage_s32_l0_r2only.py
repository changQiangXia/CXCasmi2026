#!/usr/bin/env python3
"""Stage `S32-L0-R2ONLY` Kaggle Notebook Directly from Verified GREEN `S31a` (Codex Max Binding Spec).

Parent: `casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf.ipynb`
  SHA-256: `bf1e094714521e6197fa7078a17d65f65749ea507afecb3d4215f525bc28eeaa`

Surgical Changes (ALL other 41 outer cells + Frozen[34] + Frozen[40] are 100% BYTE-IDENTICAL to S31a!):
  1. `Outer[37]` (Section D): Score D2+DNX for ALL molecules with >=2 valid candidates (feature producer
     only — S31a R2(D2+DNX, w=0.30) application remains strictly restricted to S31a's ICE-blind non-lib
     subset!), tighten unique-asset resolution, and export `_d2_out`, `_dnx_out`, `_d2dnx_comb_out`,
     `_d2dnx_rec` into `_C2_E160_STATE`.
  2. `Outer[42]` (Section E): Score 4xXPhys on ALL molecules with >=2 valid candidates in rerun (12 in
     commit smoke), keep S31a D6/4PX_Ovf application strictly restricted to S31a's eligible subset, and
     export in-memory `globals()["_S32_STATE"]` with exact SHA, orders, N4/XPhys/D2/DNX/ICE/GL/lib_max/spec maps.
  3. NEW `Outer[43]` (`S32-L0-R2ONLY`, inserted right before V66AG Proof Cell `Outer[44]`):
     - Loads SHA-verified `s32_blacktech_molnet.py`, `s32_listwise_mrr.py`, `s32_l0_r2only_model.json`
       from `intoxicatinglips/casmi26-s32-meta`.
     - True NO-WRITE `S32_LISTWISE_ALPHA=0` fallback (Section I).
     - Strict Section H runtime/RAM/disk/chunk guards (`7.25h`, `7.65h`, `900s`, `240s`, `420s`, `8GB/10GB`, `chunk=128`).
     - Fresh in-memory hardened BT-4 v2 index (`0` NaN, exact `train_structs` SHA, `2,539,608` rows, `prefer_timstof=False`, `exclude_ik14s=None`).
     - Exact 10-feature nonnegative `S32-L0-R2ONLY` tail re-ranking (`rank1_changed == 0`, `Counter(new) == Counter(old)` on ALL 400 rows).
     - Commit smoke exercises full live 12-mol scoring + explicit `alpha=0` fallback test + rerun-shaped 400-row dry run (`s32_l0_r2only_dryrun.csv`).
     - Rerun performs atomic write (`submission.s32.tmp` -> re-read & verify -> `os.replace`) and clean `preserved_s31a` fallback on any breach/error.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import sys
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA

S31A_DIR = ROOT / "notebooks/submission/candidate-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf"
S31A_NB = S31A_DIR / "casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf.ipynb"
S31A_META = S31A_DIR / "kernel-metadata.json"
EXPECTED_S31A_SHA = "bf1e094714521e6197fa7078a17d65f65749ea507afecb3d4215f525bc28eeaa"

S32_META_DS_DIR = ROOT / "kaggle_datasets/casmi26-s32-meta"
S32_META_DATASET = "intoxicatinglips/casmi26-s32-meta"

DST_DIR = ROOT / "notebooks/submission/candidate-s32-l0-r2only"
DST_NB_NAME = "casmi26-s32-l0-r2only.ipynb"
DST_KERNEL_ID = "intoxicatinglips/casmi26-s32-l0-r2only"
DST_KERNEL_TITLE = "CASMI26 S32 L0 R2Only"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def patch_outer37_for_s32(c37_s31a: str) -> tuple[str, str]:
    """Surgical Section D upgrade on Outer[37]:
      - Score D2+DNX for ALL molecules with >=2 valid candidates (smoke & rerun).
      - Keep S31a R2(D2+DNX, w=0.30) application strictly guarded to ICE-blind non-lib lists!
      - Tighten unique-hit asset discovery (reject 0 or multiple ambiguous hits).
      - Export `_d2_out`, `_dnx_out`, `_d2dnx_comb_out`, `_d2dnx_rec` into `_C2_E160_STATE`.
    """
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37_s31a)
    assert m is not None, "Could not locate _E160_CELL35_Z in S31a Outer[37]!"
    orig_b64 = m.group(1)
    body = zlib.decompress(base64.b64decode(orig_b64)).decode("utf-8")

    # 1) Tighten asset resolution in `_s31a_score_d2_dnx_top25` (exact unique verified hit; reject 0 or ambiguous >1!)
    old_find = (
        "    if not (_dl_p.is_file() and _em_p.is_file() and _mod_hits and _s42_hits and _s13_hits and _v4_hits and _bits_hits):\n"
        "        raise FileNotFoundError(\n"
        "            f'Missing S31a D2/DNX assets: dl={_dl_p.is_file()} em={_em_p.is_file()} '\n"
        "            f'mod={len(_mod_hits)} s42={len(_s42_hits)} s13={len(_s13_hits)} v4={len(_v4_hits)} bits={len(_bits_hits)}'\n"
        "        )\n"
    )
    new_find = (
        "    if not (_dl_p.is_file() and _em_p.is_file() and _mod_hits and _s42_hits and _s13_hits and _v4_hits and _bits_hits):\n"
        "        raise FileNotFoundError(\n"
        "            f'Missing S31a D2/DNX assets: dl={_dl_p.is_file()} em={_em_p.is_file()} '\n"
        "            f'mod={len(_mod_hits)} s42={len(_s42_hits)} s13={len(_s13_hits)} v4={len(_v4_hits)} bits={len(_bits_hits)}'\n"
        "        )\n"
        "    for _aname, _ahits in [\n"
        "        ('wave10_pubchem_d2_dnx.py', _mod_hits), ('dreamsnx_s1_15k_seed42.pt', _s42_hits),\n"
        "        ('dreamsnx_s1_15k_seed1337.pt', _s13_hits), ('casmi26-v4b-models/code', _v4_hits),\n"
        "        ('casmi26-v2-pool/fp_bits.npy', _bits_hits),\n"
        "    ]:\n"
        "        if len(_ahits) != 1:\n"
        "            raise RuntimeError(f'S32 Outer37 expected unique asset for {_aname}, found {len(_ahits)}: {_ahits}')\n"
    )
    assert body.count(old_find) == 1, "Could not locate asset check in Outer[37]!"
    body = body.replace(old_find, new_find, 1)

    # 2) Build `_d2dnx_targets` for ALL molecules with >=2 valid candidates (smoke AND rerun!)
    old_tgt = (
        "            if not _is_rerun:\n"
        "                _d2dnx_targets = {m: list(cs[:25]) for m, cs in _top25_by_mid.items()}\n"
        "            else:\n"
        "                _d2dnx_targets = {}\n"
        "                for _tm, _tcs in _top25_by_mid.items():\n"
        "                    _ti, _tg = _ice_out.get(_tm, {}), _gl_out.get(_tm, {})\n"
        "                    _thi = any(v is not None for v in _ti.values())\n"
        "                    _thg = any(v is not None for v in _tg.values())\n"
        "                    if (_tm not in _lib_protected_mids) and (not _thi) and (not _thg):\n"
        "                        _d2dnx_targets[_tm] = list(_tcs[:25])\n"
    )
    new_tgt = (
        "            # S32 Section D: produce D2+DNX maps for ALL molecules with >=2 valid cands (smoke & rerun!)\n"
        "            _d2dnx_targets = {}\n"
        "            for _tm, _tcs in _top25_by_mid.items():\n"
        "                _cur_cs = list(dict.fromkeys((_fc_cands_by_mid.get(_tm) or _tcs)[:25]))\n"
        "                if len(_cur_cs) >= 2 and _cur_cs[0] not in ('', 'C', 'CC', 'CCC'):\n"
        "                    _d2dnx_targets[_tm] = _cur_cs\n"
    )
    assert body.count(old_tgt) == 1, "Could not locate _d2dnx_targets block in Outer[37]!"
    body = body.replace(old_tgt, new_tgt, 1)

    # 3) Keep Step 6 R2(D2+DNX, w=0.30) application strictly guarded identically to S31a!
    old_app = "                if _use_lin and (_mid in _d2dnx_comb_out):\n"
    new_app = (
        "                if _use_lin and (_mid not in _lib_protected_mids) and (not _has_i) and (not _has_g) and (_mid in _d2dnx_comb_out):\n"
    )
    assert body.count(old_app) == 1, "Could not locate Step 6 R2 application guard in Outer[37]!"
    body = body.replace(old_app, new_app, 1)

    # 4) Export `_d2dnx_comb_out` and `_d2dnx_rec` alongside `_d2_out` & `_dnx_out` in `_C2_E160_STATE`
    old_exp = "'_ice_cands_by_mid', '_top25_by_mid', '_d2_out', '_dnx_out'"
    new_exp = "'_ice_cands_by_mid', '_top25_by_mid', '_d2_out', '_dnx_out', '_d2dnx_comb_out', '_d2dnx_rec'"
    assert body.count(old_exp) == 1, "Could not locate _C2_E160_STATE export tuple in Outer[37]!"
    body = body.replace(old_exp, new_exp, 1)

    ast.parse(body)
    new_b64 = base64.b64encode(zlib.compress(body.encode("utf-8"), level=9)).decode("ascii")
    c37_new = c37_s31a.replace(orig_b64, new_b64, 1)
    ast.parse(c37_new)
    return c37_new, body


def patch_outer42_for_s32(c42_s31a: str) -> str:
    """Surgical Section E upgrade on Outer[42]:
      - Score ALL 4 XPhys models on ALL molecules with >=2 valid candidates (12 in smoke, all in rerun).
      - Keep S31a Stage A (D6) and Stage B (4PX_Ovf) strictly gated identically to S31a!
      - Export complete `globals()['_S32_STATE']` for Outer[43] S32-L0-R2ONLY!
    """
    src = c42_s31a

    # 1) Broaden `score_cands` to score ALL valid molecules while tracking exact `s31a_elig_mids`!
    old_sc = (
        "        score_cands = {}\n"
        "        n_lib_guarded = 0\n"
        "        for mid, raw_s in sub_df.itertuples(index=False, name=None):\n"
        "            m = str(mid)\n"
        "            cs = [t.strip() for t in str(raw_s).split(\";\") if t.strip()]\n"
        "            all_cands[m] = cs\n"
        "            cur_top_by_mid[m] = cs[0] if cs else \"\"\n"
        "            if len(cs) < 2 or m not in spec_by_mid or cs[0] in _D6_BAD:\n"
        "                continue\n"
        "            lm = libmax_map.get(m, 1.0 if _D6_IS_RERUN else 0.0)\n"
        "            if _D6_IS_RERUN and lm >= _D6_LIB_GUARD:\n"
        "                n_lib_guarded += 1\n"
        "                continue\n"
        "            if not all(bool(nm.get(m)) for nm in N4_maps):\n"
        "                continue\n"
        "            top25 = cs[:25]\n"
        "            fl = formula(top25[0])\n"
        "            if not fl:\n"
        "                continue\n"
        "            has_same_top10 = any(\n"
        "                (c not in _D6_BAD) and (formula(c) == fl)\n"
        "                for c in top25[1 : min(_D6_TOP_K, len(top25))]\n"
        "            )\n"
        "            if _D6_IS_RERUN and not has_same_top10:\n"
        "                continue\n"
        "            score_cands[m] = top25\n"
    )
    new_sc = (
        "        score_cands = {}\n"
        "        s31a_elig_mids = set()\n"
        "        n_lib_guarded = 0\n"
        "        for mid, raw_s in sub_df.itertuples(index=False, name=None):\n"
        "            m = str(mid)\n"
        "            cs = [t.strip() for t in str(raw_s).split(\";\") if t.strip()]\n"
        "            all_cands[m] = cs\n"
        "            cur_top_by_mid[m] = cs[0] if cs else \"\"\n"
        "            if len(cs) < 2 or m not in spec_by_mid or cs[0] in _D6_BAD:\n"
        "                continue\n"
        "            top25 = cs[:25]\n"
        "            # S32 Section E: score 4xXPhys on ALL valid molecules (smoke capped to 12 below; rerun all!)\n"
        "            score_cands[m] = top25\n"
        "            lm = libmax_map.get(m, 1.0 if _D6_IS_RERUN else 0.0)\n"
        "            if _D6_IS_RERUN and lm >= _D6_LIB_GUARD:\n"
        "                n_lib_guarded += 1\n"
        "                continue\n"
        "            if not all(bool(nm.get(m)) for nm in N4_maps):\n"
        "                continue\n"
        "            fl = formula(top25[0])\n"
        "            if not fl:\n"
        "                continue\n"
        "            has_same_top10 = any(\n"
        "                (c not in _D6_BAD) and (formula(c) == fl)\n"
        "                for c in top25[1 : min(_D6_TOP_K, len(top25))]\n"
        "            )\n"
        "            if _D6_IS_RERUN and not has_same_top10:\n"
        "                continue\n"
        "            s31a_elig_mids.add(m)\n"
    )
    assert src.count(old_sc) == 1, "Could not locate score_cands loop in Outer[42]!"
    src = src.replace(old_sc, new_sc, 1)

    # 2) Restrict S31a D6/4PX_Ovf application loop strictly to `s31a_elig_mids` (100% bit-exact S31a!)
    old_lp = "            if m not in score_cands or len(cs) < 2:\n"
    new_lp = "            if m not in score_cands or m not in s31a_elig_mids or len(cs) < 2:\n"
    assert src.count(old_lp) == 1, "Could not locate S31a application loop check in Outer[42]!"
    src = src.replace(old_lp, new_lp, 1)

    # 3) Export `globals()["_S32_STATE"]` via clean helper called on ALL 3 return paths!
    s32_helper = """        def _s32_export_state():
            _s32_sub_sha_after = _d6hash.sha256(sub_path.read_bytes()).hexdigest()
            _s32_final_orders = {
                str(m_i): [t.strip() for t in str(s_i).split(";") if t.strip()]
                for m_i, s_i in (out_df if _D6_IS_RERUN else sub_df).itertuples(index=False, name=None)
            }
            _s32_dryrun_orders = {
                str(m_i): [t.strip() for t in str(s_i).split(";") if t.strip()]
                for m_i, s_i in out_df.itertuples(index=False, name=None)
            }
            globals()["_S32_STATE"] = dict(
                submission_sha256_at_entry=_s32_sub_sha_after,
                is_rerun=bool(_D6_IS_RERUN),
                n_s31_models=int(rec.get("n_s31_models", 0)),
                final_s31a_order_by_mid=_s32_final_orders,
                s31a_dryrun_order_by_mid=_s32_dryrun_orders,
                scored_mids=list(score_cands.keys()),
                n4_maps={k: S.get(k, {}) for k in _D6_NEURAL_KEYS},
                xphys_maps={tag: fwd_list[i] for i, (tag, _, _) in enumerate(_S31A_EXPECTED_CKPTS)},
                d2_out=S.get("_d2_out", {}),
                dnx_out=S.get("_dnx_out", {}),
                d2dnx_comb_out=S.get("_d2dnx_comb_out", {}),
                ice_out=ice_map,
                gl_out=gl_map,
                lib_max_by_mid=libmax_map,
                spec_by_mid=spec_by_mid,
                coverage_counters=dict(
                    n_mols_scored_xphys=int(st["n_mols_scored"]),
                    n_scored_per_xphys_model=n_scored_per_model,
                    n_nan_xphys=int(n_nan_scores),
                    n_unscored_xphys_cands=int(n_unscored_current_cands),
                    n_d2_scored=len(S.get("_d2_out", {})),
                    n_dnx_scored=len(S.get("_dnx_out", {})),
                ),
                s31a_fired_d6_mids=[x["mid"] for x in fired_d6],
                s31a_fired_ovf_mids=[x["mid"] for x in fired_ovf],
                c2_touched_mids=sorted(c2_touched_mids),
                xphys_ckpt_shas=loaded_shas,
            )

        assert n_4px_touch_ice_gl == 0 and n_order_mismatch == 0

        if not _D6_IS_RERUN:
"""
    old_if_smoke = "        assert n_4px_touch_ice_gl == 0 and n_order_mismatch == 0\n\n        if not _D6_IS_RERUN:\n"
    assert src.count(old_if_smoke) == 1, "Could not locate `if not _D6_IS_RERUN:` in Outer[42]!"
    src = src.replace(old_if_smoke, "        assert n_4px_touch_ice_gl == 0 and n_order_mismatch == 0\n\n" + s32_helper.replace("        assert n_4px_touch_ice_gl == 0 and n_order_mismatch == 0\n\n", ""), 1)

    old_smoke_ret = "            return rec\n\n        total_fired = len(fired_d6) + len(fired_ovf)\n"
    new_smoke_ret = "            _s32_export_state()\n            return rec\n\n        total_fired = len(fired_d6) + len(fired_ovf)\n"
    assert src.count(old_smoke_ret) == 1, "Could not locate smoke return in Outer[42]!"
    src = src.replace(old_smoke_ret, new_smoke_ret, 1)

    old_nofire_ret = "        if total_fired == 0:\n            rec.update(status=\"applied_no_fire\", rank1_changed=0, n_fired_d6=0, n_fired_ovf=0, submission_sha256=orig_sha)\n            return rec\n"
    new_nofire_ret = (
        "        if total_fired == 0:\n"
        "            rec.update(status=\"applied_no_fire\", rank1_changed=0, n_fired_d6=0, n_fired_ovf=0, submission_sha256=orig_sha)\n"
        "            _s32_export_state()\n"
        "            return rec\n"
    )
    assert src.count(old_nofire_ret) == 1, "Could not locate no-fire return in Outer[42]!"
    src = src.replace(old_nofire_ret, new_nofire_ret, 1)

    old_fin_ret = "            submission_sha256=out_sha,\n        )\n        return rec\n"
    new_fin_ret = "            submission_sha256=out_sha,\n        )\n        _s32_export_state()\n        return rec\n"
    assert src.count(old_fin_ret) == 1, "Could not locate final return in Outer[42]!"
    src = src.replace(old_fin_ret, new_fin_ret, 1)

    ast.parse(src)
    return src


def build_outer43_s32_code(
    molnet_sha: str,
    listwise_sha: str,
    model_file_sha: str,
    model_inner_sha: str,
) -> str:
    code = f'''# ===== S32-L0-R2ONLY (Outer[43]): Hardened BT-4 MolNet + 10-Feature Nonnegative Listwise MRR Tail Overlay =====
# Codex Max Binding Spec:
#   - Strictly L0-R2ONLY: Rank-1 NEVER changes (`new[0] == old[0]`), candidate multiset NEVER changes (`Counter(new) == Counter(old)`).
#   - True NO-WRITE fallback when `S32_LISTWISE_ALPHA=0`, session late, budget/RSS/disk exceeded, or any error occurs.
#   - Fresh in-memory BT-4 v2 index from `/kaggle/working/work/spec_*` + SHA-verified `train_structs.parquet` (0 NaN, chunk=128).
#   - Exact 10 nonnegative features (`base_scale=1.2`, `lam=60.0`), zero imputation; incomplete lists preserve exact S31a list.
import collections as _s32c, gc as _s32gc, hashlib as _s32hash, importlib.util as _s32imp, json as _s32json, math as _s32math, os as _s32os, shutil as _s32sh, time as _s32time, traceback as _s32tb
from pathlib import Path as _s32Path
import numpy as _s32np, pandas as _s32pd

_S32_ALPHA = float(_s32os.environ.get("S32_LISTWISE_ALPHA", "1.0").strip())
_S32_WORK = _s32Path(_s32os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_S32_REC_PATH = _S32_WORK / "000-s32-l0-r2only-receipt.json"
_S32_IS_RERUN = bool(_s32os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

# Section H binding resource & time guard constants
_S32_START_MAX_H = 7.25
_S32_ABORT_H = 7.65
_S32_TOTAL_BUDGET_S = 900.0
_BT4_INDEX_BUDGET_S = 240.0
_BT4_FEATURE_BUDGET_S = 420.0
_S32_DELTA_RSS_ABORT_MB = 10240.0
_S32_TARGET_DELTA_RSS_MB = 8192.0
_S32_MIN_MEM_AVAIL_MB = 3072.0
_S32_MIN_FREE_DISK_MB = 512.0
_BT4_SPARSE_CHUNK = 128

_S32_EXPECTED_SHAS = {{
    "s32_blacktech_molnet.py": "{molnet_sha}",
    "s32_listwise_mrr.py": "{listwise_sha}",
    "s32_l0_r2only_model.json": "{model_file_sha}",
    "model_inner_sha256": "{model_inner_sha}",
    "train_structs.parquet": "f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656",
}}


def _s32_sha256(path: _s32Path) -> str:
    h = _s32hash.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _s32_mem_stats() -> dict:
    vm_rss = -1.0
    vm_hwm = -1.0
    mem_avail = -1.0
    try:
        for ln in _s32Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("VmRSS:"):
                vm_rss = round(float(ln.split()[1]) / 1024.0, 1)
            elif ln.startswith("VmHWM:"):
                vm_hwm = round(float(ln.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    try:
        for ln in _s32Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("MemAvailable:"):
                mem_avail = round(float(ln.split()[1]) / 1024.0, 1)
                break
    except Exception:
        pass
    return dict(vm_rss_mb=vm_rss, proc_vmhwm_mb=vm_hwm, mem_avail_mb=mem_avail)


def _s32_free_disk_mb(path: _s32Path) -> float:
    try:
        return round(float(_s32sh.disk_usage(str(path)).free) / (1024.0 * 1024.0), 1)
    except Exception:
        return -1.0


def _s32_find_unique(fname: str, pref_sub: str, env_k: str) -> _s32Path:
    ev = _s32os.environ.get(env_k, "").strip()
    if ev:
        p = _s32Path(ev)
        if p.is_dir():
            p = p / fname
        if p.is_file():
            return p
        raise FileNotFoundError(f"S32 env override {{env_k}} missing {{fname}}: {{p}}")
    hits = sorted(p for p in _s32Path("/kaggle/input").rglob(fname) if p.is_file())
    if pref_sub:
        pref = [p for p in hits if pref_sub in str(p)]
        if len(pref) == 1:
            return pref[0]
        if len(pref) > 1:
            raise RuntimeError(f"S32 ambiguous preferred asset hits for {{fname}}: {{pref}}")
    if len(hits) != 1:
        raise FileNotFoundError(f"S32 expected unique hit for {{fname}}, found {{len(hits)}}: {{hits}}")
    return hits[0]


def _s32_load_module(name: str, path: _s32Path):
    spec = _s32imp.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = _s32imp.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _s32_validate_submission_df(out_df: _s32pd.DataFrame, ref_df: _s32pd.DataFrame, expected_ids: list[str] | None = None) -> dict:
    assert list(out_df.columns) == ["molecule_id", "smiles"], f"Bad columns: {{list(out_df.columns)}}"
    assert len(out_df) == len(ref_df), f"Row count mismatch: {{len(out_df)}} vs {{len(ref_df)}}"
    assert list(out_df["molecule_id"]) == list(ref_df["molecule_id"]), "molecule_id sequence mismatch!"
    if expected_ids is not None:
        assert len(out_df) == len(expected_ids) and list(out_df["molecule_id"]) == expected_ids, "sample_submission IDs mismatch!"
    r1_changed = 0
    ms_changed = 0
    tail_reordered = 0
    for s_old, s_new in zip(ref_df["smiles"], out_df["smiles"]):
        la = [t.strip() for t in str(s_old).split(";") if t.strip()]
        lb = [t.strip() for t in str(s_new).split(";") if t.strip()]
        assert 1 <= len(lb) <= 25, f"Invalid candidate count: {{len(lb)}}"
        if la != lb:
            tail_reordered += 1
            assert len(set(lb)) == len(lb) and all(lb), "Empty or duplicate SMILES in modified row!"
        if _s32c.Counter(la) != _s32c.Counter(lb):
            ms_changed += 1
        if (la[0] if la else "") != (lb[0] if lb else ""):
            r1_changed += 1
    assert r1_changed == 0, f"S32-L0-R2ONLY invariant violated: rank1_changed={{r1_changed}}"
    assert ms_changed == 0, f"S32-L0-R2ONLY invariant violated: multiset_changed={{ms_changed}}"
    return dict(n_rows=len(out_df), rank1_changed=r1_changed, multiset_changed=ms_changed, n_tail_reordered=tail_reordered)


def _run_s32_l0_r2only():
    t0 = _s32time.time()
    sub_path = _S32_WORK / "submission.csv"
    assert sub_path.is_file(), f"Missing submission.csv at {{sub_path}}"
    orig_sha = _s32_sha256(sub_path)
    nb_t0 = float(globals().get("NB_T0", t0))
    session_start_h = round((t0 - nb_t0) / 3600.0, 4)
    mem0 = _s32_mem_stats()
    entry_rss_mb = mem0["vm_rss_mb"]
    peak_s32_rss_mb = entry_rss_mb

    def _update_mem(tag: str) -> dict:
        nonlocal peak_s32_rss_mb
        ms = _s32_mem_stats()
        if ms["vm_rss_mb"] > peak_s32_rss_mb:
            peak_s32_rss_mb = ms["vm_rss_mb"]
        delta_mb = round(max(0.0, peak_s32_rss_mb - entry_rss_mb), 1) if entry_rss_mb >= 0 else -1.0
        rec[f"rss_{{tag}}_mb"] = ms["vm_rss_mb"]
        rec["peak_s32_rss_mb"] = peak_s32_rss_mb
        rec["s32_delta_rss_mb"] = delta_mb
        rec["proc_vmhwm_mb"] = ms["proc_vmhwm_mb"]
        rec["mem_avail_mb"] = ms["mem_avail_mb"]
        return ms

    rec = dict(
        version="s32_l0_r2only_v1",
        status="init",
        is_rerun=bool(_S32_IS_RERUN),
        alpha=_S32_ALPHA,
        session_start_h=session_start_h,
        input_submission_sha256=orig_sha,
        submission_sha256=orig_sha,
        fallback_reason="",
        rank1_changed=0,
        multiset_changed=0,
        n_tail_reordered=0,
        n_s31_models=0,
        entry_rss_mb=entry_rss_mb,
        peak_s32_rss_mb=peak_s32_rss_mb,
        s32_delta_rss_mb=0.0,
        proc_vmhwm_mb=mem0["proc_vmhwm_mb"],
        mem_avail_mb=mem0["mem_avail_mb"],
        free_disk_mb=_s32_free_disk_mb(_S32_WORK),
    )

    try:
        # 1) Section I: TRUE NO-WRITE `S32_LISTWISE_ALPHA=0` fallback (checked FIRST!)
        if _S32_ALPHA == 0.0:
            S_chk = globals().get("_S32_STATE")
            if isinstance(S_chk, dict) and S_chk.get("submission_sha256_at_entry"):
                assert orig_sha == S_chk["submission_sha256_at_entry"], "Entry SHA mismatch on alpha=0!"
            _update_mem("end")
            rec.update(
                status="preserved_s31a",
                fallback_reason="alpha_zero_fallback",
                submission_sha256=_s32_sha256(sub_path),
                elapsed_s=round(_s32time.time() - t0, 2),
            )
            assert rec["submission_sha256"] == orig_sha
            return rec

        # 2) Section H: Session time / RAM / disk entry guards
        if _S32_IS_RERUN and session_start_h > _S32_START_MAX_H:
            rec.update(status="preserved_s31a", fallback_reason=f"late_session_start_{{session_start_h:.2f}}h")
            return rec
        if rec["free_disk_mb"] >= 0 and rec["free_disk_mb"] < _S32_MIN_FREE_DISK_MB:
            rec.update(status="preserved_s31a", fallback_reason=f"low_disk_{{rec['free_disk_mb']}}mb")
            return rec
        if rec["mem_avail_mb"] >= 0 and rec["mem_avail_mb"] < _S32_MIN_MEM_AVAIL_MB:
            rec.update(status="preserved_s31a", fallback_reason=f"low_entry_mem_avail_{{rec['mem_avail_mb']}}mb")
            return rec

        # 3) Verify _S32_STATE from Outer[42]
        S32 = globals().get("_S32_STATE")
        if not isinstance(S32, dict):
            raise RuntimeError("_S32_STATE missing from Outer[42]!")
        assert S32.get("submission_sha256_at_entry") == orig_sha, (
            f"submission.csv mutated between Outer[42] and Outer[43]: {{S32.get('submission_sha256_at_entry')}} vs {{orig_sha}}"
        )
        assert int(S32.get("n_s31_models", -1)) == 0, f"Forbidden S31 models detected: {{S32.get('n_s31_models')}}"
        rec["n_s31_models"] = 0

        # Deterministic state digest for receipt (Gate J11)
        _st_h = _s32hash.sha256()
        _st_h.update(orig_sha.encode("utf-8"))
        _st_h.update(_s32json.dumps(S32.get("coverage_counters", {{}}), sort_keys=True).encode("utf-8"))
        _st_h.update(_s32json.dumps(S32.get("xphys_ckpt_shas", {{}}), sort_keys=True).encode("utf-8"))
        rec["s32_state_sha256"] = _st_h.hexdigest()

        # 4) Load & SHA-verify S32 bundle assets from `casmi26-s32-meta`
        p_molnet = _s32_find_unique("s32_blacktech_molnet.py", "casmi26-s32-meta", "S32_META_DIR")
        p_listw = _s32_find_unique("s32_listwise_mrr.py", "casmi26-s32-meta", "S32_META_DIR")
        p_model = _s32_find_unique("s32_l0_r2only_model.json", "casmi26-s32-meta", "S32_META_DIR")
        p_ts = _s32_find_unique("train_structs.parquet", "casmi26-v2-pool", "S32_TRAIN_STRUCTS_PATH")

        asset_shas = {{
            "s32_blacktech_molnet.py": _s32_sha256(p_molnet),
            "s32_listwise_mrr.py": _s32_sha256(p_listw),
            "s32_l0_r2only_model.json": _s32_sha256(p_model),
            "train_structs.parquet": _s32_sha256(p_ts),
        }}
        for ak, got_sha in asset_shas.items():
            assert got_sha == _S32_EXPECTED_SHAS[ak], f"SHA mismatch for {{ak}}: got {{got_sha}}, expected {{_S32_EXPECTED_SHAS[ak]}}"

        mod_mn = _s32_load_module("_s32_molnet_mod", p_molnet)
        mod_lw = _s32_load_module("_s32_listwise_mod", p_listw)
        model_raw = _s32json.loads(p_model.read_text(encoding="utf-8"))
        assert model_raw.get("model_sha256") == _S32_EXPECTED_SHAS["model_inner_sha256"], "Model inner SHA mismatch!"
        mdl = mod_lw.NonnegListwiseR2Model.from_dict(model_raw, verify_sha=True)
        rec["asset_shas"] = asset_shas
        rec["model_sha256"] = model_raw["model_sha256"]
        rec["model_weights"] = {{fn: round(float(wv), 4) for fn, wv in zip(mdl.feat_names, mdl.w_)}}

        # 5) Locate Frozen[36] CSR spectrum cache (strictly work/spec_*, NEVER external_reference!)
        csr_dir = _s32Path(_s32os.environ.get("S32_SPEC_WORK_DIR", str(_S32_WORK / "work")))
        for fn in ("spec_meta.parquet", "spec_off.npy", "spec_mz.npy", "spec_it.npy"):
            assert (csr_dir / fn).is_file(), f"Missing Frozen[36] CSR file: {{csr_dir / fn}}"

        # Check time/RSS before fresh BT-4 index build
        if _S32_IS_RERUN and ((_s32time.time() - nb_t0) / 3600.0 > _S32_ABORT_H):
            rec.update(status="preserved_s31a", fallback_reason="abort_h_before_bt4_index")
            return rec

        t_idx0 = _s32time.time()
        ref_index = mod_mn.build_molnet_ref_index(
            csr_dir, p_ts, cache_path=None, top_k_peaks=36, prefer_timstof=False, verify_sha=True
        )
        t_idx_s = round(_s32time.time() - t_idx0, 2)
        rec["bt4_index_s"] = t_idx_s
        rec["bt4_ref_counts"] = dict(
            pos=int(len(ref_index["pos"]["sids"])),
            neg=int(len(ref_index["neg"]["sids"])),
            rejected_invalid_rows=int(ref_index["n_rejected_invalid_rows"]),
        )
        _ms_idx = _update_mem("after_index")
        if _S32_IS_RERUN and (
            t_idx_s > _BT4_INDEX_BUDGET_S
            or rec["s32_delta_rss_mb"] >= _S32_DELTA_RSS_ABORT_MB
            or (_ms_idx["mem_avail_mb"] >= 0 and _ms_idx["mem_avail_mb"] < _S32_MIN_MEM_AVAIL_MB)
        ):
            del ref_index; _s32gc.collect()
            rec.update(status="preserved_s31a", fallback_reason=f"bt4_index_budget_or_rss_{{t_idx_s}}s")
            return rec

        # 6) Compute hardened BT-4 features ONLY for scored molecules (zero truth exclusion!)
        sub_df = _s32pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        scored_mids = list(S32["scored_mids"])
        # Use S31a final orders (in rerun: post-D6/OVF submission.csv; in smoke: s31a_dryrun_order_by_mid for rerun-shaped dry run!)
        orders_by_mid = S32["final_s31a_order_by_mid"] if _S32_IS_RERUN else S32["s31a_dryrun_order_by_mid"]
        cands_for_bt4 = {{m: orders_by_mid[m][:25] for m in scored_mids if m in orders_by_mid and len(orders_by_mid[m]) >= 2}}

        t_feat0 = _s32time.time()
        deadline_feat = min(t_feat0 + _BT4_FEATURE_BUDGET_S, t0 + _S32_TOTAL_BUDGET_S)
        mn_map, mn_stats = mod_mn.compute_molnet_features(
            S32["spec_by_mid"],
            cands_for_bt4,
            ref_index,
            exclude_ik14s=None,
            exclude_scafs_by_mid=None,
            min_dm=0.05,
            max_dm=250.0,
            coarse_k=48,
            top_nbrs=16,
            max_query_specs=6,
            sparse_chunk=_BT4_SPARSE_CHUNK,
            deadline_ts=deadline_feat if _S32_IS_RERUN else None,
        )
        t_feat_s = round(_s32time.time() - t_feat0, 2)
        del ref_index
        _s32gc.collect()
        rec["bt4_feature_s"] = t_feat_s
        rec["bt4_stats"] = mn_stats
        _ms_feat = _update_mem("after_feat")
        if _S32_IS_RERUN and (
            rec["s32_delta_rss_mb"] >= _S32_DELTA_RSS_ABORT_MB
            or (_ms_feat["mem_avail_mb"] >= 0 and _ms_feat["mem_avail_mb"] < _S32_MIN_MEM_AVAIL_MB)
            or (_s32time.time() - t0) > _S32_TOTAL_BUDGET_S
        ):
            rec.update(status="preserved_s31a", fallback_reason="budget_or_rss_after_bt4_features")
            return rec

        # 7) Score every molecule with exact 10-feature nonnegative S32-L0-R2ONLY model!
        n4_dict_map = S32["n4_maps"]
        xp_dict_map = S32["xphys_maps"]
        n4_keys = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
        xp_keys = ("s20_s2", "s20_s3", "s22_s1", "s22_s2")
        d2_out = S32["d2_out"]
        dnx_out = S32["dnx_out"]

        def _apply_s32_to_df(base_df: _s32pd.DataFrame, alpha_val: float) -> tuple[_s32pd.DataFrame, dict]:
            new_rows = []
            st_cnt = _s32c.Counter()
            n_nan_sc = 0
            for mid, raw_s in base_df.itertuples(index=False, name=None):
                m = str(mid)
                cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
                if alpha_val == 0.0 or m not in cands_for_bt4 or len(cs) < 2:
                    st_cnt["passthrough"] += 1
                    new_rows.append(";".join(cs))
                    continue
                top25 = cs[:25]
                tail_ext = cs[25:]
                n4_l = [n4_dict_map.get(k, {{}}).get(m, {{}}) for k in n4_keys]
                xp_l = [xp_dict_map.get(k, {{}}).get(m, {{}}) for k in xp_keys]
                fi = mod_lw.build_r2only_slate_features(
                    top25,
                    list(range(len(top25))),
                    n4_l,
                    xp_l,
                    d2_dict=d2_out.get(m, {{}}),
                    dnx_dict=dnx_out.get(m, {{}}),
                    mn_map=mn_map.get(m, {{}}),
                    require_all_4p=False,
                    require_all_xphys=True,
                    require_dd=True,
                    require_bt4=True,
                    base_scale=mdl.base_scale,
                )
                if not fi["eligible"]:
                    st_cnt[f"skip_{{fi['skip_reason']}}"] += 1
                    new_rows.append(";".join(cs))
                    continue
                sc = mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=alpha_val)
                if not _s32np.all(_s32np.isfinite(sc)):
                    n_nan_sc += 1
                    st_cnt["skip_nan_score"] += 1
                    new_rows.append(";".join(cs))
                    continue
                ord_idx = mod_lw.order_r2only(sc, list(range(len(top25))), alpha=alpha_val, eligible=True)
                reord = [top25[i] for i in ord_idx]
                assert reord[0] == top25[0] and _s32c.Counter(reord) == _s32c.Counter(top25)
                st_cnt["scored_active"] += 1
                if reord != top25:
                    st_cnt["tail_changed"] += 1
                new_rows.append(";".join(reord + tail_ext))
            out_df = base_df.copy()
            out_df["smiles"] = new_rows
            return out_df, dict(counts=dict(st_cnt), n_nan_scores=n_nan_sc)

        # Load sample_submission IDs if present for Gate J10 validation
        expected_ids = None
        comp = globals().get("COMP")
        if comp is not None and (_s32Path(str(comp)) / "sample_submission.csv").is_file():
            expected_ids = _s32pd.read_csv(_s32Path(str(comp)) / "sample_submission.csv", dtype=str, keep_default_na=False)["molecule_id"].tolist()

        # Coverage summary (Gate J3/J4)
        rec["coverage"] = dict(
            n_n4_nonempty={{k: len(n4_dict_map.get(k, {{}})) for k in n4_keys}},
            n_xphys_nonempty={{k: len(xp_dict_map.get(k, {{}})) for k in xp_keys}},
            n_d2_nonempty=len(d2_out),
            n_dnx_nonempty=len(dnx_out),
            n_ice_nonempty=sum(1 for v in S32["ice_out"].values() if isinstance(v, dict) and any(x is not None for x in v.values())),
            n_gl_nonempty=sum(1 for v in S32["gl_out"].values() if isinstance(v, dict) and any(x is not None for x in v.values())),
            n_bt4_nonempty=len(mn_map),
            n_bt4_targets=len(cands_for_bt4),
        )

        # 8) Commit Smoke vs Rerun Execution
        if not _S32_IS_RERUN:
            # Gate J9: Rerun-shaped dry run on S31a dry-run output (400 rows!)
            s31a_dry_p = _S32_WORK / "s31a_d6_ovf_dryrun.csv"
            dry_base_df = _s32pd.read_csv(s31a_dry_p, dtype=str, keep_default_na=False) if s31a_dry_p.is_file() else sub_df.copy()
            dry_out_df, dry_st = _apply_s32_to_df(dry_base_df, _S32_ALPHA)
            dry_val = _s32_validate_submission_df(dry_out_df, dry_base_df, expected_ids=expected_ids)
            dry_out_df.to_csv(_S32_WORK / "s32_l0_r2only_dryrun.csv", index=False)

            # Gate J7: Verify alpha=0 produces byte-identical dataframe & untouched submission.csv SHA!
            a0_df, _ = _apply_s32_to_df(dry_base_df, 0.0)
            assert a0_df.equals(dry_base_df), "alpha=0 dry-run equality failed!"
            after_sha = _s32_sha256(sub_path)
            assert after_sha == orig_sha, "Commit smoke unexpectedly modified submission.csv!"

            elapsed_s = round(_s32time.time() - t0, 2)
            _ms_end = _update_mem("end")
            # Mandatory Kaggle T4 Smoke Gates (J1–J11)!
            assert rec["n_s31_models"] == 0
            assert rec["coverage"]["n_d2_nonempty"] >= 12 and rec["coverage"]["n_dnx_nonempty"] >= 12
            assert all(v >= 12 for v in rec["coverage"]["n_xphys_nonempty"].values())
            assert rec["coverage"]["n_bt4_nonempty"] == 12
            assert dry_st["counts"].get("scored_active", 0) == 12, f"Expected 12 active smoke mols: {{dry_st}}"
            assert dry_st["n_nan_scores"] == 0
            assert dry_val["rank1_changed"] == 0 and dry_val["multiset_changed"] == 0
            assert elapsed_s < 300.0, f"S32 smoke exceeded 5-min gate: {{elapsed_s}}s"
            assert rec["s32_delta_rss_mb"] < _S32_TARGET_DELTA_RSS_MB, f"S32 smoke delta RSS exceeded 8 GB: {{rec['s32_delta_rss_mb']}} MB"
            if _ms_end["mem_avail_mb"] >= 0:
                assert _ms_end["mem_avail_mb"] > _S32_MIN_MEM_AVAIL_MB, f"Low MemAvailable after S32 smoke: {{_ms_end['mem_avail_mb']}} MB"

            rec.update(
                status="commit_dryrun_ok",
                dryrun_stats=dry_st,
                dryrun_validation=dry_val,
                n_tail_reordered=int(dry_val["n_tail_reordered"]),
                alpha_zero_parity_ok=True,
                submission_sha256=after_sha,
                elapsed_s=elapsed_s,
            )
            return rec

        # Active Rerun Path (Section I Atomic Write!)
        out_df, run_st = _apply_s32_to_df(sub_df, _S32_ALPHA)
        run_val = _s32_validate_submission_df(out_df, sub_df, expected_ids=expected_ids)
        assert run_st["n_nan_scores"] == 0, f"Non-finite S32 scores in rerun: {{run_st}}"

        if run_val["n_tail_reordered"] == 0:
            _update_mem("end")
            rec.update(
                status="preserved_s31a",
                fallback_reason="zero_tail_reorders",
                run_stats=run_st,
                run_validation=run_val,
                submission_sha256=_s32_sha256(sub_path),
                elapsed_s=round(_s32time.time() - t0, 2),
            )
            return rec

        # Atomic write -> re-read -> re-verify -> os.replace!
        tmp_p = _S32_WORK / "submission.s32.tmp"
        out_df.to_csv(tmp_p, index=False)
        re_df = _s32pd.read_csv(tmp_p, dtype=str, keep_default_na=False)
        assert re_df.equals(out_df), "Re-read submission.s32.tmp differs from in-memory out_df!"
        _s32_validate_submission_df(re_df, sub_df, expected_ids=expected_ids)
        sub_df.to_csv(_S32_WORK / "submission_pre_s32.csv", index=False)
        _s32os.replace(tmp_p, sub_path)
        new_sha = _s32_sha256(sub_path)
        _update_mem("end")
        rec.update(
            status="applied",
            run_stats=run_st,
            run_validation=run_val,
            n_tail_reordered=int(run_val["n_tail_reordered"]),
            rank1_changed=0,
            multiset_changed=0,
            submission_sha256=new_sha,
            elapsed_s=round(_s32time.time() - t0, 2),
        )
        return rec
    except Exception as _exc:
        _update_mem("err")
        rec.update(
            status="preserved_s31a",
            fallback_reason=f"exception:{{type(_exc).__name__}}:{{_exc}}",
            traceback=_s32tb.format_exc()[-1500:],
            submission_sha256=_s32_sha256(sub_path) if sub_path.is_file() else orig_sha,
            elapsed_s=round(_s32time.time() - t0, 2),
        )
        assert rec["submission_sha256"] == orig_sha, "Exception fallback failed to preserve original submission.csv!"
        if not _S32_IS_RERUN:
            _S32_REC_PATH.write_text(_s32json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
            raise
        return rec
    finally:
        _S32_REC_PATH.write_text(_s32json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S32-L0-R2ONLY RECEIPT]", _s32json.dumps(rec, sort_keys=True), flush=True)


if __name__ != "_s32_unit_test":
    _run_s32_l0_r2only()
'''
    ast.parse(code)
    z_b64 = base64.b64encode(zlib.compress(code.encode("utf-8"), level=9)).decode("ascii")
    wrapper = (
        "# ===== S32-L0-R2ONLY (Outer[43]): Hardened BT-4 MolNet + 10-Feat Nonneg Listwise MRR Overlay =====\n"
        "import base64 as _s32b64, zlib as _s32z\n"
        f"_S32_CELL43_Z = '{z_b64}'\n"
        "exec(_s32z.decompress(_s32b64.b64decode(_S32_CELL43_Z)).decode('utf-8'), globals())\n"
    )
    ast.parse(wrapper)
    return wrapper


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest.json SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA, "cv50_top25_slates.parquet SHA mismatch!"
    s31a_sha = sha256_file(S31A_NB)
    assert s31a_sha == EXPECTED_S31A_SHA, f"Parent S31a SHA mismatch: got {s31a_sha}, expected {EXPECTED_S31A_SHA}"

    molnet_sha = sha256_file(S32_META_DS_DIR / "s32_blacktech_molnet.py")
    listwise_sha = sha256_file(S32_META_DS_DIR / "s32_listwise_mrr.py")
    model_file_sha = sha256_file(S32_META_DS_DIR / "s32_l0_r2only_model.json")
    model_inner_sha = json.loads((S32_META_DS_DIR / "s32_l0_r2only_model.json").read_text(encoding="utf-8"))["model_sha256"]

    nb = json.loads(S31A_NB.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 44, f"Expected 44 outer cells in S31a, got {len(nb['cells'])}"

    # Verify Outer[43] in S31a is the V66AG proof cell
    c43_proof_src = "".join(nb["cells"][43]["source"])
    assert "000-v66ag-proof.json" in c43_proof_src, "Outer[43] in S31a is not V66AG proof cell!"

    # Patch Outer[37] and Outer[42], insert NEW Outer[43] right before proof cell (now Outer[44])!
    c37_new, _ = patch_outer37_for_s32("".join(nb["cells"][37]["source"]))
    c42_new = patch_outer42_for_s32("".join(nb["cells"][42]["source"]))
    c43_s32_new = build_outer43_s32_code(molnet_sha, listwise_sha, model_file_sha, model_inner_sha)

    nb["cells"][37]["source"] = c37_new
    nb["cells"][42]["source"] = c42_new
    s32_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": c43_s32_new,
    }
    nb["cells"].insert(43, s32_cell)
    assert len(nb["cells"]) == 45
    assert "000-v66ag-proof.json" in "".join(nb["cells"][44]["source"])

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst_nb_path = DST_DIR / DST_NB_NAME
    nb_bytes = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    assert len(nb_bytes) < 1_000_000, f"Notebook exceeds 1 MB Kaggle source limit: {len(nb_bytes)} bytes!"
    dst_nb_path.write_bytes(nb_bytes)
    dst_sha = sha256_file(dst_nb_path)

    # Update kernel-metadata.json (exact aligned slug/title + exact 28 datasets, 0 S31 datasets!)
    meta = json.loads(S31A_META.read_text(encoding="utf-8"))
    meta["id"] = DST_KERNEL_ID
    meta["title"] = DST_KERNEL_TITLE
    meta["code_file"] = DST_NB_NAME
    ds_list = list(meta["dataset_sources"])
    assert not any("s31" in d.lower() for d in ds_list), f"Forbidden S31 dataset found: {ds_list}"
    if S32_META_DATASET not in ds_list:
        ds_list.append(S32_META_DATASET)
    assert len(ds_list) == 28, f"Expected 28 datasets, got {len(ds_list)}"
    meta["dataset_sources"] = ds_list
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Verify byte-identity of ALL 42 unchanged outer cells (0..36, 38..41, 44==S31a[43])!
    orig_nb = json.loads(S31A_NB.read_text(encoding="utf-8"))
    for idx in list(range(37)) + [38, 39, 40, 41]:
        assert nb["cells"][idx] == orig_nb["cells"][idx], f"Unintended mutation in Outer[{idx}]!"
    assert nb["cells"][44] == orig_nb["cells"][43], "Unintended mutation in V66AG proof cell!"

    manifest = dict(
        candidate="S32-L0-R2ONLY",
        parent_s31a_sha256=s31a_sha,
        staged_nb=str(dst_nb_path),
        staged_sha256=dst_sha,
        staged_bytes=len(nb_bytes),
        n_outer_cells=45,
        n_datasets=len(ds_list),
        s32_meta_dataset=S32_META_DATASET,
        expected_asset_shas=dict(
            s32_blacktech_molnet_py=molnet_sha,
            s32_listwise_mrr_py=listwise_sha,
            s32_l0_r2only_model_json=model_file_sha,
            model_inner_sha256=model_inner_sha,
        ),
    )
    (DST_DIR / "stage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
