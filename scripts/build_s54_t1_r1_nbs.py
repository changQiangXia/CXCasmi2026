#!/usr/bin/env python3
"""Assemble Slot 3 (`S54-T1A`: 3-Paradigm R1 Swap + 3 Tricks R2-25) and
Slot 4 (`S54-T1B`: Pure Self-Trained Zero-Leakage 2/2 Unanimous R1 Swap + 3 Tricks R2-25).

Both share 100% identical base (`Cosmorin 0.532` Cells 0..41 & 44 + Cell 09 v2_pool guard + Cell 42
Trick-1 `NEON17_LIB_SHIELD_TAU=1.05` + Cell 43 BioNP `37->25` 6-Judge + 75Z/25RRF NaN-Aware R2-25),
and add ZERO LightGBM, pure paradigm-blocked MAD-z Rank-1 consensus with a hard global swap cap!
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_DIR = ROOT / "notebooks/submission/casmi26-s54t0-0532-wholedb-g1only-probe"
SRC_NB = SRC_DIR / "casmi26-s54t0-0532-wholedb-g1only-probe.ipynb"
SRC_META = SRC_DIR / "kernel-metadata.json"

from scripts.build_s54_t0b_keep1_3tricks_nb import CELL43_CODE as BASE_T0B_CELL43


R1_CONSENSUS_PATCH = r"""
def _tb_mad_z(v):
    ok = _tbnp.isfinite(v)
    out = _tbnp.full(len(v), _tbnp.nan, dtype=_tbnp.float64)
    if int(ok.sum()) < 2:
        return out
    med = float(_tbnp.median(v[ok]))
    mad = float(_tbnp.median(_tbnp.abs(v[ok] - med)))
    sc = max(1.4826 * mad, float(_tbnp.std(v[ok])), 1e-8)
    out[ok] = _tbnp.clip((v[ok] - med) / sc, -5.0, 5.0)
    return out


def _tb_eval_r1_candidate(cs, lm, jmaps, mid, cnt):
    # Returns (proposed_top_idx, bm_margin, top1_blocks, min_margin) or None if gate does not fire.
    n = len(cs)
    if lm >= S54_R1_TAU_LIB or n < 2:
        return None
    req_j = min(3, int(cnt.max())) if len(cnt) else 1

    def _block_score(blk):
        bn = _tbnp.zeros(n, dtype=_tbnp.float64)
        bd = _tbnp.zeros(n, dtype=_tbnp.float64)
        for jname, w in blk:
            jd = jmaps[jname].get(mid) or {}
            v = _tbnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _tbnp.nan for s in cs], dtype=_tbnp.float64)
            z = _tb_mad_z(v)
            ok = _tbnp.isfinite(z)
            bn[ok] += w * z[ok]
            bd[ok] += w
        if int((bd > 0).sum()) < 2:
            return None
        return _tbnp.where(bd > 0, bn / _tbnp.maximum(bd, 1e-8), _tbnp.nan)

    b_ig = _block_score([('ice', 1.0), ('gl', 0.7)])
    b_v = _block_score([('v12', 1.0), ('v14', 1.1)])
    b_s = _block_score([('s38', 0.9), ('s39', 1.1)])

    if S54_R1_SELF_ONLY:
        b_sc = [b for b in (b_v, b_s) if b is not None]
        if len(b_sc) < 2:
            return None
    else:
        b_sc = [b for b in (b_ig, b_v, b_s) if b is not None]
        if len(b_sc) < 2:
            return None

    mb = _tbnp.nanmean(_tbnp.vstack(b_sc), axis=0)
    if not _tbnp.any(_tbnp.isfinite(mb)):
        return None
    top = int(_tbnp.nanargmax(mb))
    if top == 0 or int(cnt[top]) < req_j:
        return None
    t1_cnt = sum(1 for bs in b_sc if _tbnp.isfinite(bs[top]) and int(_tbnp.nanargmax(bs)) == top)
    margs = [float(bs[top] - bs[0]) for bs in b_sc if _tbnp.isfinite(bs[top]) and _tbnp.isfinite(bs[0])]
    if len(margs) < 2:
        return None
    bm = float(_tbnp.median(margs))
    min_m = float(min(margs))
    no_veto = all((float(bs[0] - bs[top]) < S54_R1_VETO_THR) for bs in b_sc if _tbnp.isfinite(bs[top]) and _tbnp.isfinite(bs[0]))
    if S54_R1_SELF_ONLY and b_ig is not None and _tbnp.isfinite(b_ig[top]) and _tbnp.isfinite(b_ig[0]):
        if float(b_ig[0] - b_ig[top]) >= 1.20:
            no_veto = False
    if t1_cnt >= S54_R1_MIN_TOP1 and bm >= S54_R1_MIN_BM and min_m > 0.20 and no_veto:
        return (top, bm, t1_cnt, min_m)
    return None
"""


def build_cell43_r1(tag: str, self_only: bool, tau_lib: float, min_top1: int, min_bm: float, max_cap_frac: float) -> str:
    code = BASE_T0B_CELL43
    # 1. Update tag & inject R1 config constants right after S54_T0B_JUDGES
    code = code.replace(
        "S54_T0B_TAG = 's54_t0b_exact0532_keep1_3tricks_bionp37'",
        (
            f"S54_T0B_TAG = '{tag}'\n"
            f"S54_R1_SELF_ONLY = {bool(self_only)}\n"
            f"S54_R1_TAU_LIB = {float(tau_lib)}\n"
            f"S54_R1_MIN_TOP1 = {int(min_top1)}\n"
            f"S54_R1_MIN_BM = {float(min_bm)}\n"
            f"S54_R1_VETO_THR = 0.80\n"
            f"S54_R1_MAX_CAP_FRAC = {float(max_cap_frac)}"
        ),
        1,
    )
    # 2. Inject MAD-z + Paradigm-Blocked R1 evaluator right before _tb_rerank_keep1_3tricks
    anchor_fn = "def _tb_rerank_keep1_3tricks(cs, n_base, lm, jmaps, mid):"
    assert anchor_fn in code
    code = code.replace(anchor_fn, R1_CONSENSUS_PATCH + "\n\n" + anchor_fn, 1)

    # 3. Return `cnt` and `sc` helper or accept `chosen_r1=0` in `_tb_rerank_keep1_3tricks`!
    old_ret = """    rest = _tbnp.arange(1, n, dtype=_tbnp.int64)
    rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]
    final = [cs[0]] + [cs[int(i)] for i in rest_ord[:24]]
    n_nov_in = sum(1 for i in rest_ord[:24] if int(i) >= n_base)
    return final, (final != cs[:n_base]), n_nov_in"""
    new_ret = """    return sc, cnt"""
    assert old_ret in code
    code = code.replace(old_ret, new_ret, 1)

    old_early = """    if n <= 1:
        return list(cs), False, 0"""
    new_early = """    if n <= 1:
        return _tbnp.zeros(n, dtype=_tbnp.float64), _tbnp.zeros(n, dtype=_tbnp.int32)"""
    assert old_early in code
    code = code.replace(old_early, new_early, 1)

    old_early2 = """    if not _tbnp.any(den > 0):
        return list(cs[:25]), False, 0"""
    new_early2 = """    if not _tbnp.any(den > 0):
        return None, cnt"""
    assert old_early2 in code
    code = code.replace(old_early2, new_early2, 1)

    # 4. Replace final loop in _t0b_overlay_run with 2-pass (Pass 1: score R2-25 + collect R1 proposals; apply hard cap; Pass 2: finalize!)
    old_loop = """    jmaps = dict(ice=ice_map, gl=gl_map, v12=v12_map, v14=v14_map, s38=s38_map, s39=s39_map)
    new_smis = []
    n_chg = n_short_filled = n_nov_admitted = n_hi_lib_chg = n_err = 0
    for mid, orig_str in zip(sub['molecule_id'].astype(str).tolist(), sub['smiles'].tolist()):
        orig = [t for t in str(orig_str).split(';') if t][:25]
        try:
            cs = pool37.get(mid)
            if not cs or len(cs) < 2 or not orig:
                new_smis.append(orig_str); continue
            assert cs[0] == orig[0], f'pool37 R1 mismatch on {mid}'
            lm = float(lm_map.get(mid, 0.0))
            final, chg, n_nin = _tb_rerank_keep1_3tricks(cs, len(orig), lm, jmaps, mid)
            assert final[0] == orig[0] and len(final) <= 25 and len(set(final)) == len(final) and all(s and ';' not in s for s in final)
            if len(final) > len(orig): n_short_filled += 1
            if chg:
                n_chg += 1
                if lm >= 0.80: n_hi_lib_chg += 1
            n_nov_admitted += n_nin
            new_smis.append(';'.join(final))
        except Exception:
            n_err += 1
            new_smis.append(orig_str)

    out_df = sub.copy(); out_df['smiles'] = new_smis
    for mid, a, b in zip(sub['molecule_id'].astype(str), sub['smiles'], out_df['smiles']):
        assert a.split(';')[0] == b.split(';')[0], f'KEEP1 violated on {mid}'
    audit.update(
        n_changed=n_chg, n_hi_lib_changed=n_hi_lib_chg, n_short_filled=n_short_filled,
        n_novel_in_top25=n_nov_admitted, n_mol_errors=n_err, elapsed_s=round(_tbt.time() - t0, 1),
    )
    if not rerun:
        assert st_ret['n_s38_scored'] >= 1 and st_ret['n_s39_scored'] >= 1 and st_ret['n_novel_total'] >= 1, f'S38/S39 smoke fail: {audit}'
        assert st_v['n_v12_scored'] >= 1 and st_v['n_v14_scored'] >= 1, f'V12/V14 smoke fail: {audit}'
        assert n_err == 0 and audit['r1_moved'] == 0, f'Error/R1 fail: {audit}'"""

    new_loop = """    jmaps = dict(ice=ice_map, gl=gl_map, v12=v12_map, v14=v14_map, s38=s38_map, s39=s39_map)
    mids_list = sub['molecule_id'].astype(str).tolist()
    orig_strs = sub['smiles'].tolist()

    # Pass 1: Compute R2-25 unified scores + collect paradigm-blocked R1 swap proposals
    per_mol_sc, r1_props = {}, []
    n_err = 0
    for mid, orig_str in zip(mids_list, orig_strs):
        orig = [t for t in str(orig_str).split(';') if t][:25]
        try:
            cs = pool37.get(mid)
            if not cs or len(cs) < 2 or not orig:
                continue
            assert cs[0] == orig[0], f'pool37 R1 mismatch on {mid}'
            lm = float(lm_map.get(mid, 0.0))
            sc, cnt = _tb_rerank_keep1_3tricks(cs, len(orig), lm, jmaps, mid)
            if sc is None:
                continue
            per_mol_sc[mid] = (cs, orig, lm, sc, cnt)
            prop = _tb_eval_r1_candidate(cs, lm, jmaps, mid, cnt)
            if prop is not None:
                top_i, bm, t1c, mm = prop
                r1_props.append((bm, mm, mid, top_i, t1c))
        except Exception:
            n_err += 1

    # Enforce hard global swap cap (sorted by strongest median paradigm margin!)
    max_r1_swaps = max(1, int(_tbm.floor(len(mids_list) * S54_R1_MAX_CAP_FRAC)))
    r1_props.sort(key=lambda x: (-x[0], -x[1]))
    approved_r1 = {mid: (top_i, bm, t1c) for bm, mm, mid, top_i, t1c in r1_props[:max_r1_swaps]}

    # Pass 2: Assemble final Top-25 per molecule with strict per-molecule fail-safe
    new_smis = []
    n_chg = n_short_filled = n_nov_admitted = n_hi_lib_chg = r1_sw = r1_nov_sw = 0
    for mid, orig_str in zip(mids_list, orig_strs):
        if mid not in per_mol_sc:
            new_smis.append(orig_str); continue
        cs, orig, lm, sc, _ = per_mol_sc[mid]
        try:
            r1_idx = 0
            if mid in approved_r1:
                r1_idx = int(approved_r1[mid][0])
                assert lm < S54_R1_TAU_LIB, f'lib_shield violated on R1 swap {mid}'
                r1_sw += 1
                if r1_idx >= len(orig):
                    r1_nov_sw += 1
            rest = _tbnp.array([i for i in range(len(cs)) if i != r1_idx], dtype=_tbnp.int64)
            rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]
            final = [cs[r1_idx]] + [cs[int(i)] for i in rest_ord[:24]]
            assert len(final) <= 25 and len(set(final)) == len(final) and all(s and ';' not in s for s in final)
            if lm >= S54_R1_TAU_LIB:
                assert final[0] == orig[0], f'High-lib R1 moved on {mid}'
            if len(final) > len(orig): n_short_filled += 1
            if final != orig:
                n_chg += 1
                if lm >= 0.80: n_hi_lib_chg += 1
            n_nov_admitted += sum(1 for i in ([r1_idx] + rest_ord[:24].tolist()) if int(i) >= len(orig))
            new_smis.append(';'.join(final))
        except Exception:
            n_err += 1
            new_smis.append(orig_str)

    out_df = sub.copy(); out_df['smiles'] = new_smis
    assert r1_sw <= max_r1_swaps, f'Hard cap violated: {r1_sw} > {max_r1_swaps}'
    for mid, a, b in zip(mids_list, orig_strs, out_df['smiles']):
        if float(lm_map.get(mid, 0.0)) >= S54_R1_TAU_LIB:
            assert a.split(';')[0] == b.split(';')[0], f'lib>={S54_R1_TAU_LIB} R1 violated on {mid}'
    audit.update(
        r1_moved=r1_sw, r1_novel_swaps=r1_nov_sw, r1_proposed=len(r1_props), r1_cap=max_r1_swaps,
        n_changed=n_chg, n_hi_lib_changed=n_hi_lib_chg, n_short_filled=n_short_filled,
        n_novel_in_top25=n_nov_admitted, n_mol_errors=n_err, elapsed_s=round(_tbt.time() - t0, 1),
    )
    if not rerun:
        assert st_ret['n_s38_scored'] >= 1 and st_ret['n_s39_scored'] >= 1 and st_ret['n_novel_total'] >= 1, f'S38/S39 smoke fail: {audit}'
        assert st_v['n_v12_scored'] >= 1 and st_v['n_v14_scored'] >= 1, f'V12/V14 smoke fail: {audit}'
        assert n_err == 0, f'Error fail: {audit}'"""

    assert old_loop in code, "Could not match old_loop!"
    code = code.replace(old_loop, new_loop, 1)
    code = code.replace("s54t0b_overlay_audit.json", f"{tag}_audit.json")
    code = code.replace("submission_pre_s54t0b.csv", f"submission_pre_{tag}.csv")
    code = code.replace("[S54-T0B]", f"[{tag}]")
    return code


def write_variant(slug: str, title: str, tag: str, self_only: bool, tau_lib: float, min_top1: int, min_bm: float, max_cap_frac: float):
    assert len(title) <= 50, f"Title too long ({len(title)}): {title}"
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    nb_out = copy.deepcopy(nb)
    assert len(nb_out["cells"]) == 45

    # Cell 42: Trick 1 (NEON17_LIB_SHIELD_TAU = 1.05, KEEP1=True)
    c42_src = "".join(nb_out["cells"][42]["source"])
    target = "NEON17_LIB_SHIELD_TAU = 0.80"
    repl = "NEON17_LIB_SHIELD_TAU = 1.05  # S54-T1 Trick 1: unlock R2-25 (KEEP1=True still locks R1!)"
    assert c42_src.count(target) == 1
    nb_out["cells"][42]["source"] = [ln + "\n" for ln in c42_src.replace(target, repl, 1).splitlines()]

    # Cell 43: Compressed clean wrapper
    c43_raw = build_cell43_r1(tag, self_only, tau_lib, min_top1, min_bm, max_cap_frac)
    z_payload = base64.b64encode(zlib.compress(c43_raw.encode("utf-8"), 9)).decode("ascii")
    c43_wrap = (
        f"# ===== {title} (BioNP 37->25 6-Judge + 3-Tricks R2-25 + Paradigm-Blocked R1, 0 LightGBM) =====\n"
        "import base64 as _s54b64, zlib as _s54z\n"
        f"_S54_T1_CELL43_Z = '{z_payload}'\n"
        f"exec(compile(_s54z.decompress(_s54b64.b64decode(_S54_T1_CELL43_Z)).decode('utf-8'), '{tag}.py', 'exec'), globals())\n"
    )
    nb_out["cells"][43]["source"] = [ln + "\n" for ln in c43_wrap.splitlines()]
    nb_out["cells"][43]["outputs"] = []
    nb_out["cells"][43]["execution_count"] = None

    out_dir = ROOT / "notebooks/submission" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / f"{slug}.ipynb"
    out_nb.write_text(json.dumps(nb_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    meta = json.loads(SRC_META.read_text(encoding="utf-8"))
    meta["id"] = f"intoxicatinglips/{slug}"
    meta["title"] = title
    meta["code_file"] = f"{slug}.ipynb"
    ds = [d for d in meta["dataset_sources"] if d != "intoxicatinglips/casmi26-s52g-confidence-tail-guard"]
    if "intoxicatinglips/casmi26-s37-v12v14-bundle" not in ds:
        ds.append("intoxicatinglips/casmi26-s37-v12v14-bundle")
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sz = out_nb.stat().st_size
    sha = hashlib.sha256(out_nb.read_bytes()).hexdigest()
    assert sz < 1048576, f"{slug} exceeds 1 MiB: {sz}"
    for ci in list(range(42)) + [44]:
        assert "".join(nb["cells"][ci]["source"]) == "".join(nb_out["cells"][ci]["source"]), f"Cell {ci} drifted!"
    print(f"[BUILD] {slug}: {sz:,} B ({sz/1024:.1f} KB < 1MiB PASS) | title='{title}' ({len(title)}c) | sha={sha[:12]}")


def main() -> None:
    write_variant(
        slug="casmi26-s54t1a-0532-3p-r1-3tricks",
        title="CASMI26 S54T1A 0532 3P R1 3Tricks",
        tag="s54_t1a_3p_r1",
        self_only=False,
        tau_lib=0.75,
        min_top1=2,
        min_bm=0.90,
        max_cap_frac=0.12,
    )
    write_variant(
        slug="casmi26-s54t1b-0532-self2p-r1-3tricks",
        title="CASMI26 S54T1B 0532 Self2P R1 3Tricks",
        tag="s54_t1b_self2p_r1",
        self_only=True,
        tau_lib=0.75,
        min_top1=2,
        min_bm=0.80,
        max_cap_frac=0.10,
    )


if __name__ == "__main__":
    main()
