#!/usr/bin/env python3
"""Assemble Slot 5 (`S54-T2`: Exact 0.532 + 8-Judge BioNP 37->25 + S55-DreaMS-FT + S56-v2 + 4-Paradigm R1 Consensus).

Reads pinned checkpoint filenames & SHA-256s directly from
`datasets/casmi26-s55s56-breakthrough-bundle/manifest_sha256.json` (works seamlessly for both
tonight's 1-seed S56-v2 Full + S55 breakthrough and tomorrow's 2-seed Full-Train final!).
"""
from __future__ import annotations

import argparse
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
BUNDLE_DIR = ROOT / "datasets/casmi26-s55s56-breakthrough-bundle"

import sys
sys.path.insert(0, str(ROOT))
from scripts.build_s54_t0b_keep1_3tricks_nb import CELL43_CODE as BASE_T0B_CELL43


def build_cell43_t2(
    tag: str,
    s55_specs: list[tuple[str, str]],
    s56_specs: list[tuple[str, str]],
    self3_only: bool = False,
    tau_lib: float = 0.75,
    min_top1: int = 2,
    min_bm: float = 0.90,
    max_cap_frac: float = 0.12,
) -> str:
    code = BASE_T0B_CELL43
    code = code.replace(
        "S54_T0B_TAG = 's54_t0b_exact0532_keep1_3tricks_bionp37'",
        (
            f"S54_T0B_TAG = '{tag}'\n"
            f"S54_T2_S55_SPECS = {s55_specs!r}\n"
            f"S54_T2_S56_SPECS = {s56_specs!r}\n"
            f"S54_R1_SELF3_ONLY = {bool(self3_only)}\n"
            f"S54_R1_TAU_LIB = {float(tau_lib)}\n"
            f"S54_R1_MIN_TOP1 = {int(min_top1)}\n"
            f"S54_R1_MIN_BM = {float(min_bm)}\n"
            f"S54_R1_VETO_THR = 0.80\n"
            f"S54_R1_MAX_CAP_FRAC = {float(max_cap_frac)}"
        ),
        1,
    )
    code = code.replace(
        "S54_T0B_JUDGES = [\n    ('ice', 1.00), ('gl', 0.70), ('v12', 1.15), ('v14', 1.25), ('s38', 0.55), ('s39', 0.65),\n]",
        "S54_T0B_JUDGES = [\n    ('ice', 1.00), ('gl', 0.70), ('v12', 1.15), ('v14', 1.25), ('s56', 0.55), ('s55', 0.90), ('s38', 0.40), ('s39', 0.40),\n]",
        1,
    )

    s55_s56_helpers = r"""
def _tb_score_s55_s56(pool37, test_df, s39_dir, s55s56_dir, dev, bgt_s55, bgt_s56):
    if str(s55s56_dir) not in _tbsys.path:
        _tbsys.path.insert(0, str(s55s56_dir))
    from s55s56_pkg.s55_s56_infer import score_s55_kaggle, score_s56v2_kaggle
    s55_ckpts = [(s55s56_dir / rel, sha) for rel, sha in S54_T2_S55_SPECS]
    s56_ckpts = [(s55s56_dir / rel, sha) for rel, sha in S54_T2_S56_SPECS]
    s55_map, st55 = score_s55_kaggle(pool37, test_df, s55_ckpts, device=str(dev), budget_s=bgt_s55)
    dreams_fp16 = s39_dir / 'models' / 'dreams_backbone_fp16.pt'
    s56_map, st56 = score_s56v2_kaggle(pool37, test_df, dreams_fp16, s56_ckpts, device=str(dev), budget_s=bgt_s56)
    return s55_map, s56_map, dict(s55=st55, s56=st56)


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


def _tb_eval_r1_4paradigm(cs, lm, jmaps, mid, cnt):
    n = len(cs)
    if lm >= S54_R1_TAU_LIB or n < 2:
        return None
    req_j = min(4, int(cnt.max())) if len(cnt) else 1

    def _blk(pairs):
        bn = _tbnp.zeros(n, dtype=_tbnp.float64)
        bd = _tbnp.zeros(n, dtype=_tbnp.float64)
        for jn, w in pairs:
            jd = jmaps[jn].get(mid) or {}
            v = _tbnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _tbnp.nan for s in cs], dtype=_tbnp.float64)
            z = _tb_mad_z(v)
            ok = _tbnp.isfinite(z)
            bn[ok] += w * z[ok]; bd[ok] += w
        if int((bd > 0).sum()) < 2:
            return None
        return _tbnp.where(bd > 0, bn / _tbnp.maximum(bd, 1e-8), _tbnp.nan)

    b1_ig = _blk([('ice', 1.0), ('gl', 0.7)])
    b2_fwd = _blk([('v12', 1.0), ('v14', 1.1)])
    b3_xat = _blk([('s56', 1.0)])
    b4_bi = _blk([('s55', 1.2), ('s38', 0.5), ('s39', 0.5)])

    blks = [b for b in ((b2_fwd, b3_xat, b4_bi) if S54_R1_SELF3_ONLY else (b1_ig, b2_fwd, b3_xat, b4_bi)) if b is not None]
    if len(blks) < 2:
        return None
    mb = _tbnp.nanmean(_tbnp.vstack(blks), axis=0)
    if not _tbnp.any(_tbnp.isfinite(mb)):
        return None
    top = int(_tbnp.nanargmax(mb))
    if top == 0 or int(cnt[top]) < req_j:
        return None
    t1c = sum(1 for bs in blks if _tbnp.isfinite(bs[top]) and int(_tbnp.nanargmax(bs)) == top)
    margs = [float(bs[top] - bs[0]) for bs in blks if _tbnp.isfinite(bs[top]) and _tbnp.isfinite(bs[0])]
    if len(margs) < 2:
        return None
    bm = float(_tbnp.median(margs))
    mm = float(min(margs))
    no_veto = all((float(bs[0] - bs[top]) < S54_R1_VETO_THR) for bs in blks if _tbnp.isfinite(bs[top]) and _tbnp.isfinite(bs[0]))
    if S54_R1_SELF3_ONLY and b1_ig is not None and _tbnp.isfinite(b1_ig[top]) and _tbnp.isfinite(b1_ig[0]):
        if float(b1_ig[0] - b1_ig[top]) >= 1.20:
            no_veto = False
    if t1c >= S54_R1_MIN_TOP1 and bm >= S54_R1_MIN_BM and mm > 0.15 and no_veto:
        return (top, bm, t1c, mm)
    return None
"""
    anchor_fn = "def _tb_rerank_keep1_3tricks(cs, n_base, lm, jmaps, mid):"
    assert anchor_fn in code
    code = code.replace(anchor_fn, s55_s56_helpers + "\n\n" + anchor_fn, 1)

    code = code.replace("req_j = min(3, int(cnt.max()))", "req_j = min(4, int(cnt.max()))", 1)
    code = code.replace(
        "    if n <= 1:\n        return list(cs), False, 0",
        "    if n <= 1:\n        return _tbnp.zeros(n, dtype=_tbnp.float64), _tbnp.zeros(n, dtype=_tbnp.int32)",
        1,
    )
    code = code.replace(
        "    if not _tbnp.any(den > 0):\n        return list(cs[:25]), False, 0",
        "    if not _tbnp.any(den > 0):\n        return None, cnt",
        1,
    )
    code = code.replace(
        "    rest = _tbnp.arange(1, n, dtype=_tbnp.int64)\n    rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]\n    final = [cs[0]] + [cs[int(i)] for i in rest_ord[:24]]\n    n_nov_in = sum(1 for i in rest_ord[:24] if int(i) >= n_base)\n    return final, (final != cs[:n_base]), n_nov_in",
        "    return sc, cnt",
        1,
    )

    old_end = """    left_s2 = (deadline - _tbt.time()) if rerun else 3600.0
    ice_map, gl_map, st_ig = _tb_score_ice_gl_incremental(
        pool37, test_df, g, work, str(dev), bgt_each=min(600.0, max(30.0, left_s2 * 0.35)),
    )
    audit['ice_gl'] = st_ig

    jmaps = dict(ice=ice_map, gl=gl_map, v12=v12_map, v14=v14_map, s38=s38_map, s39=s39_map)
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

    new_end = """    s55s56_dir = _tb_find_dir('S55S56_BUNDLE_DIR', 's55s56_pkg/s55_s56_infer.py', ['casmi26-s55s56-breakthrough-bundle'])
    left_s15 = (deadline - _tbt.time()) if rerun else 3600.0
    s55_map, s56_map, st_5556 = _tb_score_s55_s56(
        pool37, test_df, s39_dir, s55s56_dir, dev,
        bgt_s55=min(360.0, max(60.0, left_s15 * 0.15)),
        bgt_s56=min(480.0, max(60.0, left_s15 * 0.25)),
    )
    audit['s55s56'] = st_5556

    left_s2 = (deadline - _tbt.time()) if rerun else 3600.0
    ice_map, gl_map, st_ig = _tb_score_ice_gl_incremental(
        pool37, test_df, g, work, str(dev), bgt_each=min(600.0, max(30.0, left_s2 * 0.35)),
    )
    audit['ice_gl'] = st_ig

    jmaps = dict(ice=ice_map, gl=gl_map, v12=v12_map, v14=v14_map, s56=s56_map, s55=s55_map, s38=s38_map, s39=s39_map)
    mids_list = sub['molecule_id'].astype(str).tolist()
    orig_strs = sub['smiles'].tolist()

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
            prop = _tb_eval_r1_4paradigm(cs, lm, jmaps, mid, cnt)
            if prop is not None:
                top_i, bm, t1c, mm = prop
                r1_props.append((bm, mm, mid, top_i, t1c))
        except Exception:
            n_err += 1

    max_r1_swaps = max(1, int(_tbm.floor(len(mids_list) * S54_R1_MAX_CAP_FRAC)))
    r1_props.sort(key=lambda x: (-x[0], -x[1]))
    approved_r1 = {mid: (top_i, bm, t1c) for bm, mm, mid, top_i, t1c in r1_props[:max_r1_swaps]}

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
                assert lm < S54_R1_TAU_LIB
                r1_sw += 1
                if r1_idx >= len(orig): r1_nov_sw += 1
            rest = _tbnp.array([i for i in range(len(cs)) if i != r1_idx], dtype=_tbnp.int64)
            rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]
            final = [cs[r1_idx]] + [cs[int(i)] for i in rest_ord[:24]]
            assert len(final) <= 25 and len(set(final)) == len(final) and all(s and ';' not in s for s in final)
            if lm >= S54_R1_TAU_LIB:
                assert final[0] == orig[0]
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
    assert r1_sw <= max_r1_swaps
    for mid, a, b in zip(mids_list, orig_strs, out_df['smiles']):
        if float(lm_map.get(mid, 0.0)) >= S54_R1_TAU_LIB:
            assert a.split(';')[0] == b.split(';')[0]
    audit.update(
        r1_moved=r1_sw, r1_novel_swaps=r1_nov_sw, r1_proposed=len(r1_props), r1_cap=max_r1_swaps,
        n_changed=n_chg, n_hi_lib_changed=n_hi_lib_chg, n_short_filled=n_short_filled,
        n_novel_in_top25=n_nov_admitted, n_mol_errors=n_err, elapsed_s=round(_tbt.time() - t0, 1),
    )
    if not rerun:
        assert st_ret['n_s38_scored'] >= 1 and st_ret['n_s39_scored'] >= 1 and st_ret['n_novel_total'] >= 1
        assert st_v['n_v12_scored'] >= 1 and st_v['n_v14_scored'] >= 1
        assert st_5556['s55']['n_s55_scored'] >= 1 and st_5556['s56']['n_s56_scored'] >= 1, f'S55/S56 fail: {audit}'
        assert n_err == 0"""

    assert old_end in code, "Could not match old_end!"
    code = code.replace(old_end, new_end, 1)
    code = code.replace("s54t0b_overlay_audit.json", f"{tag}_audit.json")
    code = code.replace("submission_pre_s54t0b.csv", f"submission_pre_{tag}.csv")
    code = code.replace("[S54-T0B]", f"[{tag}]")
    return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="casmi26-s54t2-0532-8m-s55s56-4pr1")
    ap.add_argument("--title", default="CASMI26 S54T2 0532 8M S55S56 4PR1")
    ap.add_argument("--tag", default="s54_t2_8m_4pr1")
    ap.add_argument("--self3-only", action="store_true")
    ap.add_argument("--max-cap", type=float, default=0.12)
    args = ap.parse_args()

    assert len(args.title) <= 50
    mf = json.loads((BUNDLE_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    s55_specs = [(r["file"], r["sha256"]) for r in mf["s55"]]
    s56_specs = [(r["file"], r["sha256"]) for r in mf["s56"]]
    assert s55_specs and s56_specs

    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    nb_out = copy.deepcopy(nb)
    c42_src = "".join(nb_out["cells"][42]["source"])
    nb_out["cells"][42]["source"] = [
        ln + "\n" for ln in c42_src.replace(
            "NEON17_LIB_SHIELD_TAU = 0.80",
            "NEON17_LIB_SHIELD_TAU = 1.05  # S54-T2 Trick 1: unlock R2-25 (KEEP1=True locks R1!)",
            1,
        ).splitlines()
    ]

    c43_raw = build_cell43_t2(args.tag, s55_specs, s56_specs, self3_only=args.self3_only, max_cap_frac=args.max_cap)
    z_payload = base64.b64encode(zlib.compress(c43_raw.encode("utf-8"), 9)).decode("ascii")
    c43_wrap = (
        f"# ===== {args.title} (BioNP 37->25 8-Judge + S55-DreaMS-FT + S56-v2 + 4-Paradigm R1, 0 LightGBM) =====\n"
        "import base64 as _s54b64, zlib as _s54z\n"
        f"_S54_T2_CELL43_Z = '{z_payload}'\n"
        f"exec(compile(_s54z.decompress(_s54b64.b64decode(_S54_T2_CELL43_Z)).decode('utf-8'), '{args.tag}.py', 'exec'), globals())\n"
    )
    nb_out["cells"][43]["source"] = [ln + "\n" for ln in c43_wrap.splitlines()]
    nb_out["cells"][43]["outputs"] = []
    nb_out["cells"][43]["execution_count"] = None

    out_dir = ROOT / "notebooks/submission" / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / f"{args.slug}.ipynb"
    out_nb.write_text(json.dumps(nb_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    meta = json.loads(SRC_META.read_text(encoding="utf-8"))
    meta["id"] = f"intoxicatinglips/{args.slug}"
    meta["title"] = args.title
    meta["code_file"] = f"{args.slug}.ipynb"
    ds = [d for d in meta["dataset_sources"] if d != "intoxicatinglips/casmi26-s52g-confidence-tail-guard"]
    for add_ds in ("intoxicatinglips/casmi26-s37-v12v14-bundle", "intoxicatinglips/casmi26-s55s56-breakthrough-bundle"):
        if add_ds not in ds:
            ds.append(add_ds)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sz = out_nb.stat().st_size
    sha = hashlib.sha256(out_nb.read_bytes()).hexdigest()
    assert sz < 1048576, f"Exceeds 1 MiB: {sz}"
    for ci in list(range(42)) + [44]:
        assert "".join(nb["cells"][ci]["source"]) == "".join(nb_out["cells"][ci]["source"])
    print(f"[BUILD] {args.slug}: {sz:,} B ({sz/1024:.1f} KB < 1MiB PASS) | sha={sha[:12]} | s55={len(s55_specs)} s56={len(s56_specs)}")


if __name__ == "__main__":
    main()
