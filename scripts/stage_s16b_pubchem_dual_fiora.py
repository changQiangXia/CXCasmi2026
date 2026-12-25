#!/usr/bin/env python3
"""Stage `S16b` (`intoxicatinglips/casmi26-s16b-v9-pubchem-dual-fiora`):
Socket 1 ONLY (Pre-Merge PubChem Top-100 Dual-FIORA `RawFI/0.15`, `w_fr=0.08, w_tm=0.08`)
on top of bit-exact `S15c` (`casmi26-s15c-v8-s2base-flare-fiora`, NO Socket 2 Cell 35b).

Codex Round-2 Locked Design (`documents/casmi26-codex-s16-signoff-20261206.md`):
  - Keeps ALL 59 `FROZEN_NB` cell indices (`0..58`) unchanged (zero effect on Outer Cell 19 P5_RUNNER).
  - Patches ONLY Frozen Cell 34 (`V17_PATCH` + `RUNNER` to collect `ext_75 = top75(raw_fz excluding top25(old_sc))`
    and populate `promotion_evidence` for ALL 100 candidates in `U`) and Frozen Cell 40 (calls
    `apply_wave9_pubchem_dual_fiora` right after `BASE` in Cell 39 and right before `ICE+GL` in Cell 41).
  - Re-packs Outer Cell 7 with updated `FROZEN_SHA256` and lzma+b85 wrapper SHA-256.
  - Leaves EVERY other Outer Cell (including Cell 37 `S15c` Wave-8!) 100.000% BIT-EXACT UNTOUCHED!
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_DIR = ROOT / "notebooks/submission/candidate-s15c-v8-s2base-flare-fiora"
DST_DIR = ROOT / "notebooks/submission/candidate-s16b-v9-pubchem-dual-fiora"


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((SRC_DIR / "casmi26-s15c-v8-s2base-flare-fiora.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Keep snapshots of every other outer cell to assert bit-exact preservation
    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]

    # 1. Decompress Outer Cell 7
    c7_src = orig_outer[7]
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_src)
    assert m_b85 is not None, "Could not locate b85 payload in Outer Cell 7"
    body7 = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")

    ns7: dict = {}
    exec(body7, ns7)
    orig_frozen_sha = ns7["FROZEN_SHA256"]
    orig_frozen_b64 = ns7["FROZEN_B64"]
    orig_frozen_bytes = base64.b64decode(orig_frozen_b64)
    assert hashlib.sha256(orig_frozen_bytes).hexdigest() == orig_frozen_sha

    frozen_nb = json.loads(orig_frozen_bytes.decode("utf-8"))
    assert len(frozen_nb["cells"]) == 59
    orig_frozen_cells = ["".join(c.get("source", [])) for c in frozen_nb["cells"]]

    # 2. Surgical Patch #1: Frozen Cell 34 (`V17_PATCH` + `RUNNER`)
    c34_src = orig_frozen_cells[34]
    c34_lines = c34_src.splitlines()
    ns34: dict = {}
    exec("\n".join(c34_lines[:4]), ns34)
    v17 = ns34["V17_PATCH"]
    runner = ns34["RUNNER"]

    v17_target = (
        "        if len(out) >= K:\n"
        "            break\n"
        "    diag['n_listed'] = len(out)\n"
        "    diag['promotion_evidence'] = promotion_evidence\n"
    )
    v17_repl = (
        "        if len(out) >= K:\n"
        "            break\n"
        "    ext_out, ext_s, ext_k = [], [], []\n"
        "    for j in np.argsort(-fz, kind='stable'):\n"
        "        k = key(j)\n"
        "        if k is None or k in seen:\n"
        "            continue\n"
        "        seen.add(k)\n"
        "        if k in _W['pool_keys']:\n"
        "            continue\n"
        "        ext_out.append(smis[idx[j]]); ext_s.append(float(sc[j])); ext_k.append(k)\n"
        "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]))\n"
        "        if len(ext_out) >= 75:\n"
        "            break\n"
        "    diag['ext_pc'] = ext_out\n"
        "    diag['ext_pc_fz'] = ext_s\n"
        "    diag['ext_pc_keys'] = ext_k\n"
        "    diag['n_listed'] = len(out)\n"
        "    diag['promotion_evidence'] = promotion_evidence\n"
    )
    assert v17.count(v17_target) == 1, f"V17_PATCH target count={v17.count(v17_target)}"
    v17_new = v17.replace(v17_target, v17_repl, 1)

    runner_target = (
        "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), "
        "top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    )
    runner_repl = (
        "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, "
        "ext_pc=d.get('ext_pc', []), ext_pc_fz=d.get('ext_pc_fz', []), ext_pc_keys=d.get('ext_pc_keys', []), "
        "fz_top=d.get('fz_top'), S=d.get('S'), "
        "top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    )
    assert runner.count(runner_target) == 1, f"RUNNER target count={runner.count(runner_target)}"
    runner_new = runner.replace(runner_target, runner_repl, 1)

    # Verify generated Python modules parse cleanly!
    ast.parse(ns34["CORE"] + v17_new)
    ast.parse(runner_new)

    # Rebuild Frozen Cell 34 cleanly replacing ONLY V17_PATCH and RUNNER lines
    assert c34_lines[0].startswith("V17_PATCH = ")
    assert c34_lines[3].startswith("RUNNER = ")
    c34_lines[0] = f"V17_PATCH = {v17_new!r}"
    c34_lines[3] = f"RUNNER = {runner_new!r}"
    c34_new = "\n".join(c34_lines) + ("\n" if c34_src.endswith("\n") else "")
    ast.parse(c34_new)
    frozen_nb["cells"][34]["source"] = [l + "\n" for l in c34_new.splitlines()]

    # 3. Surgical Patch #2: Frozen Cell 40 (Pre-ICE+GL Dual-FIORA PubChem Top-100 rerank!)
    c40_orig = orig_frozen_cells[40]
    c40_hook = """
# Wave-9 S16b (Socket 1 ONLY): Pre-Merge PubChem Top-100 Dual-FIORA Rerank (RawFI / 0.15, w=0.08/0.08)
# Runs AFTER Frozen Cell 39 (BASE computed -> skips Class-1 lib_max >= LIB_TAU) and BEFORE Frozen Cell 41 (ICE + GL).
import glob as _w9p_glob
import json as _w9p_json
import sys as _w9p_sys
import traceback as _w9p_tb
from pathlib import Path as _w9p_Path

_w9p_work = _w9p_Path('/kaggle/working')
_w9p_receipt_paths = [_w9p_work / '000-wave9-pubchem-receipt.json', _w9p_Path('000-wave9-pubchem-receipt.json')]
_w9p_is_rerun = bool(globals().get('IS_RERUN', False))
try:
    _w9p_code_cands = [
        _w9p_Path('/kaggle/input/casmi26-wave5-code'),
        _w9p_Path('/kaggle/input/datasets/intoxicatinglips/casmi26-wave5-code'),
    ]
    _w9p_code = next((p for p in _w9p_code_cands if (p / 'wave9_pubchem_dual_fiora.py').is_file()), None)
    if _w9p_code is None:
        _hits = sorted(_w9p_glob.glob('/kaggle/input/**/wave9_pubchem_dual_fiora.py', recursive=True))
        if _hits:
            _w9p_code = _w9p_Path(_hits[0]).parent
    if _w9p_code is None:
        raise FileNotFoundError('Could not locate casmi26-wave5-code with wave9_pubchem_dual_fiora.py!')
    if str(_w9p_code) not in _w9p_sys.path:
        _w9p_sys.path.insert(0, str(_w9p_code))

    from wave9_pubchem_dual_fiora import EXPECTED_COLD_SEED42_SHA256, apply_wave9_pubchem_dual_fiora

    # In live hidden rerun (`IS_RERUN=True`), skip Class-1 `lib_max >= LIB_TAU` (0.90) with 0 wasted compute.
    # In commit smoke (`IS_RERUN=False`), all 12 visible dummy molecules have `lib_max == 1.0`, so pass `lib_tau=1e9`
    # to exercise 100% of the live Dual-FIORA Top-100 + ICE+GL + promotion_evidence path on Kaggle T4 Python 3.13!
    _w9p_eff_lib_tau = float(globals().get('LIB_TAU', 0.90)) if _w9p_is_rerun else 1e9
    _w9p_receipt = apply_wave9_pubchem_dual_fiora(
        PC,
        BASE,
        te,
        lib_tau=_w9p_eff_lib_tau,
        w_fr=0.08,
        w_tm=0.08,
        raw_scale=0.15,
        top_k=25,
        min_valid_cands=5,
        work_dir=_w9p_work,
        nb_t0=globals().get('T0'),
        fiora_batch_size=128,
        fiora_num_workers=1,
        strip_ext_fields=True,
    )
    # Persist updated pc_lists.json cleanly so any downstream reader sees the exact updated PC
    _w9p_pc_tmp = _w9p_work / 'pc_lists.wave9.tmp.json'
    _w9p_pc_tmp.write_text(_w9p_json.dumps(PC), encoding='utf-8')
    _w9p_pc_tmp.replace(_w9p_work / 'pc_lists.json')

    _w9p_txt = _w9p_json.dumps(_w9p_receipt, indent=2, sort_keys=True)
    for _rp in _w9p_receipt_paths:
        _rp.write_text(_w9p_txt, encoding='utf-8')
    print('[Wave-9 S16b PubChem-Top100-DualFIORA]', _w9p_json.dumps(_w9p_receipt), flush=True)

    if not _w9p_is_rerun:
        assert _w9p_receipt.get('status') == 'applied', f'Unexpected Wave-9 S16b status: {_w9p_receipt}'
        assert _w9p_receipt.get('fiora_status') == 'ok', f'FIORA not ok: {_w9p_receipt}'
        assert _w9p_receipt.get('cold_ckpt_sha256') == EXPECTED_COLD_SEED42_SHA256, 'Cold-Decoy SHA256 mismatch!'
        assert int(_w9p_receipt.get('n_errors', -1)) == 0, f'Wave-9 S16b errors: {_w9p_receipt}'
        assert int(_w9p_receipt.get('n_eligible_nonlib', 0)) >= 1, f'No eligible nonlib mols: {_w9p_receipt}'
        assert int(_w9p_receipt.get('n_changed_top25', 0)) >= 1, f'Expected Top-25 PubChem changes: {_w9p_receipt}'
except Exception as _w9p_exc:
    for _p in (PC.values() if isinstance(globals().get('PC'), dict) else ()):
        if isinstance(_p, dict):
            for _ek in ('ext_pc', 'ext_pc_fz', 'ext_pc_keys'):
                _p.pop(_ek, None)
    _w9p_err = {
        'status': 'preserved_original_pc_after_error',
        'mode': 'wave9_s16b_pubchem_dual_fiora',
        'error': f'{type(_w9p_exc).__name__}: {_w9p_exc}',
        'traceback': _w9p_tb.format_exc()[-2000:],
    }
    _w9p_txt = _w9p_json.dumps(_w9p_err, indent=2, sort_keys=True)
    for _rp in _w9p_receipt_paths:
        _rp.write_text(_w9p_txt, encoding='utf-8')
    print('[Wave-9 S16b ERROR]', _w9p_json.dumps(_w9p_err), flush=True)
    if not _w9p_is_rerun:
        raise
"""
    c40_new = c40_orig.rstrip() + "\n" + c40_hook.lstrip()
    ast.parse(c40_new)
    frozen_nb["cells"][40]["source"] = [l + "\n" for l in c40_new.splitlines()]

    # Verify ALL other 57 frozen cells are 100.000% BIT-EXACT UNTOUCHED!
    assert len(frozen_nb["cells"]) == 59
    for idx in range(59):
        if idx in (34, 40):
            continue
        assert "".join(frozen_nb["cells"][idx].get("source", [])) == orig_frozen_cells[idx], f"Frozen cell {idx} mutated!"

    # 4. Re-encode FROZEN_NB -> FROZEN_B64 & FROZEN_SHA256 inside Outer Cell 7
    new_frozen_bytes = json.dumps(frozen_nb, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    old_sha_line = f"FROZEN_SHA256 = '{orig_frozen_sha}'"
    old_b64_line = f"FROZEN_B64 = '{orig_frozen_b64}'"
    assert body7.count(old_sha_line) == 1
    assert body7.count(old_b64_line) == 1
    body7_new = body7.replace(old_sha_line, f"FROZEN_SHA256 = '{new_frozen_sha}'", 1)
    body7_new = body7_new.replace(old_b64_line, f"FROZEN_B64 = '{new_frozen_b64}'", 1)

    body7_bytes = body7_new.encode("utf-8")
    body7_sha = hashlib.sha256(body7_bytes).hexdigest()
    body7_b85 = base64.b85encode(lzma.compress(body7_bytes)).decode("ascii")

    c7_new = (
        "# Upstream V66AG code cell 5, stored losslessly to fit the source-size limit.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{body7_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{body7_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_5', 'exec'), globals())\n"
    )
    # Round-trip execute Outer Cell 7 in isolated namespace to verify integrity!
    verify_ns: dict = {}
    exec(compile(c7_new, "verify_c7", "exec"), verify_ns)
    assert verify_ns["FROZEN_SHA256"] == new_frozen_sha
    vb = base64.b64decode(verify_ns["FROZEN_B64"])
    assert hashlib.sha256(vb).hexdigest() == new_frozen_sha
    vnb = json.loads(vb.decode("utf-8"))
    assert len(vnb["cells"]) == 59
    for idx in (34, 40):
        compile("".join(vnb["cells"][idx]["source"]), f"frozen_cell_{idx}", "exec")

    nb["cells"][7]["source"] = [l + "\n" for l in c7_new.splitlines()]

    # Verify ALL other 38 outer cells are 100.000% BIT-EXACT UNTOUCHED!
    assert len(nb["cells"]) == 39
    for idx in range(39):
        if idx == 7:
            continue
        assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"

    out_nb = DST_DIR / "casmi26-s16b-v9-pubchem-dual-fiora.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta["id"] = "intoxicatinglips/casmi26-s16b-v9-pubchem-dual-fiora"
    meta["title"] = "CASMI26 S16b v9 PubChem Dual FIORA"
    meta["code_file"] = "casmi26-s16b-v9-pubchem-dual-fiora.ipynb"
    assert len(meta["dataset_sources"]) == 20
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"STAGED S16b OK: {out_nb} ({out_nb.stat().st_size} bytes, {len(nb['cells'])} outer cells, 59 frozen cells, 20 datasets)")
    print(f"  FROZEN_SHA256: {orig_frozen_sha[:16]} -> {new_frozen_sha[:16]}")
    print(f"  Outer Cell 37 (S15c Wave-8) untouched sha256: {hashlib.sha256(orig_outer[37].encode()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
