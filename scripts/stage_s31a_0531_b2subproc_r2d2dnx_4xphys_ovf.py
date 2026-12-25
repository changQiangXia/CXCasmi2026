#!/usr/bin/env python3
"""Stage `S31a` (`intoxicatinglips/casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf`):
Codex Round-2 Approved Next Stronger Candidate on top of verified GREEN `S30a`!

Architecture (100% 3-World Zero-Leakage Validated + Codex Round-2 Binding Sign-Off):
  0. `2xS31` KILLED: zero S31 checkpoints mounted, zero S31 code, `n_s31_models == 0` asserted.
  1. `Frozen[34]` (`B2_Subproc`, zero CUDA before `spawn Pool(4)`):
       - `pc_runner_cpu.py`: 100% BYTE-IDENTICAL to verified GREEN `S30a` (`36.9 MB` RSS, `1 thread`,
         `'torch' not in sys.modules`, `mp.get_context('spawn').Pool(4)`).
       - `pc_logits_gpu.py`: adds atomic `allow_pickle=False` versioned `/kaggle/working/pc_d2_logits.npz`
         (`schema_version="s31a_d2_logits_v1"`, `molecule_ids`, `z_d2` float32, `d2_model_sha256`, `fp_bits_sha256`)
         aligned 1:1 with `/kaggle/working/pc_d2_emb.npz`, then EXITS completely before CPU spawn!
  2. `Frozen[40]` (`DreamsNX` 2-seed VM): 100% identical to verified GREEN `S30a`.
  3. `Outer[37]` (`e160` + `A1` + FREE `R2(D2+DNX, w=0.30)`):
       - Strictly `PinR1` (`assert _reord[0] == _top25[0]`) and strictly ICE-blind + `lib < 0.825` (`_use_lin`).
       - Loads `pc_d2_logits.npz` (`allow_pickle=False`, verifies schema/model SHA/fp_bits SHA/emb alignment) +
         `pc_d2_emb.npz` + SHA-256-verified 2-seed `DreamsNX` adapters.
       - Enforces Codex coverage & dispersion guard: `common = top25 ∩ d2 ∩ dnx` with `len(common) >= 5`,
         nonzero std on both models, standardized on exact `common` support, combined `0.5*(z_d2+z_dnx)` re-standardized
         on `common`, weight `0.30` (`lams = [x*0.70] + [0.30]`), NEVER imputing missing candidates to 0.
       - Exercises live 12/12 smoke dry-run scoring (`n_d2_scored==12, n_dnx_scored==12, 0 NaN`) and writes
         `/kaggle/working/000-e160-s31a-d2dnx-receipt.json`.
  4. `Outer[41]` (`C2a4`): 100% untouched stock `sanpier 0.531` `C2a4`.
  5. `Outer[42]` (`4xXPhys D6_MeanZ + 4PX_Ovf`):
       - Loads 4 SHA-256-verified forward-physics checkpoints (`2xS20-Fwd384` + `2xS22-NP384`, `n_s31_models==0`).
       - One shared RDKit graph parse + per-molecule microbatched GPU forward pass (`K <= 25`, `<1.5 GB` VRAM).
       - Explicit sticky stage tracking (`c2_touched` from `c2a_real_audit.json` + `submission_pre_c2probe.csv`,
         `d6_touched` sticky after Stage A) — NEVER stale `_top25_by_mid` comparison!
       - Stage A (`D6 4xXPhys_MeanZ`): `lib<0.825`, same-formula `top_k=10`, `all(dr>0 & dz>0.5)`,
         `mean(raw)>=0.40`, `mean(dr)>=0.06`, `mean(dz)>=1.50`, `4P 4/4 > lead`, distinct ik14.
       - Stage B (`4PX_Ovf`, Codex binding `x_mode="mean"`): ONLY if `(not c2_touched) and (not d6_touched)`,
         strictly ICE-blind (`not has_ice and not has_gl`), `lib<0.825`, same-formula `top_k=10`,
         `all(dz4 > 0.0) and mean(dz4) >= 0.80` AND `all(dz_x > 0.0) and mean(dz_x) > 0.80`, distinct ik14.
       - Writes `/kaggle/working/000-s31a-4xphys-d6-ovf-receipt.json` with all Codex smoke assertions.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import sys
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.stage_s29_0531_pair1 import patch_outer_cell_37_a1_ice_blind
from scripts.stage_s30a_0531_b2subproc_d6_a1 import (
    CV50_SLATES,
    EXPECTED_CV50_SLATES_SHA,
    EXPECTED_D2_SHA,
    EXPECTED_DNX1337_SHA,
    EXPECTED_DNX42_SHA,
    PC_LOGITS_GPU_SCRIPT as S30A_PC_LOGITS_GPU_SCRIPT,
    PC_RUNNER_CPU_SCRIPT as S30A_PC_RUNNER_CPU_SCRIPT,
    S28B_NB,
    S29B_META,
    SRC_0531_NB,
)

DST_DIR = ROOT / "notebooks/submission/candidate-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf"
DST_NB_NAME = "casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf.ipynb"
KERNEL_ID = "intoxicatinglips/casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf"
KERNEL_TITLE = "CASMI26 S31a 0531 B2Sub R2D2DNX 4xXPhys Ovf"

NEW_S22_DATASET = "intoxicatinglips/casmi26-s22-xphys-np"
EXPECTED_S20_S2_SHA = "dd2c3bec1de02ce91defe67a883668470043f093335283f02079f933c6a8f845"
EXPECTED_S20_S3_SHA = "406ac7116ab17a6a5dce6ab6568335407f39eb39a698099406a882568a95f3a9"
EXPECTED_S22_S1_SHA = "c5780fbd4e71e6e5aa13d683b47bb21eb7875d824fe8baf4762e04b4a467e0f7"
EXPECTED_S22_S2_SHA = "2f411e17bef554e7d366c13917d407c9c6276b6977972b363d3958fa740b3a81"


def build_s31a_pc_logits_gpu_script() -> str:
    """Extend verified S30a `pc_logits_gpu.py` to ALSO save atomic `allow_pickle=False` `pc_d2_logits.npz`."""
    s = S30A_PC_LOGITS_GPU_SCRIPT
    # 1) Add hashlib import & optional OUT_D2_LOGITS arg (backwards-compatible with 7/8 args + env override!)
    old_imp = "import glob\nimport json\n"
    new_imp = "import glob\nimport hashlib\nimport json\n"
    assert s.count(old_imp) == 1
    s = s.replace(old_imp, new_imp, 1)

    old_argv = "    V3CODE, V3MOD, POOL_DIR, TEST, OUT_LOGITS, OUT_EMB, OUT_REC = sys.argv[1:8]\n    MAXM = int(sys.argv[8]) if len(sys.argv) > 8 else 0\n"
    new_argv = (
        "    V3CODE, V3MOD, POOL_DIR, TEST, OUT_LOGITS, OUT_EMB, OUT_REC = sys.argv[1:8]\n"
        "    MAXM = int(sys.argv[8]) if len(sys.argv) > 8 else 0\n"
        "    OUT_D2_LOGITS = os.environ.get('S31A_OUT_D2_LOGITS', str(Path(OUT_EMB).with_name('pc_d2_logits.npz')))\n"
    )
    assert s.count(old_argv) == 1
    s = s.replace(old_argv, new_argv, 1)

    # 2) Compute exact fp_bits_sha256 once
    old_bits = "    bits = np.load(os.path.join(POOL_DIR, \"fp_bits.npy\"))\n    nbits = len(bits)\n"
    new_bits = (
        "    _fp_bits_path = Path(POOL_DIR) / 'fp_bits.npy'\n"
        "    bits = np.load(str(_fp_bits_path))\n"
        "    nbits = len(bits)\n"
        "    fp_bits_sha256 = hashlib.sha256(_fp_bits_path.read_bytes()).hexdigest()\n"
    )
    assert s.count(old_bits) == 1
    s = s.replace(old_bits, new_bits, 1)

    # 3) Save atomic allow_pickle=False versioned pc_d2_logits.npz right after emb_d2 save!
    old_emb_save = (
        "        # Save embeddings atomically\n"
        "        emb_out = Path(OUT_EMB)\n"
        "        emb_tmp = emb_out.with_name(emb_out.name + \".tmp.npz\")\n"
        "        em = save_emb_npz(emb_d2, emb_tmp)\n"
        "        os.replace(emb_tmp, emb_out)\n"
        "        em[\"path\"] = str(emb_out)\n"
    )
    new_emb_save = (
        "        # Save embeddings atomically\n"
        "        emb_out = Path(OUT_EMB)\n"
        "        emb_tmp = emb_out.with_name(emb_out.name + '.tmp.npz')\n"
        "        em = save_emb_npz(emb_d2, emb_tmp)\n"
        "        os.replace(emb_tmp, emb_out)\n"
        "        em['path'] = str(emb_out)\n"
        "\n"
        "        # Save S31a versioned allow_pickle=False pc_d2_logits.npz aligned 1:1 with emb_d2!\n"
        "        _d2_mids = sorted(emb_d2.keys())\n"
        "        assert len(_d2_mids) == len(set(_d2_mids)), 'Duplicate molecule_ids in d2 cache!'\n"
        "        assert all(m in z_d2 for m in _d2_mids), 'z_d2/emb_d2 molecule_id mismatch!'\n"
        "        _d2_mat = (\n"
        "            np.stack([z_d2[m].astype(np.float32) for m in _d2_mids], axis=0)\n"
        "            if _d2_mids else np.zeros((0, nbits), dtype=np.float32)\n"
        "        )\n"
        "        assert _d2_mat.shape == (len(_d2_mids), nbits) and np.all(np.isfinite(_d2_mat))\n"
        "        _max_mlen = max((len(m) for m in _d2_mids), default=1)\n"
        "        _d2_logits_out = Path(OUT_D2_LOGITS)\n"
        "        _atomic_savez(\n"
        "            _d2_logits_out,\n"
        "            compressed=False,\n"
        "            schema_version=np.array('s31a_d2_logits_v1', dtype='U32'),\n"
        "            molecule_ids=np.array(_d2_mids, dtype=f'U{max(64, _max_mlen)}'),\n"
        "            z_d2=_d2_mat,\n"
        "            d2_model_sha256=np.array(str(d2m.get('d2_sha256', '')), dtype='U64'),\n"
        "            fp_bits_sha256=np.array(fp_bits_sha256, dtype='U64'),\n"
        "        )\n"
        "        d2_rec['d2_logits_cache'] = {\n"
        "            'path': str(_d2_logits_out),\n"
        "            'schema_version': 's31a_d2_logits_v1',\n"
        "            'n_mols': len(_d2_mids),\n"
        "            'nbits': int(nbits),\n"
        "            'd2_model_sha256': str(d2m.get('d2_sha256', '')),\n"
        "            'fp_bits_sha256': fp_bits_sha256,\n"
        "            'bytes': int(_d2_logits_out.stat().st_size),\n"
        "        }\n"
    )
    assert s.count(old_emb_save) == 1, "Could not locate emb_out block in pc_logits_gpu.py!"
    s = s.replace(old_emb_save, new_emb_save, 1)
    ast.parse(s)
    return s


def patch_outer_cell_7_s31a_b2subproc(c7_0531_src: str) -> str:
    """Patch Outer Cell 7 from sanpier 0.531 with S31a 2-subproc Frozen[34] (+ pc_d2_logits.npz) & Frozen[40] DreamsNX."""
    m = re.search(r"b85decode\('([^']+)'\)", c7_0531_src)
    assert m is not None
    body7 = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8")

    m_sha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", body7)
    m_b64 = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body7)
    assert m_sha is not None and m_b64 is not None
    orig_frozen_sha = m_sha.group(1)
    orig_frozen_b64 = m_b64.group(1)

    frozen_bytes = base64.b64decode(orig_frozen_b64)
    assert hashlib.sha256(frozen_bytes).hexdigest() == orig_frozen_sha
    fnb = json.loads(frozen_bytes.decode("utf-8"))
    assert len(fnb["cells"]) == 59
    orig_fcells = ["".join(c.get("source", [])) for c in fnb["cells"]]

    # --- 1. Patch Frozen Cell 34 ---
    c34_orig = orig_fcells[34]
    c34_lines = c34_orig.splitlines()
    ns34: dict = {}
    exec(compile("\n".join(c34_lines[:4]), "c34_s31a_extract", "exec"), ns34)
    v17 = ns34["V17_PATCH"]
    core = ns34["CORE"]
    runner_stock = ns34["RUNNER"]

    v17_old = "    pc_out = pc[:25]\n    diag = {'n_raw': len(raw), 'n_mass': len(mass_ok), 'n_cand': len(cands), 'best_pool_fz': best_pool_fz, 'pc_fz': [float(s) for s, _, _ in pc_out], 'pc_keys': [k for _, k, _ in pc_out], 'S': len(pc), 'fz_top': float(pc[0][0]) if pc else None, 'top_pop': float(pc[0][2]) if pc else None}\n"
    v17_new = (
        "    pc_out = pc[:25]\n"
        "    ext_out = pc[25:100]\n"
        "    diag = {'n_raw': len(raw), 'n_mass': len(mass_ok), 'n_cand': len(cands), 'best_pool_fz': best_pool_fz, 'pc_fz': [float(s) for s, _, _ in pc_out], 'pc_keys': [k for _, k, _ in pc_out], 'ext_pc': [s for _, _, _, s in ext_out], 'ext_pc_fz': [float(s) for s, _, _, _ in ext_out], 'ext_pc_keys': [k for _, k, _, _ in ext_out], 'S': len(pc), 'fz_top': float(pc[0][0]) if pc else None, 'top_pop': float(pc[0][2]) if pc else None}\n"
    )
    # Wait: match exact S30a v17 patch! Let's inspect exact S30a lines 470-505 dynamically by checking `v17`!
    v17_pe_old = "    for sc, k, pop, smi in pc_out:\n"
    # Reuse exact S30a v17 patch logic directly from stage_s30a!
    from scripts.stage_s30a_0531_b2subproc_d6_a1 import patch_outer_cell_7_s30a_b2subproc

    # Actually: patch via S30a first so Frozen[34] v17 + pc_runner_cpu.py + Frozen[40] are 100% BIT-EXACT to verified GREEN S30a!
    c7_s30a = patch_outer_cell_7_s30a_b2subproc(c7_0531_src)
    m30 = re.search(r"b85decode\('([^']+)'\)", c7_s30a)
    assert m30 is not None
    b7_30 = lzma.decompress(base64.b85decode(m30.group(1))).decode("utf-8")
    m_sha30 = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", b7_30)
    m_b6430 = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", b7_30)
    assert m_sha30 is not None and m_b6430 is not None
    f30_bytes = base64.b64decode(m_b6430.group(1))
    assert hashlib.sha256(f30_bytes).hexdigest() == m_sha30.group(1)
    fnb30 = json.loads(f30_bytes.decode("utf-8"))
    c34_30 = "".join(fnb30["cells"][34]["source"])

    # Replace ONLY PC_LOGITS_GPU string + add pc_d2_logits.npz cleanup & smoke verification in Frozen[34]!
    s31a_gpu_script = build_s31a_pc_logits_gpu_script()
    old_gpu_bind = f"PC_LOGITS_GPU = {S30A_PC_LOGITS_GPU_SCRIPT!r}\n"
    new_gpu_bind = f"PC_LOGITS_GPU = {s31a_gpu_script!r}\n"
    assert c34_30.count(old_gpu_bind) == 1, "Could not locate PC_LOGITS_GPU binding in S30a Frozen[34]!"
    c34_31 = c34_30.replace(old_gpu_bind, new_gpu_bind, 1)

    old_paths = (
        "_s30_emb_npz = _s30_work / 'pc_d2_emb.npz'\n"
        "_s30_d2_rec_p = _s30_work / '000-wave10-pc-runner-d2-receipt.json'\n"
        "_s30_cpu_tel_p = _s30_work / 'pc_cpu_telemetry.json'\n"
        "_s30_audit_p = _s30_work / '000-s30a-b2subproc-pc-audit.json'\n"
        "_s30_pc_json = _s30_work / 'pc_lists.json'\n"
        "for _p in (_s30_pc_json, _s30_logits_npz, _s30_emb_npz, _s30_d2_rec_p, _s30_cpu_tel_p):\n"
        "    _p.unlink(missing_ok=True)\n"
    )
    new_paths = (
        "_s30_emb_npz = _s30_work / 'pc_d2_emb.npz'\n"
        "_s30_d2_logits_npz = _s30_work / 'pc_d2_logits.npz'\n"
        "_s30_d2_rec_p = _s30_work / '000-wave10-pc-runner-d2-receipt.json'\n"
        "_s30_cpu_tel_p = _s30_work / 'pc_cpu_telemetry.json'\n"
        "_s30_audit_p = _s30_work / '000-s31a-b2subproc-pc-audit.json'\n"
        "_s30_pc_json = _s30_work / 'pc_lists.json'\n"
        "for _p in (_s30_pc_json, _s30_logits_npz, _s30_emb_npz, _s30_d2_logits_npz, _s30_d2_rec_p, _s30_cpu_tel_p):\n"
        "    _p.unlink(missing_ok=True)\n"
    )
    assert c34_31.count(old_paths) == 1
    c34_31 = c34_31.replace(old_paths, new_paths, 1)

    old_fb_ul = "    _s30_emb_npz.unlink(missing_ok=True)\n"
    new_fb_ul = "    _s30_emb_npz.unlink(missing_ok=True)\n    _s30_d2_logits_npz.unlink(missing_ok=True)\n"
    assert c34_31.count(old_fb_ul) == 1
    c34_31 = c34_31.replace(old_fb_ul, new_fb_ul, 1)

    old_smk = (
        "_s30_audit['emb_npz_exists'] = _s30_emb_npz.is_file()\n"
        "_s30_audit_p.write_text(json.dumps(_s30_audit, indent=2, sort_keys=True), encoding='utf-8')\n"
        "print('[B2_PC_AUDIT]', json.dumps(_s30_audit, sort_keys=True), flush=True)\n"
        "print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s', flush=True)\n"
        "\n"
        "if not _s30_is_rerun:\n"
        "    assert _s30_audit['status'] == 'ok_2subproc', f'S30a commit smoke failed: {_s30_audit}'\n"
        "    assert _s30_audit['fallback_used'] is False, f'Fallback used in commit smoke: {_s30_audit}'\n"
        "    assert _s30_audit['d2_applied'] is True, f'D2 not applied in commit smoke: {_s30_audit}'\n"
        f"    assert _s30_audit['d2_sha256'] == '{EXPECTED_D2_SHA}', f'D2 SHA mismatch: {{_s30_audit}}'\n"
        "    assert _s30_audit['torch_in_fork_proc'] is False, f'torch leaked into fork proc: {_s30_audit}'\n"
        "    assert _s30_audit['n_pc_lists'] == 12 and _s30_audit['n_pc_nonempty'] == 12, f'Expected 12/12 PC lists: {_s30_audit}'\n"
        "    assert _s30_audit['n_blended'] == 12, f'Expected 12 blended mols: {_s30_audit}'\n"
        "    assert _s30_audit['emb_npz_exists'] is True, f'pc_d2_emb.npz missing: {_s30_audit}'\n"
        "    print('[S30A B2SUBPROC COMMIT VERIFY PASS]', json.dumps(_s30_audit, sort_keys=True), flush=True)\n"
    )
    new_smk = (
        "_s30_audit['emb_npz_exists'] = _s30_emb_npz.is_file()\n"
        "_s30_audit['d2_logits_npz_exists'] = _s30_d2_logits_npz.is_file()\n"
        "_s30_audit['d2_logits_allow_pickle_false_ok'] = False\n"
        "if _s30_d2_logits_npz.is_file():\n"
        "    _dl_chk = np.load(str(_s30_d2_logits_npz), allow_pickle=False)\n"
        "    _s30_audit['d2_logits_schema'] = str(_dl_chk['schema_version'].item())\n"
        "    _s30_audit['d2_logits_n_mols'] = int(len(_dl_chk['molecule_ids']))\n"
        "    _s30_audit['d2_logits_model_sha'] = str(_dl_chk['d2_model_sha256'].item())\n"
        "    _s30_audit['d2_logits_fp_bits_sha'] = str(_dl_chk['fp_bits_sha256'].item())\n"
        "    _s30_audit['d2_logits_finite'] = bool(np.all(np.isfinite(_dl_chk['z_d2'])))\n"
        "    _s30_audit['d2_logits_allow_pickle_false_ok'] = True\n"
        "    _dl_chk.close()\n"
        "_s30_audit_p.write_text(json.dumps(_s30_audit, indent=2, sort_keys=True), encoding='utf-8')\n"
        "print('[S31A_B2_PC_AUDIT]', json.dumps(_s30_audit, sort_keys=True), flush=True)\n"
        "print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s', flush=True)\n"
        "\n"
        "if not _s30_is_rerun:\n"
        "    assert _s30_audit['status'] == 'ok_2subproc', f'S31a commit smoke failed: {_s30_audit}'\n"
        "    assert _s30_audit['fallback_used'] is False, f'Fallback used in commit smoke: {_s30_audit}'\n"
        "    assert _s30_audit['d2_applied'] is True, f'D2 not applied in commit smoke: {_s30_audit}'\n"
        f"    assert _s30_audit['d2_sha256'] == '{EXPECTED_D2_SHA}', f'D2 SHA mismatch: {{_s30_audit}}'\n"
        "    assert _s30_audit['torch_in_fork_proc'] is False, f'torch leaked into fork proc: {_s30_audit}'\n"
        "    assert _s30_audit['n_pc_lists'] == 12 and _s30_audit['n_pc_nonempty'] == 12, f'Expected 12/12 PC lists: {_s30_audit}'\n"
        "    assert _s30_audit['n_blended'] == 12, f'Expected 12 blended mols: {_s30_audit}'\n"
        "    assert _s30_audit['emb_npz_exists'] is True, f'pc_d2_emb.npz missing: {_s30_audit}'\n"
        "    assert _s30_audit['d2_logits_npz_exists'] is True and _s30_audit['d2_logits_allow_pickle_false_ok'] is True\n"
        "    assert _s30_audit['d2_logits_schema'] == 's31a_d2_logits_v1' and _s30_audit['d2_logits_n_mols'] == 12\n"
        f"    assert _s30_audit['d2_logits_model_sha'] == '{EXPECTED_D2_SHA}' and _s30_audit['d2_logits_finite'] is True\n"
        "    print('[S31A B2SUBPROC COMMIT VERIFY PASS]', json.dumps(_s30_audit, sort_keys=True), flush=True)\n"
    )
    assert c34_31.count(old_smk) == 1, "Could not locate smoke block in Frozen[34]!"
    c34_31 = c34_31.replace(old_smk, new_smk, 1)
    assert f"PC_RUNNER_CPU = {S30A_PC_RUNNER_CPU_SCRIPT!r}" in c34_31, "PC_RUNNER_CPU unexpectedly changed!"
    ast.parse(c34_31)
    fnb30["cells"][34]["source"] = [l + "\n" for l in c34_31.splitlines()]

    # Verify all other 57 frozen cells remain 100% untouched vs sanpier 0.531 (only 34 and 40 differ!)
    for idx in range(59):
        if idx in (34, 40):
            continue
        assert "".join(fnb30["cells"][idx].get("source", [])) == orig_fcells[idx], f"Frozen cell {idx} mutated!"

    # Repack Outer Cell 7
    new_frozen_bytes = json.dumps(fnb30, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    old_sha_line = f"FROZEN_SHA256 = '{m_sha30.group(1)}'"
    old_b64_line = f"FROZEN_B64 = '{m_b6430.group(1)}'"
    assert b7_30.count(old_sha_line) == 1 and b7_30.count(old_b64_line) == 1
    b7_31 = b7_30.replace(old_sha_line, f"FROZEN_SHA256 = '{new_frozen_sha}'", 1)
    b7_31 = b7_31.replace(old_b64_line, f"FROZEN_B64 = '{new_frozen_b64}'", 1)
    ast.parse(b7_31)

    b7_bytes = b7_31.encode("utf-8")
    b7_sha = hashlib.sha256(b7_bytes).hexdigest()
    b7_b85 = base64.b85encode(lzma.compress(b7_bytes)).decode("ascii")
    c7_new = (
        "# Upstream V66AG code cell 5 (S31a: 2-subprocess isolated GPU/CPU pc_runner D2 + pc_d2_logits.npz + Frozen[40] DreamsNX), stored losslessly.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b7_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b7_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_5_s31a_b2subproc', 'exec'), globals())\n"
    )
    vns: dict = {}
    exec(compile(c7_new, "verify_c7_s31a", "exec"), vns)
    assert vns["FROZEN_SHA256"] == new_frozen_sha
    vnb = json.loads(base64.b64decode(vns["FROZEN_B64"]).decode("utf-8"))
    assert len(vnb["cells"]) == 59
    for idx in (34, 40):
        compile("".join(vnb["cells"][idx]["source"]), f"frozen_cell_{idx}_s31a", "exec")
    return c7_new


def patch_outer_cell_37_s31a_a1_r2d2dnx(c37_0531_src: str) -> tuple[str, str]:
    """Patch Outer Cell 37 with verified A1 + Codex Round-2 R2(D2+DNX, w=0.30, strict common>=5 & allow_pickle=False)."""
    c37_a1, body = patch_outer_cell_37_a1_ice_blind(c37_0531_src)
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37_a1)
    assert m is not None
    orig_b64 = m.group(1)

    # 1) Add helper function `_s31a_score_d2_dnx_top25` cleanly before `_run_e143`
    helper_code = f'''
def _s31a_score_d2_dnx_top25(_root, _target_cands_by_mid, _dev):
    """Codex Round-2 verified downstream R2(D2+DNX) scorer on exact current top-25 candidates.
    Strict allow_pickle=False versioned cache check + SHA-256 verification + common>=5 dispersion guard.
    """
    import glob as _s31g, hashlib as _s31h, math as _s31m, os as _s31o, sys as _s31s, time as _s31t, traceback as _s31tb
    from pathlib import Path as _s31P
    import numpy as _s31np, torch as _s31torch

    _t0 = _s31t.time()
    _rec = dict(
        mode='s31a_r2_d2dnx_w030_common5',
        status='init',
        weight=0.30,
        min_common=5,
        n_target_mols=len(_target_cands_by_mid),
        n_d2_scored=0,
        n_dnx_scored=0,
        n_combined_valid=0,
        n_nan_scores=0,
        n_unscored_current_cands=0,
        n_parse_fail_smiles=0,
        n_skipped_low_common=0,
        n_skipped_zero_disp=0,
        cache_sha_ok=False,
        emb_align_ok=False,
    )
    if not _target_cands_by_mid:
        _rec['status'] = 'no_target_mols'
        return {{}}, {{}}, {{}}, _rec

    _dl_p = _s31P(_root) / 'pc_d2_logits.npz'
    _em_p = _s31P(_root) / 'pc_d2_emb.npz'
    _mod_hits = sorted(_s31g.glob('/kaggle/input/**/wave10_pubchem_d2_dnx.py', recursive=True))
    _s42_hits = sorted(_s31g.glob('/kaggle/input/**/dreamsnx_s1_15k_seed42.pt', recursive=True))
    _s13_hits = sorted(_s31g.glob('/kaggle/input/**/dreamsnx_s1_15k_seed1337.pt', recursive=True))
    _v4_hits = sorted(_s31g.glob('/kaggle/input/**/casmi26-v4b-models/code', recursive=True))
    _bits_hits = sorted(_s31g.glob('/kaggle/input/**/casmi26-v2-pool/fp_bits.npy', recursive=True))

    # Optional env overrides for local unit/stress testing
    for _env_k, _lst in [
        ('S31A_W10_MOD', _mod_hits), ('S31A_DNX42_PT', _s42_hits), ('S31A_DNX1337_PT', _s13_hits),
        ('S31A_V4CODE', _v4_hits), ('S31A_FP_BITS', _bits_hits),
    ]:
        _ov = _s31o.environ.get(_env_k, '').strip()
        if _ov and _s31P(_ov).exists():
            _lst[:] = [_ov]

    if not (_dl_p.is_file() and _em_p.is_file() and _mod_hits and _s42_hits and _s13_hits and _v4_hits and _bits_hits):
        raise FileNotFoundError(
            f'Missing S31a D2/DNX assets: dl={{_dl_p.is_file()}} em={{_em_p.is_file()}} '
            f'mod={{len(_mod_hits)}} s42={{len(_s42_hits)}} s13={{len(_s13_hits)}} v4={{len(_v4_hits)}} bits={{len(_bits_hits)}}'
        )

    _bits_p = _s31P(_bits_hits[0])
    _bits = _s31np.load(str(_bits_p))
    _nbits = len(_bits)
    _fp_bits_sha = _s31h.sha256(_bits_p.read_bytes()).hexdigest()

    # Load pc_d2_logits.npz with strict allow_pickle=False & version/SHA/finiteness assertions!
    _dl = _s31np.load(str(_dl_p), allow_pickle=False)
    try:
        _schema = str(_dl['schema_version'].item())
        if _schema != 's31a_d2_logits_v1':
            raise ValueError(f'Bad pc_d2_logits schema: {{_schema}}')
        _d2_sha = str(_dl['d2_model_sha256'].item())
        if _d2_sha != '{EXPECTED_D2_SHA}':
            raise ValueError(f'pc_d2_logits model SHA mismatch: {{_d2_sha}}')
        _cached_bits_sha = str(_dl['fp_bits_sha256'].item())
        if _cached_bits_sha != _fp_bits_sha:
            raise ValueError(f'pc_d2_logits fp_bits SHA mismatch: {{_cached_bits_sha}} != {{_fp_bits_sha}}')
        _dl_mids = [str(x) for x in _dl['molecule_ids'].tolist()]
        if len(_dl_mids) != len(set(_dl_mids)):
            raise ValueError('Duplicate molecule_ids in pc_d2_logits.npz!')
        _z_mat = _s31np.asarray(_dl['z_d2'], dtype=_s31np.float32)
        if _z_mat.shape != (len(_dl_mids), _nbits) or not bool(_s31np.all(_s31np.isfinite(_z_mat))):
            raise ValueError(f'Invalid z_d2 matrix shape/finiteness: {{_z_mat.shape}}')
    finally:
        _dl.close()
    _z_by_mid = {{m: _z_mat[i] for i, m in enumerate(_dl_mids)}}
    _rec['cache_sha_ok'] = True

    _w10_dir = str(_s31P(_mod_hits[0]).parent)
    if _w10_dir not in _s31s.path:
        _s31s.path.insert(0, _w10_dir)
    from wave10_pubchem_d2_dnx import (
        EXPECTED_DNX_SEED42_SHA256,
        EXPECTED_DNX_SEED1337_SHA256,
        _isolated_v4_casmi,
        load_dreams_nx_adapter,
        load_emb_npz,
    )

    _emb_by_mid = load_emb_npz(_em_p)
    if sorted(_emb_by_mid.keys()) != sorted(_dl_mids):
        raise ValueError(f'pc_d2_logits vs pc_d2_emb molecule_id mismatch: {{len(_dl_mids)}} vs {{len(_emb_by_mid)}}')
    _rec['emb_align_ok'] = True

    # Load 2-seed DreamsNX adapters with exact SHA-256 verification
    _ad42, _sha42 = load_dreams_nx_adapter(_s31P(_s42_hits[0]), device=_dev, expected_sha=EXPECTED_DNX_SEED42_SHA256)
    _ad13, _sha13 = load_dreams_nx_adapter(_s31P(_s13_hits[0]), device=_dev, expected_sha=EXPECTED_DNX_SEED1337_SHA256)
    _ad42.float().eval()
    _ad13.float().eval()
    _rec['dnx_sha256s'] = [_sha42, _sha13]

    # Collect exact unique candidate SMILES from current top-25 lists
    _mids_ok = [m for m in _target_cands_by_mid if m in _z_by_mid and m in _emb_by_mid and len(_emb_by_mid[m]) > 0]
    _uniq_smis = sorted({{s for m in _mids_ok for s in _target_cands_by_mid[m] if s}})
    _smi2i = {{s: i for i, s in enumerate(_uniq_smis)}}
    _fps = _s31np.zeros((len(_uniq_smis), _nbits), dtype=_s31np.float32)
    _valid = _s31np.zeros(len(_uniq_smis), dtype=bool)
    with _isolated_v4_casmi(_s31P(_v4_hits[0])):
        from casmi import chem as _v4chem
        for _i, _s in enumerate(_uniq_smis):
            try:
                _fp = _v4chem.raw_fingerprint(_s)
                if _fp is not None:
                    _fps[_i] = _fp[_bits].astype(_s31np.float32)
                    _valid[_i] = True
                else:
                    _rec['n_parse_fail_smiles'] += 1
            except Exception:
                _rec['n_parse_fail_smiles'] += 1

    # Encode all unique candidate SMILES once per adapter (microbatched <=1024 -> <0.5s on T4!)
    _me42 = _s31np.zeros((len(_uniq_smis), _ad42.emb_dim), dtype=_s31np.float32)
    _me13 = _s31np.zeros((len(_uniq_smis), _ad13.emb_dim), dtype=_s31np.float32)
    with _s31torch.inference_mode():
        for _st in range(0, len(_uniq_smis), 1024):
            _bt = _s31torch.as_tensor(_fps[_st : _st + 1024], device=_dev, dtype=_s31torch.float32)
            _me42[_st : _st + 1024] = _ad42.encode_mol(_bt).float().cpu().numpy()
            _me13[_st : _st + 1024] = _ad13.encode_mol(_bt).float().cpu().numpy()

        _se42_map, _se13_map = {{}}, {{}}
        if _mids_ok:
            _cat_e = _s31np.concatenate([_emb_by_mid[m] for m in _mids_ok], axis=0)
            _offs = [0]
            for m in _mids_ok:
                _offs.append(_offs[-1] + len(_emb_by_mid[m]))
            _se42_all, _se13_all = [], []
            for _st in range(0, len(_cat_e), 1024):
                _et = _s31torch.as_tensor(_cat_e[_st : _st + 1024], device=_dev, dtype=_s31torch.float32)
                _o42, _ = _ad42.encode_spec(_et)
                _o13, _ = _ad13.encode_spec(_et)
                _se42_all.append(_o42.float().cpu().numpy())
                _se13_all.append(_o13.float().cpu().numpy())
            _se42_cat = _s31np.concatenate(_se42_all, axis=0)
            _se13_cat = _s31np.concatenate(_se13_all, axis=0)
            for _mi, m in enumerate(_mids_ok):
                _se42_map[m] = _se42_cat[_offs[_mi] : _offs[_mi + 1]]
                _se13_map[m] = _se13_cat[_offs[_mi] : _offs[_mi + 1]]

    del _ad42, _ad13
    if str(_dev).startswith('cuda') and _s31torch.cuda.is_available():
        _s31torch.cuda.empty_cache()

    _d2_out, _dnx_out, _comb_out = {{}}, {{}}, {{}}
    for _m in _mids_ok:
        _cs = _target_cands_by_mid[_m]
        _z64 = _z_by_mid[_m].astype(_s31np.float64)
        _se42 = _se42_map[_m]
        _se13 = _se13_map[_m]
        _d2d, _dnxd = {{}}, {{}}
        _seen_s = set()
        for _s in _cs:
            if not _s or _s in _seen_s:
                continue
            _seen_s.add(_s)
            _ci = _smi2i.get(_s)
            if _ci is None or not _valid[_ci]:
                _rec['n_unscored_current_cands'] += 1
                continue
            _v_d2 = float(_fps[_ci].astype(_s31np.float64) @ _z64)
            _v_dnx = 0.5 * (float((_me42[_ci] @ _se42.T).mean()) + float((_me13[_ci] @ _se13.T).mean()))
            if _s31m.isfinite(_v_d2):
                _d2d[_s] = _v_d2
            else:
                _rec['n_nan_scores'] += 1
            if _s31m.isfinite(_v_dnx):
                _dnxd[_s] = _v_dnx
            else:
                _rec['n_nan_scores'] += 1
        if _d2d:
            _d2_out[_m] = _d2d
            _rec['n_d2_scored'] += 1
        if _dnxd:
            _dnx_out[_m] = _dnxd
            _rec['n_dnx_scored'] += 1

        # Codex exact common>=5 & nonzero dispersion guard (NEVER impute missing to 0!)
        _common = list(dict.fromkeys([s for s in _cs if s in _d2d and s in _dnxd]))
        if len(_common) < 5:
            _rec['n_skipped_low_common'] += 1
            continue
        _a_d2 = _s31np.array([_d2d[s] for s in _common], dtype=_s31np.float64)
        _a_dnx = _s31np.array([_dnxd[s] for s in _common], dtype=_s31np.float64)
        _sd_d2 = float(_a_d2.std())
        _sd_dnx = float(_a_dnx.std())
        if _sd_d2 <= 1e-9 or _sd_dnx <= 1e-9:
            _rec['n_skipped_zero_disp'] += 1
            continue
        _zd2 = (_a_d2 - float(_a_d2.mean())) / _sd_d2
        _zdnx = (_a_dnx - float(_a_dnx.mean())) / _sd_dnx
        _raw_c = 0.5 * (_zd2 + _zdnx)
        _sd_c = float(_raw_c.std())
        if _sd_c <= 1e-9:
            _rec['n_skipped_zero_disp'] += 1
            continue
        _zc = (_raw_c - float(_raw_c.mean())) / _sd_c
        _comb_out[_m] = {{s: float(v) for s, v in zip(_common, _zc)}}
        _rec['n_combined_valid'] += 1

    _rec['status'] = 'applied'
    _rec['secs'] = round(_s31t.time() - _t0, 2)
    return _d2_out, _dnx_out, _comb_out, _rec
'''

    anchor_def = "def _run_e143():\n"
    assert body.count(anchor_def) == 1
    body = body.replace(anchor_def, helper_code + "\n\n" + anchor_def, 1)

    # 2) Add audit fields
    old_aud = "        'n_linear_blind': 0, 'n_invrank_kept': 0, 'n_linear_touch_ice_gl': 0,\n"
    new_aud = (
        "        'n_linear_blind': 0, 'n_invrank_kept': 0, 'n_linear_touch_ice_gl': 0,\n"
        "        'n_d2dnx_applied': 0, 'n_d2dnx_touch_ice_gl': 0, 'n_pinr1_violations': 0,\n"
    )
    assert body.count(old_aud) == 1
    body = body.replace(old_aud, new_aud, 1)

    # 3) Score D2+DNX cleanly right after ICE/GL scoring and before Step 6 fusion loop
    old_pre_loop = "        # Step 6: KEEP1 fusion across all molecules in _top25_by_mid\n"
    if old_pre_loop not in body:
        # Match exact line right after _audit['n_gl_scored']
        old_pre_loop = "            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))\n"
    assert body.count(old_pre_loop) == 1, "Could not find pre-Step-6 hook in Outer[37]!"
    d2dnx_call_block = old_pre_loop + (
        "        _d2_out, _dnx_out, _d2dnx_comb_out, _d2dnx_rec = {}, {}, {}, {'status': 'skipped'}\n"
        "        try:\n"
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
        "            _d2_out, _dnx_out, _d2dnx_comb_out, _d2dnx_rec = _s31a_score_d2_dnx_top25(_root, _d2dnx_targets, _dev)\n"
        "        except Exception as _d2x_exc:\n"
        "            _d2dnx_rec = {'status': 'fallback_zero_after_error', 'error': f'{type(_d2x_exc).__name__}: {_d2x_exc}'}\n"
        "            print('[S31a Outer37 D2+DNX ERROR]', _ig_json.dumps(_d2dnx_rec), flush=True)\n"
        "            if not _is_rerun:\n"
        "                raise\n"
    )
    body = body.replace(old_pre_loop, d2dnx_call_block, 1)

    # 4) Apply weight 0.30 R2(D2+DNX) STRICTLY when `_use_lin` AND `_mid in _d2dnx_comb_out`!
    old_step6_line = (
        "                _order = _gl_fuse.rerank_multi(_rest, None, _base_rest, _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                assert _reord[0] == _top25[0]\n"
    )
    new_step6_line = (
        "                _sd_use, _lm_use = list(_sdicts), list(_lams)\n"
        "                if _use_lin and (_mid in _d2dnx_comb_out):\n"
        "                    if _has_i or _has_g:\n"
        "                        _audit['n_d2dnx_touch_ice_gl'] += 1\n"
        "                    _w_d2x = 0.30\n"
        "                    _lm_use = [float(x) * (1.0 - _w_d2x) for x in _lm_use] + [_w_d2x]\n"
        "                    _sd_use = _sd_use + [_d2dnx_comb_out[_mid]]\n"
        "                    _audit['n_d2dnx_applied'] += 1\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, _base_rest, _fms[1:], _sd_use, _lm_use, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                if _reord[0] != _top25[0]:\n"
        "                    _audit['n_pinr1_violations'] += 1\n"
        "                assert _reord[0] == _top25[0] and len(_reord) == len(_top25)\n"
    )
    assert body.count(old_step6_line) == 1, "Could not locate Step 6 rerank_multi line in Outer[37]!"
    body = body.replace(old_step6_line, new_step6_line, 1)

    # 5) Write dedicated S31a receipt + Codex smoke gate assertions
    old_rec_write = "        (_root / '000-e160-s29-a1-receipt.json').write_text(_ig_json.dumps({\n"
    assert body.count(old_rec_write) == 1
    old_rec_end = "            assert _audit['n_linear_touch_ice_gl'] == 0\n"
    assert body.count(old_rec_end) == 1
    new_rec_end = (
        "            assert _audit['n_linear_touch_ice_gl'] == 0\n"
        "            assert _audit['n_d2dnx_touch_ice_gl'] == 0 and _audit['n_pinr1_violations'] == 0\n"
        "            assert _d2dnx_rec.get('status') == 'applied', f'S31a D2+DNX smoke failed: {_d2dnx_rec}'\n"
        "            assert _d2dnx_rec.get('cache_sha_ok') is True and _d2dnx_rec.get('emb_align_ok') is True\n"
        "            assert int(_d2dnx_rec.get('n_d2_scored', 0)) == 12 and int(_d2dnx_rec.get('n_dnx_scored', 0)) == 12\n"
        "            assert int(_d2dnx_rec.get('n_nan_scores', -1)) == 0 and int(_d2dnx_rec.get('n_unscored_current_cands', -1)) == 0\n"
    )
    body = body.replace(old_rec_end, new_rec_end, 1)

    old_a1_done = "        (_root / '000-e160-s29-a1-receipt.json').write_text"
    new_a1_done = (
        "        (_root / '000-e160-s31a-d2dnx-receipt.json').write_text(_ig_json.dumps({\n"
        "            'mode': 's31a_a1_plus_r2_d2dnx_w030', 'status': _audit['status'],\n"
        "            'n_linear_blind': _audit['n_linear_blind'], 'n_invrank_kept': _audit['n_invrank_kept'],\n"
        "            'n_linear_touch_ice_gl': _audit['n_linear_touch_ice_gl'],\n"
        "            'n_d2dnx_applied': _audit['n_d2dnx_applied'], 'n_d2dnx_touch_ice_gl': _audit['n_d2dnx_touch_ice_gl'],\n"
        "            'n_pinr1_violations': _audit['n_pinr1_violations'], 'd2dnx': _d2dnx_rec,\n"
        "        }, indent=2, sort_keys=True), encoding='utf-8')\n"
        "        (_root / '000-e160-s29-a1-receipt.json').write_text"
    )
    assert body.count(old_a1_done) == 1
    body = body.replace(old_a1_done, new_a1_done, 1)

    # Also export _d2_out, _dnx_out inside _C2_E160_STATE for completeness
    old_exp = "'_ice_cands_by_mid', '_top25_by_mid'"
    new_exp = "'_ice_cands_by_mid', '_top25_by_mid', '_d2_out', '_dnx_out'"
    assert body.count(old_exp) == 1
    body = body.replace(old_exp, new_exp, 1)

    ast.parse(body)
    new_b64 = base64.b64encode(zlib.compress(body.encode("utf-8"), level=9)).decode("ascii")
    c37_new = c37_a1.replace(orig_b64, new_b64, 1)
    assert c37_new != c37_a1
    ast.parse(c37_new)
    return c37_new, body


OUTER_CELL_42_S31A = f'''# ===== S31a (Outer[42]): 4xXPhys (2xS20 + 2xS22-NP384) D6_MeanZ + Post-D6 4PX_Ovf (Codex Round-2 Binding Spec) =====
# - Zero S31 checkpoints mounted/loaded (`n_s31_models == 0` asserted).
# - Shared single RDKit graph-parse + per-molecule microbatched (K<=25) GPU pass across all 4 XPhys models.
# - Sticky stage trackers (`c2_touched` from c2a_real_audit.json + submission_pre_c2probe.csv; `d6_touched` sticky).
# - Stage A (D6_4xXPhys_MeanZ): lib<0.825, same-formula top_k=10, all(dr>0 & dz>0.5), mean(raw)>=0.40,
#   mean(dr)>=0.06, mean(dz)>=1.50, 4P 4/4 > lead, distinct InChIKey14.
# - Stage B (4PX_Ovf, x_mode="mean"): ONLY if (not c2_touched) and (not d6_touched), strictly ICE-blind
#   (not has_ice and not has_gl), lib<0.825, same-formula top_k=10, all(dz4>0) & mean(dz4)>=0.80 AND
#   all(dz_x>0) & mean(dz_x)>0.80, distinct InChIKey14.
import collections as _d6c, glob as _d6glob, hashlib as _d6hash, json as _d6json, math as _d6math, os as _d6os, sys as _d6sys, time as _d6time, traceback as _d6tb, types as _d6types
from pathlib import Path as _d6Path
import numpy as _d6np, pandas as _d6pd

_S31A_ARM = _d6os.environ.get("S31A_4XPHYS_ARM", "1").strip() not in ("0", "false", "False", "")
_S31A_EXPECTED_CKPTS = [
    ("s20_s2", "s20_xphys_fwd384_s2.pt", "{EXPECTED_S20_S2_SHA}"),
    ("s20_s3", "s20_xphys_fwd384_s3.pt", "{EXPECTED_S20_S3_SHA}"),
    ("s22_s1", "s22_xphys_np384_s1.pt", "{EXPECTED_S22_S1_SHA}"),
    ("s22_s2", "s22_xphys_np384_s2.pt", "{EXPECTED_S22_S2_SHA}"),
]
_D6_LIB_GUARD = 0.825
_D6_Z_THR = 1.50
_D6_MIN_EACH_DZ = 0.50
_D6_RAW_GAP = 0.06
_D6_MIN_RAW = 0.40
_D6_TOP_K = 10
_D6_MIN_4P_AGREE = 4

_OVF_MIN_4P_MEAN_DZ = 0.80
_OVF_MIN_X_MEAN_DZ = 0.80
_OVF_TOP_K = 10

_D6_NEURAL_KEYS = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
_D6_BAD = frozenset(("", "C", "CC", "CCC"))
_D6_WORK = _d6Path(_d6os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_D6_REC_PATH = _D6_WORK / "000-s31a-4xphys-d6-ovf-receipt.json"
_D6_IS_RERUN = bool(_d6os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))


def _d6_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _d6math.nan
    return v if _d6math.isfinite(v) else _d6math.nan


def _d6_z_ddof0(L, d):
    a = _d6np.array([_d6_f(d.get(s)) if d else _d6math.nan for s in L], dtype=_d6np.float64)
    ok = _d6np.isfinite(a)
    if int(ok.sum()) < 2:
        return {{s: _d6math.nan for s in L}}
    sd = float(_d6np.std(a[ok]))
    if sd < 1e-9:
        return {{s: (0.0 if o else _d6math.nan) for s, o in zip(L, ok)}}
    mu = float(_d6np.mean(a[ok]))
    return {{s: ((float(v) - mu) / sd if o else _d6math.nan) for s, v, o in zip(L, a, ok)}}


def _d6_chem_helpers():
    from rdkit import Chem as _Chem, RDLogger as _RDLogger
    from rdkit.Chem import rdMolDescriptors as _rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize as _rdms
    _RDLogger.DisableLog("rdApp.*")
    te = _rdms.TautomerEnumerator()
    fc, kc = {{}}, {{}}

    def formula(s):
        if s not in fc:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                fc[s] = _rdmd.CalcMolFormula(m) if m is not None else ""
            except Exception:
                fc[s] = ""
        return fc[s]

    def key(s):
        if s not in kc:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                k = _Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                k = None
            kc[s] = k or None
        return kc[s]

    return formula, key


def _d6_load_libmax(work_dir):
    lm = {{}}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        ev = _d6pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
        if "molecule_id" in ev.columns and "library_max" in ev.columns and len(ev) > 0:
            for k, v in ev.groupby("molecule_id")["library_max"].max().fillna(0.0).items():
                lm[str(k)] = float(v)
    lg = globals().get("LIB_MAX")
    if isinstance(lg, dict):
        for k, v in lg.items():
            try:
                fv = float(v)
                if _d6math.isfinite(fv):
                    lm[str(k)] = max(lm.get(str(k), 0.0), fv)
            except (TypeError, ValueError):
                pass
    return lm


def _s31a_load_c2_touched_mids(work_dir, cur_top_by_mid):
    """Codex Round-2 sticky C2a4 stage tracker: NEVER uses stale _top25_by_mid!"""
    touched = set()
    # 1. Explicit fired list from Outer[41] c2a_real_audit.json
    aud_p = work_dir / "c2a_real_audit.json"
    if aud_p.is_file():
        try:
            aud = _d6json.loads(aud_p.read_text(encoding="utf-8"))
            if aud.get("rerun"):
                for e in (aud.get("fired") or []):
                    mid_k = e.get("mid") or e.get("molecule_id")
                    if mid_k is not None:
                        touched.add(str(mid_k))
        except Exception:
            pass
    # 2. Direct diff against submission_pre_c2probe.csv written right before Outer[41] mutates submission.csv!
    pre_p = work_dir / "submission_pre_c2probe.csv"
    if pre_p.is_file():
        try:
            pre_df = _d6pd.read_csv(pre_p, dtype=str, keep_default_na=False)
            for mid, raw_s in pre_df.itertuples(index=False, name=None):
                m = str(mid)
                cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
                pre_top = cs[0] if cs else ""
                if m in cur_top_by_mid and cur_top_by_mid[m] != pre_top:
                    touched.add(m)
        except Exception:
            pass
    return touched


def _s31a_find_file(fname, env_dir_key=""):
    if env_dir_key:
        ov = _d6os.environ.get(env_dir_key, "").strip()
        if ov:
            p = _d6Path(ov) / fname
            if p.is_file():
                return p
            if _d6Path(ov).is_file() and _d6Path(ov).name == fname:
                return _d6Path(ov)
    for root_s in ("/kaggle/input", "/root/autodl-tmp/enveda-casmi-2026/kaggle_datasets"):
        rp = _d6Path(root_s)
        if rp.exists():
            hits = sorted(rp.rglob(fname))
            if hits:
                return hits[0]
    return None


def _run_s31a_4xphys_d6_ovf():
    t0 = _d6time.time()
    sub_path = _D6_WORK / "submission.csv"
    orig_bytes = sub_path.read_bytes()
    orig_sha = _d6hash.sha256(orig_bytes).hexdigest()
    rec = {{
        "version": "s31a_4xphys_d6_meanz_plus_4px_ovf_mean",
        "status": "init",
        "arm": bool(_S31A_ARM),
        "is_rerun": bool(_D6_IS_RERUN),
        "n_s31_models": 0,
        "expected_ckpts": {{k: sha for _, k, sha in _S31A_EXPECTED_CKPTS}},
        "policy": {{
            "d6_mode": "4xXPhys_MeanZ",
            "d6_lib_guard": _D6_LIB_GUARD,
            "d6_min_raw": _D6_MIN_RAW,
            "d6_raw_gap": _D6_RAW_GAP,
            "d6_z_thr": _D6_Z_THR,
            "d6_min_each_dz": _D6_MIN_EACH_DZ,
            "d6_top_k": _D6_TOP_K,
            "d6_min_4p_agree": _D6_MIN_4P_AGREE,
            "ovf_x_mode": "mean",
            "ovf_min_4p_mean_dz": _OVF_MIN_4P_MEAN_DZ,
            "ovf_min_x_mean_dz": _OVF_MIN_X_MEAN_DZ,
            "ovf_top_k": _OVF_TOP_K,
            "ovf_ice_blind_only": True,
            "ovf_sticky_unmoved_only": True,
        }},
        "input_submission_sha256": orig_sha,
    }}
    try:
        if not _S31A_ARM:
            rec["status"] = "disabled_noop"
            rec["submission_sha256"] = orig_sha
            return rec

        S = globals().get("_C2_E160_STATE")
        if not isinstance(S, dict):
            raise RuntimeError("_C2_E160_STATE missing in notebook globals()")
        N4_maps = [S.get(k) or {{}} for k in _D6_NEURAL_KEYS]
        ice_map = S.get("_ice_out") or {{}}
        gl_map = S.get("_gl_out") or {{}}
        rec["neural_state_counts"] = {{k: len(S.get(k) or {{}}) for k in _D6_NEURAL_KEYS}}
        if not all(len(m) > 0 for m in N4_maps):
            raise RuntimeError(f"Incomplete 4P neural state: {{rec['neural_state_counts']}}")

        # Locate s20 bundle (code + 2xS20) and s22 bundle (2xS22-NP384)
        p_s20_s2 = _s31a_find_file("s20_xphys_fwd384_s2.pt", "S28B_S20_BUNDLE_DIR")
        if p_s20_s2 is None:
            raise FileNotFoundError("Missing s20_xphys_fwd384_s2.pt bundle!")
        s20_bundle_dir = p_s20_s2.parent

        if str(s20_bundle_dir) not in _d6sys.path:
            _d6sys.path.insert(0, str(s20_bundle_dir))
        if "src" not in _d6sys.modules:
            _pkg = _d6types.ModuleType("src")
            _pkg.__path__ = [str(s20_bundle_dir)]
            _d6sys.modules["src"] = _pkg
        else:
            _cur_p = list(getattr(_d6sys.modules["src"], "__path__", []))
            if str(s20_bundle_dir) not in _cur_p:
                _d6sys.modules["src"].__path__ = [str(s20_bundle_dir)] + _cur_p

        from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
        import torch as _d6torch

        dev = "cuda" if _d6torch.cuda.is_available() else "cpu"
        models, loaded_shas, ckpt_paths = [], {{}}, {{}}
        for tag, fname, exp_sha in _S31A_EXPECTED_CKPTS:
            env_k = "S28B_S20_BUNDLE_DIR" if tag.startswith("s20") else "S31A_S22_BUNDLE_DIR"
            cp = _s31a_find_file(fname, env_k)
            if cp is None:
                raise FileNotFoundError(f"Missing required S31a XPhys checkpoint: {{fname}}")
            mdl, sha = load_s20_xphys_model(cp, device=dev, expected_sha256=exp_sha)
            models.append(mdl)
            loaded_shas[fname] = sha
            ckpt_paths[tag] = str(cp)
        assert len(models) == 4 and rec["n_s31_models"] == 0
        rec["loaded_ckpts"] = loaded_shas
        rec["ckpt_paths"] = ckpt_paths

        sub_df = _d6pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        assert list(sub_df.columns) == ["molecule_id", "smiles"] and sub_df["molecule_id"].is_unique

        libmax_map = _d6_load_libmax(_D6_WORK)
        rec["libmax_loaded"] = int(len(libmax_map))
        if _D6_IS_RERUN and len(libmax_map) == 0:
            raise RuntimeError("libmax_map empty in rerun -> aborting to protect Class-1 high-lib lists!")

        comp = globals().get("COMP")
        if comp is not None and (_d6Path(str(comp)) / "test.parquet").is_file():
            test_pq = _d6Path(str(comp)) / "test.parquet"
        else:
            test_pq = _d6Path(_d6os.environ.get("S28B_TEST_PARQUET", ""))
            if not test_pq.is_file():
                hits_t = sorted([p for p in _d6Path("/kaggle/input").rglob("test.parquet") if "sample" not in str(p)])
                test_pq = hits_t[0]
        test_df = _d6pd.read_parquet(test_pq)

        spec_by_mid = {{}}
        for r in test_df.itertuples(index=False):
            spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

        formula, key = _d6_chem_helpers()

        all_cands = {{}}
        cur_top_by_mid = {{}}
        score_cands = {{}}
        n_lib_guarded = 0
        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
            all_cands[m] = cs
            cur_top_by_mid[m] = cs[0] if cs else ""
            if len(cs) < 2 or m not in spec_by_mid or cs[0] in _D6_BAD:
                continue
            lm = libmax_map.get(m, 1.0 if _D6_IS_RERUN else 0.0)
            if _D6_IS_RERUN and lm >= _D6_LIB_GUARD:
                n_lib_guarded += 1
                continue
            if not all(bool(nm.get(m)) for nm in N4_maps):
                continue
            top25 = cs[:25]
            fl = formula(top25[0])
            if not fl:
                continue
            has_same_top10 = any(
                (c not in _D6_BAD) and (formula(c) == fl)
                for c in top25[1 : min(_D6_TOP_K, len(top25))]
            )
            if _D6_IS_RERUN and not has_same_top10:
                continue
            score_cands[m] = top25

        if not _D6_IS_RERUN and len(score_cands) > 12:
            keep12 = list(score_cands.keys())[:12]
            score_cands = {{m: score_cands[m] for m in keep12}}

        # Codex sticky stage tracker for Outer[41] C2a4
        c2_touched_mids = _s31a_load_c2_touched_mids(_D6_WORK, cur_top_by_mid)
        rec["n_c2_touched_mids"] = int(len(c2_touched_mids))

        if score_cands:
            fwd_list, st = score_molecules_xphys_fwd_multi(spec_by_mid, score_cands, models, device=dev, max_specs_fwd=12)
        else:
            fwd_list, st = [{{}} for _ in range(4)], {{"n_models": 4, "n_mols_scored": 0, "parse_s": 0.0, "total_s": 0.0}}
        del models
        if dev == "cuda":
            _d6torch.cuda.empty_cache()

        # Audit per-model coverage & finiteness
        n_scored_per_model = {{tag: 0 for tag, _, _ in _S31A_EXPECTED_CKPTS}}
        n_nan_scores = 0
        n_unscored_current_cands = 0
        for mi_idx, (tag, _, _) in enumerate(_S31A_EXPECTED_CKPTS):
            fdict_m = fwd_list[mi_idx]
            for m, cs25 in score_cands.items():
                md_sc = fdict_m.get(m, {{}})
                if md_sc:
                    n_scored_per_model[tag] += 1
                for s in cs25:
                    if s not in md_sc or md_sc[s] is None:
                        n_unscored_current_cands += 1
                    elif not _d6math.isfinite(float(md_sc[s])):
                        n_nan_scores += 1

        new_smiles = []
        fired_d6 = []
        fired_ovf = []
        n_4px_touch_ice_gl = 0
        n_skipped_missing_lead = 0
        n_dup_cands = 0
        n_order_mismatch = 0

        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = all_cands[m]
            if m not in score_cands or len(cs) < 2:
                new_smiles.append(";".join(cs))
                continue
            lm = libmax_map.get(m, 1.0 if _D6_IS_RERUN else 0.0)
            if _D6_IS_RERUN and lm >= _D6_LIB_GUARD:
                new_smiles.append(";".join(cs))
                continue

            L = list(cs[:25])
            if len(set(L)) != len(L):
                n_dup_cands += 1
            lead = L[0]
            fl = formula(lead)
            kl = key(lead)
            m_dicts = [fwd_list[k].get(m, {{}}) for k in range(4)]
            r0s = [_d6_f(d.get(lead)) for d in m_dicts]
            N4 = [nm.get(m, {{}}) for nm in N4_maps]
            rl4 = [_d6_f(d.get(lead)) for d in N4]

            if not (fl and kl is not None and all(_d6math.isfinite(x) for x in r0s) and all(_d6math.isfinite(x) for x in rl4)):
                n_skipped_missing_lead += 1
                new_smiles.append(";".join(cs))
                continue

            zs_x = [_d6_z_ddof0(L, d) for d in m_dicts]
            zs_4 = [_d6_z_ddof0(L, d) for d in N4]
            if any(not _d6math.isfinite(z.get(lead, _d6math.nan)) for z in zs_x + zs_4):
                n_skipped_missing_lead += 1
                new_smiles.append(";".join(cs))
                continue

            # --- STAGE A: D6 4xXPhys_MeanZ ---
            best_d6 = None
            for pos in range(1, min(_D6_TOP_K, len(L))):
                c = L[pos]
                if c in _D6_BAD or c == lead or formula(c) != fl:
                    continue
                rcs = [_d6_f(d.get(c)) for d in m_dicts]
                zcs = [z.get(c, _d6math.nan) for z in zs_x]
                if any(not _d6math.isfinite(v) for v in rcs) or any(not _d6math.isfinite(v) for v in zcs):
                    continue
                drs = [rc - r0 for rc, r0 in zip(rcs, r0s)]
                dzs = [zc - z[lead] for zc, z in zip(zcs, zs_x)]
                if not (
                    all(dr > 0.0 and dz > _D6_MIN_EACH_DZ for dr, dz in zip(drs, dzs))
                    and float(_d6np.mean(rcs)) >= _D6_MIN_RAW
                    and float(_d6np.mean(drs)) >= _D6_RAW_GAP
                    and float(_d6np.mean(dzs)) >= _D6_Z_THR
                ):
                    continue
                n_ag = sum(1 for d4, v0 in zip(N4, rl4) if _d6math.isfinite(_d6_f(d4.get(c))) and _d6_f(d4.get(c)) > v0)
                if n_ag < _D6_MIN_4P_AGREE:
                    continue
                kc = key(c)
                if kc is None or kc == kl:
                    continue
                sc = float(_d6np.mean(dzs))
                if best_d6 is None or sc > best_d6[0]:
                    best_d6 = (sc, pos, c, float(_d6np.mean(rcs)), float(_d6np.mean(drs)))

            d6_touched = False
            if best_d6 is not None:
                sc, pos, chal, mr, mdr = best_d6
                re_top = [L[pos], L[0]] + [L[j] for j in range(1, len(L)) if j != pos]
                assert _d6c.Counter(re_top) == _d6c.Counter(L) and formula(re_top[0]) == fl
                d6_touched = True
                fired_d6.append(dict(mid=m, stage="d6_4x_meanz", rank=pos + 1, lib=round(lm, 4), mean_dz=round(sc, 4), mean_raw=round(mr, 4), mean_dr=round(mdr, 4)))
                new_smiles.append(";".join(re_top + cs[25:]))
                continue

            # --- STAGE B: 4PX_Ovf (Codex binding x_mode="mean", strictly ICE-blind & sticky unmoved!) ---
            c2_touched = (m in c2_touched_mids)
            _id_m = ice_map.get(m, {{}})
            _gd_m = gl_map.get(m, {{}})
            _has_ice = any(v is not None for v in _id_m.values()) if isinstance(_id_m, dict) else False
            _has_gl = any(v is not None for v in _gd_m.values()) if isinstance(_gd_m, dict) else False
            eligible_4px = (not c2_touched) and (not d6_touched) and (not _has_ice) and (not _has_gl)

            best_ovf = None
            if eligible_4px:
                for pos in range(1, min(_OVF_TOP_K, len(L))):
                    c = L[pos]
                    if c in _D6_BAD or c == lead or formula(c) != fl:
                        continue
                    zc4 = [z.get(c, _d6math.nan) for z in zs_4]
                    zcx = [z.get(c, _d6math.nan) for z in zs_x]
                    if any(not _d6math.isfinite(v) for v in zc4 + zcx):
                        continue
                    dz4 = [v - z[lead] for v, z in zip(zc4, zs_4)]
                    dzx = [v - z[lead] for v, z in zip(zcx, zs_x)]
                    if not (
                        all(v > 0.0 for v in dz4)
                        and float(_d6np.mean(dz4)) >= _OVF_MIN_4P_MEAN_DZ
                        and all(v > 0.0 for v in dzx)
                        and float(_d6np.mean(dzx)) > _OVF_MIN_X_MEAN_DZ
                    ):
                        continue
                    kc = key(c)
                    if kc is None or kc == kl:
                        continue
                    sc = 0.5 * float(_d6np.mean(dz4)) + 0.5 * float(_d6np.mean(dzx))
                    if best_ovf is None or sc > best_ovf[0]:
                        best_ovf = (sc, pos, c, float(_d6np.mean(dz4)), float(_d6np.mean(dzx)))

            if best_ovf is not None:
                if _has_ice or _has_gl:
                    n_4px_touch_ice_gl += 1
                sc, pos, chal, mdz4, mdzx = best_ovf
                re_top = [L[pos], L[0]] + [L[j] for j in range(1, len(L)) if j != pos]
                assert _d6c.Counter(re_top) == _d6c.Counter(L) and formula(re_top[0]) == fl
                fired_ovf.append(dict(mid=m, stage="4px_ovf_mean", rank=pos + 1, lib=round(lm, 4), sc=round(sc, 4), mean_dz4=round(mdz4, 4), mean_dzx=round(mdzx, 4)))
                new_smiles.append(";".join(re_top + cs[25:]))
            else:
                new_smiles.append(";".join(cs))

        out_df = sub_df.copy()
        out_df["smiles"] = new_smiles
        assert len(out_df) == len(sub_df) and list(out_df["molecule_id"]) == list(sub_df["molecule_id"])
        for _a, _b in zip(sub_df["smiles"], out_df["smiles"]):
            _la, _lb = _a.split(";"), _b.split(";")
            if _d6c.Counter(_la) != _d6c.Counter(_lb):
                n_order_mismatch += 1
            assert 1 <= len(_lb) <= 25 and _d6c.Counter(_la) == _d6c.Counter(_lb)
            if _a != _b:
                assert len(set(_lb)) == len(_lb) and all(_lb)

        rec.update(
            n_models=int(st["n_models"]),
            n_mols_scored=int(st["n_mols_scored"]),
            n_scored_per_model=n_scored_per_model,
            n_nan_scores=int(n_nan_scores),
            n_unscored_current_cands=int(n_unscored_current_cands),
            n_skipped_missing_lead=int(n_skipped_missing_lead),
            n_4px_touch_ice_gl=int(n_4px_touch_ice_gl),
            n_dup_cands=int(n_dup_cands),
            n_order_mismatch=int(n_order_mismatch),
            n_lib_guarded=int(n_lib_guarded),
            parse_s=st["parse_s"],
            score_s=st["total_s"],
            elapsed_s=round(_d6time.time() - t0, 2),
        )
        assert n_4px_touch_ice_gl == 0 and n_order_mismatch == 0

        if not _D6_IS_RERUN:
            # Codex Round-2 smoke gates (all 12 mols scored across all 4 models, 0 NaN, 0 S31, 0 ICE/GL touch!)
            assert int(st["n_models"]) == 4 and rec["n_s31_models"] == 0
            assert int(st["n_mols_scored"]) == 12, f"Expected 12 mols scored in smoke: {{st}}"
            assert all(v == 12 for v in n_scored_per_model.values()), f"Incomplete per-model smoke scoring: {{n_scored_per_model}}"
            assert n_nan_scores == 0 and n_order_mismatch == 0 and n_4px_touch_ice_gl == 0
            out_df.to_csv(_D6_WORK / "s31a_d6_ovf_dryrun.csv", index=False)
            rec.update(
                status="commit_dryrun_ok",
                would_fire_d6=len(fired_d6),
                would_fire_ovf=len(fired_ovf),
                fired_d6_sample=fired_d6[:15],
                fired_ovf_sample=fired_ovf[:15],
                rank1_changed=0,
                submission_sha256=orig_sha,
            )
            return rec

        total_fired = len(fired_d6) + len(fired_ovf)
        if total_fired == 0:
            rec.update(status="applied_no_fire", rank1_changed=0, n_fired_d6=0, n_fired_ovf=0, submission_sha256=orig_sha)
            return rec

        sub_df.to_csv(_D6_WORK / "submission_pre_s31a_d6_ovf.csv", index=False)
        tmp_p = _D6_WORK / "submission.s31a_d6_ovf.tmp.csv"
        out_df.to_csv(tmp_p, index=False)
        assert _d6pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(out_df)
        tmp_p.replace(sub_path)
        out_sha = _d6hash.sha256(sub_path.read_bytes()).hexdigest()
        rec.update(
            status="applied",
            rank1_changed=total_fired,
            n_fired_d6=len(fired_d6),
            n_fired_ovf=len(fired_ovf),
            fired_d6_sample=fired_d6[:20],
            fired_ovf_sample=fired_ovf[:20],
            submission_sha256=out_sha,
        )
        return rec
    except Exception as _exc:
        rec["status"] = "preserved_existing_submission_after_error"
        rec["error"] = f"{{type(_exc).__name__}}: {{_exc}}"
        rec["traceback"] = _d6tb.format_exc()[-1500:]
        rec["submission_sha256"] = orig_sha
        if not _D6_IS_RERUN:
            _D6_REC_PATH.write_text(_d6json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
            raise
        return rec
    finally:
        _D6_REC_PATH.write_text(_d6json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S31a-4xXPhys-D6-OVF RECEIPT]", _d6json.dumps(rec, sort_keys=True), flush=True)


if __name__ != "_s31a_unit_test":
    _run_s31a_4xphys_d6_ovf()
'''


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SLATES_SHA, "cv50_slates SHA mismatch!"
    ast.parse(OUTER_CELL_42_S31A)

    nb_0531 = json.loads(SRC_0531_NB.read_text(encoding="utf-8"))
    nb_s28b = json.loads(S28B_NB.read_text(encoding="utf-8"))
    meta_s29b = json.loads(S29B_META.read_text(encoding="utf-8"))

    orig_s28b_cells = ["".join(c.get("source", [])) for c in nb_s28b["cells"]]
    assert len(orig_s28b_cells) == 44
    assert orig_s28b_cells[7] == "".join(nb_0531["cells"][7].get("source", []))
    assert orig_s28b_cells[37] == "".join(nb_0531["cells"][37].get("source", []))

    # Patch ONLY Outer[7], Outer[37], Outer[42] — ALL OTHER 41 OUTER CELLS 100% BYTE-IDENTICAL TO S28b (0.531)!
    c7_s31a = patch_outer_cell_7_s31a_b2subproc(orig_s28b_cells[7])
    c37_s31a, _ = patch_outer_cell_37_s31a_a1_r2d2dnx(orig_s28b_cells[37])

    nb_s28b["cells"][7]["source"] = [l + "\n" for l in c7_s31a.splitlines()]
    nb_s28b["cells"][37]["source"] = [l + "\n" for l in c37_s31a.splitlines()]
    nb_s28b["cells"][42]["source"] = [l + "\n" for l in OUTER_CELL_42_S31A.splitlines()]

    for idx in range(44):
        if idx in (7, 37, 42):
            continue
        assert "".join(nb_s28b["cells"][idx].get("source", [])) == orig_s28b_cells[idx], f"Outer cell {idx} mutated!"

    for cell in nb_s28b["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst_nb = DST_DIR / DST_NB_NAME
    dst_nb.write_text(json.dumps(nb_s28b, indent=1), encoding="utf-8")

    out_meta = dict(meta_s29b)
    out_meta["id"] = KERNEL_ID
    out_meta["title"] = KERNEL_TITLE
    out_meta["code_file"] = DST_NB_NAME
    out_meta["is_private"] = True
    out_meta["enable_gpu"] = True
    out_meta["enable_tpu"] = False
    out_meta["enable_internet"] = False
    ds = list(out_meta["dataset_sources"])
    if NEW_S22_DATASET not in ds:
        ds.append(NEW_S22_DATASET)
    assert len(ds) == 27 and all("s31" not in x.lower() for x in ds), f"Unexpected datasets: {ds}"
    out_meta["dataset_sources"] = ds
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")

    rec = dict(
        kernel_id=KERNEL_ID,
        title=KERNEL_TITLE,
        base="S30a (verified GREEN 2-subproc B2 + A1 + D6 on sanpier 0.531)",
        codex_r2_status="CONDITIONAL_APPROVE_ALL_EDITS_APPLIED",
        n_s31_models=0,
        patched_outer_cells=[7, 37, 42],
        patched_frozen_cells=[34, 40],
        n_outer_cells=len(nb_s28b["cells"]),
        n_datasets=len(out_meta["dataset_sources"]),
        staged_nb=str(dst_nb),
        staged_sha256=sha256_file(dst_nb),
    )
    (DST_DIR / "stage_manifest.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SLATES_SHA
    print("=== S31a STAGED OK ===", json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
