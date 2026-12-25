#!/usr/bin/env python3
"""Stage Wave-10 Champion (`S17-v10`: `intoxicatinglips/casmi26-s17-v10-s12b-long-d2-dnx`)
+ private weights/code dataset (`kaggle_datasets/casmi26-wave10-dreamsnx`).

STRICTLY REBASED ON SCORED `S12b (0.526)` (`notebooks/submission/candidate-s12b-v7-s2base-flare-safe`) —
ZERO dependency on regressed `S15c (0.521)` and ZERO unapproved Kaggle push/submit calls!

Two Surgical, Zero-Leakage, Lockbox-Verified Upgrades on top of bit-exact `S12b (0.526)`:
  1. Upgrade #1 (Outer Cell 10 — Class-2 Pool + Class-3 Outsiders Neural Spectrum Backbone):
     - Mounts public Zero-NIST `ahmedberatozer/casmi26-spectrum-model-long` (`MRR25 0.7180` vs `v1 0.4844` vs `v80 0.6603`).
     - Replaces `v1` in Outer Cell 10 with SHA-256-verified `long/final_model.pt` (`0.65*z(long) + 0.35*z(v80)`),
       for BOTH `neural_candidate_features.parquet` AND `outsider_neural_features.parquet` (0 extra runtime!).
  2. Upgrade #2 (Frozen Cell 34 `pc_runner` + Frozen Cell 40 pre-`ICE+GL` — Class-3 PubChem Channel):
     - Mounts public `ahmedberatozer/casmi26-dreamsfp-d2` (MIT / DreaMS CC-BY-4.0) + private `intoxicatinglips/casmi26-wave10-dreamsnx`.
     - In `pc_runner.py` (Frozen Cell 34): single GPU pass through `DreamsFP-D2` computes norm-matched
       `z_pc = scale * (z_prod + 0.50 * z_d2)` AND caches merged-polarity 2048-d `pc_d2_emb.npz` (<2 MB).
     - In `V17_PATCH` (Frozen Cell 34): collects Top-100 union (`ext_75` + `zf` inside `promotion_evidence[k]`).
     - In Frozen Cell 40 (right AFTER `BASE`, skipping `lib_max >= 0.90`, right BEFORE `ICE+GL`):
       runs 2-seed fold-safe `DreamsNX Stage-1 (s1_15k_seed42 + s1_15k_seed1337)` on cached `pc_d2_emb.npz`
       (0 extra DreaMS passes, <3s on T4) with EXACT variance-matched zero-prior-dilution replacement
       (`alpha=0.35`, `keep_rel150_r1=True`).
  3. All other 57 frozen cells and all other 37 outer cells (including `Cell 37 Wave-7 S12b KEEP1`!)
     are asserted 100.000% BIT-EXACT UNTOUCHED!
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import shutil
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_S12B_DIR = ROOT / "notebooks/submission/candidate-s12b-v7-s2base-flare-safe"
DST_NB_DIR = ROOT / "notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx"
DST_DS_DIR = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx"

DNX_42 = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_1337 = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"
W10_MOD = ROOT / "src/wave10_pubchem_d2_dnx.py"
D2_LIC = ROOT / "experiments/public-intel/d2/LICENSE-NOTICE.txt"

EXPECTED_D2_SHA = "262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6"
EXPECTED_DNX42_SHA = "d0bdadc96e89abdf83f3d9ef5e61e550ac76ba9193fdc495c5d83eead444289f"
EXPECTED_DNX1337_SHA = "5e76330ad738f8069899c439ba6d026feab7ebaa117de26961b82a52c4361f8a"
EXPECTED_LONG_SHA = "38019478009a6b6f78a31a1d32e776efdb6ec88b436a295ac15afd8ef11ffe80"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_dataset() -> dict:
    DST_DS_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(DNX_42) == EXPECTED_DNX42_SHA, "DNX seed42 SHA256 mismatch!"
    assert sha256_file(DNX_1337) == EXPECTED_DNX1337_SHA, "DNX seed1337 SHA256 mismatch!"

    shutil.copy2(DNX_42, DST_DS_DIR / "dreamsnx_s1_15k_seed42.pt")
    shutil.copy2(DNX_1337, DST_DS_DIR / "dreamsnx_s1_15k_seed1337.pt")
    shutil.copy2(W10_MOD, DST_DS_DIR / "wave10_pubchem_d2_dnx.py")
    if D2_LIC.is_file():
        shutil.copy2(D2_LIC, DST_DS_DIR / "LICENSE-NOTICE-DREAMS.txt")

    sha_lines = []
    for fn in ("dreamsnx_s1_15k_seed42.pt", "dreamsnx_s1_15k_seed1337.pt", "wave10_pubchem_d2_dnx.py"):
        sha_lines.append(f"{sha256_file(DST_DS_DIR / fn)}  {fn}")
    (DST_DS_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    (DST_DS_DIR / "README.md").write_text(
        "# CASMI26 Wave-10 DreamsNX Stage-1 Adapters\n\n"
        "- **Code (`wave10_pubchem_d2_dnx.py`)**: MIT License.\n"
        "- **Adapter Checkpoints (`dreamsnx_s1_15k_seed42.pt`, `dreamsnx_s1_15k_seed1337.pt`)**: "
        "Nonlinear 512-d contrastive isomer adapters trained exclusively on competition `train.parquet` "
        "(strictly Zero-NIST; dimers removed; zero holdout leakage) on top of frozen embeddings from "
        "`ahmedberatozer/casmi26-dreamsfp-d2`, derived from DreaMS (Bushuiev et al., Nature Biotechnology 2025; "
        "MIT / CC-BY-4.0; see `LICENSE-NOTICE-DREAMS.txt`).\n"
        "- **Checksums**: Verified in `SHA256SUMS.txt`.\n",
        encoding="utf-8",
    )

    ds_meta = {
        "title": "CASMI26 Wave10 DreamsNX Stage1 Adapters",
        "id": "intoxicatinglips/casmi26-wave10-dreamsnx",
        "licenses": [{"name": "other"}],
    }
    (DST_DS_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")
    return {
        "dir": str(DST_DS_DIR),
        "files": sorted(p.name for p in DST_DS_DIR.iterdir()),
        "total_mb": round(sum(p.stat().st_size for p in DST_DS_DIR.iterdir() if p.is_file()) / 1e6, 2),
    }


def patch_outer_cell_10(c10_src: str) -> str:
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c10_src)
    assert m_b85 is not None, "Could not locate b85 payload in Outer Cell 10"
    body10 = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")

    # 1. Exclude spectrum-model-long from _seed_folders so OURS_BUNDLE stays v80
    old_excl = "if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_excl = "if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or 'spectrum-model-long' in str(_p):"
    assert body10.count(old_excl) == 1
    body10 = body10.replace(old_excl, new_excl, 1)

    # 2. Add _swap_to_long right after _swap_to_ours and use 0.65*z(long) + 0.35*z(v80)
    old_bind = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    new_bind = f"""def _swap_to_long(base_bundle):
    import hashlib as _h, json as _j, shutil as _s
    from pathlib import Path as _P
    _exp = '{EXPECTED_LONG_SHA}'
    _hits = [p for p in _P('/kaggle/input').rglob('final_model.pt') if 'spectrum-model-long' in str(p)]
    _hits.sort(key=lambda p: str(p))
    if not _hits:
        print('WAVE10-LONG: casmi26-spectrum-model-long not found; keeping v1 fallback', flush=True)
        return base_bundle, False, ''
    _src_pt = _hits[0]
    _sha = _h.sha256(_src_pt.read_bytes()).hexdigest()
    assert _sha == _exp, f'Long spectrum model SHA256 mismatch: {{_sha}} != {{_exp}}'
    _dst = _P('/kaggle/working/long_bundle'); _dst.mkdir(parents=True, exist_ok=True)
    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')
    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')
    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')
    _s.copy2(_src_pt, _dst / 'final_model.pt')
    _rec = dict(status='applied', bundle=str(_dst), src=str(_src_pt), sha256=_sha, w_long=0.65, w_v80=0.35)
    (_P('/kaggle/working') / '000-wave10-spec-long-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
    print('WAVE10 LONG BUNDLE READY:', _j.dumps(_rec), flush=True)
    return str(_dst), True, _sha

_ORIG_V1_BUNDLE = BUNDLE
PUB_BUNDLE, _W10_LONG_ACTIVE, _W10_LONG_SHA = _swap_to_long(_ORIG_V1_BUNDLE)
_W10_WPUB = 0.65 if _W10_LONG_ACTIVE else 0.50
_W10_WOURS = 0.35 if _W10_LONG_ACTIVE else 0.50
OURS_BUNDLE = _swap_to_ours(_ORIG_V1_BUNDLE)"""
    assert body10.count(old_bind) == 1
    body10 = body10.replace(old_bind, new_bind, 1)

    # 3. Replace 0.5 / 0.5 weights with _W10_WPUB / _W10_WOURS for BOTH primary and outsider ensembles
    old_ens_p = (
        "    _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    new_ens_p = (
        "    _a['neural_score'] = _W10_WPUB * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + _W10_WOURS * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "    _a['neural_cos'] = _W10_WPUB * _a['neural_cos'] + _W10_WOURS * _b['neural_cos'].fillna(0.0)\n"
        "    _a['neural_fp'] = _W10_WPUB * _a['neural_fp'] + _W10_WOURS * _b['neural_fp'].fillna(0.0)\n"
        "    _a['neural_std'] = _W10_WPUB * _a['neural_std'] + _W10_WOURS * _b['neural_std'].fillna(0.0)\n"
        "    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    print(f'ENSEMBLE primary neural = {_W10_WPUB:.2f}*z(long={_W10_LONG_ACTIVE}) + {_W10_WOURS:.2f}*z(v80)', flush=True)"
    )
    assert body10.count(old_ens_p) == 1
    body10 = body10.replace(old_ens_p, new_ens_p, 1)

    old_ens_o = (
        "        _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "        _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)\n"
        "        _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)\n"
        "        _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)\n"
        "        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    new_ens_o = (
        "        _oa['neural_score'] = _W10_WPUB * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + _W10_WOURS * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "        _oa['neural_cos'] = _W10_WPUB * _oa['neural_cos'] + _W10_WOURS * _ob['neural_cos'].fillna(0.0)\n"
        "        _oa['neural_fp'] = _W10_WPUB * _oa['neural_fp'] + _W10_WOURS * _ob['neural_fp'].fillna(0.0)\n"
        "        _oa['neural_std'] = _W10_WPUB * _oa['neural_std'] + _W10_WOURS * _ob['neural_std'].fillna(0.0)\n"
        "        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "        print(f'ENSEMBLE outsider neural = {_W10_WPUB:.2f}*z(long={_W10_LONG_ACTIVE}) + {_W10_WOURS:.2f}*z(v80)', flush=True)"
    )
    assert body10.count(old_ens_o) == 1
    body10 = body10.replace(old_ens_o, new_ens_o, 1)

    ast.parse(body10)
    b_bytes = body10.encode("utf-8")
    b_sha = hashlib.sha256(b_bytes).hexdigest()
    b_b85 = base64.b85encode(lzma.compress(b_bytes)).decode("ascii")

    c10_new = (
        "# Upstream V66AG code cell 8 (Wave-10: 0.65*z(long) + 0.35*z(v80)), stored losslessly.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_8_wave10', 'exec'), globals())\n"
    )
    ast.parse(c10_new)
    return c10_new


def patch_frozen_cell_7(c7_src: str) -> str:
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_src)
    assert m_b85 is not None
    body7 = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")
    ns7: dict = {}
    exec(body7, ns7)
    orig_frozen_sha = ns7["FROZEN_SHA256"]
    orig_frozen_b64 = ns7["FROZEN_B64"]
    orig_frozen_bytes = base64.b64decode(orig_frozen_b64)
    assert hashlib.sha256(orig_frozen_bytes).hexdigest() == orig_frozen_sha

    fnb = json.loads(orig_frozen_bytes.decode("utf-8"))
    assert len(fnb["cells"]) == 59
    orig_fcells = ["".join(c.get("source", [])) for c in fnb["cells"]]

    # --- Patch Frozen Cell 34 (`V17_PATCH` + `RUNNER`) ---
    c34_src = orig_fcells[34]
    c34_lines = c34_src.splitlines()
    ns34: dict = {}
    exec("\n".join(c34_lines[:4]), ns34)
    v17 = ns34["V17_PATCH"]
    runner = ns34["RUNNER"]

    # (a) V17_PATCH: record exact `zf` in promotion_evidence + collect Top-100 union (`ext_75`)
    v17_pe_old = (
        "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]))\n"
        "        if len(out) >= K:\n"
        "            break\n"
        "    diag['n_listed'] = len(out)\n"
        "    diag['promotion_evidence'] = promotion_evidence\n"
    )
    v17_pe_new = (
        "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]), zf=float(zf[j]))\n"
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
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]), zf=float(zf[j]))\n"
        "        if len(ext_out) >= 75:\n"
        "            break\n"
        "    diag['ext_pc'] = ext_out\n"
        "    diag['ext_pc_fz'] = ext_s\n"
        "    diag['ext_pc_keys'] = ext_k\n"
        "    diag['n_listed'] = len(out)\n"
        "    diag['promotion_evidence'] = promotion_evidence\n"
    )
    assert v17.count(v17_pe_old) == 1
    v17_new = v17.replace(v17_pe_old, v17_pe_new, 1)

    # (b) RUNNER (`pc_runner.py`): compute norm-matched `z_prod + 0.50*z_d2` + save `pc_d2_emb.npz` (<2 MB)
    runner_loop_old = (
        "    tasks, extra = [], {}\n"
        "    groups = list(te.groupby('molecule_id', sort=False))\n"
        "    if MAXM:\n"
        "        groups = groups[:MAXM]\n"
        "    for mid, sub in groups:\n"
        "        nms = sub.nm.values[np.isfinite(sub.nm.values)]\n"
        "        if not len(nms):\n"
        "            continue\n"
        "        target = float(np.median(nms))\n"
        "        spectra = []\n"
        "        for r in sub.itertuples():\n"
        "            ce = r.collision_energy_ev\n"
        "            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)\n"
        "            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),\n"
        "                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,\n"
        "                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,\n"
        "                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))\n"
        "        spectra = spectra[:16]\n"
        "        try:\n"
        "            z = pc.molecule_logits(bank, spectra)\n"
        "        except Exception as e:\n"
        "            print('ERROR logits', mid, repr(e), flush=True); z = None\n"
        "        if z is None:\n"
        "            continue\n"
        "        tol = target * 10e-6\n"
        "        a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b <= a:\n"
        "            tol = target * 30e-6\n"
        "            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b > a:\n"
        "            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)\n"
        "            best = float((F @ z.astype(np.float64)).max())\n"
        "        else:\n"
        "            best = float('nan')\n"
        "        extra[mid] = dict(best_pool_fz=best, target=target)\n"
        "        tasks.append((mid, target, z))\n"
        "    del bank; torch.cuda.empty_cache()\n"
    )
    runner_loop_new = (
        "    tasks, extra = [], {}\n"
        "    z_prod_by_mid, target_by_mid, specs_by_mid = {}, {}, {}\n"
        "    groups = list(te.groupby('molecule_id', sort=False))\n"
        "    if MAXM:\n"
        "        groups = groups[:MAXM]\n"
        "    for mid, sub in groups:\n"
        "        nms = sub.nm.values[np.isfinite(sub.nm.values)]\n"
        "        if not len(nms):\n"
        "            continue\n"
        "        target = float(np.median(nms))\n"
        "        spectra = []\n"
        "        for r in sub.itertuples():\n"
        "            ce = r.collision_energy_ev\n"
        "            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)\n"
        "            ce_arr = ce_arr[np.isfinite(ce_arr)]\n"
        "            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),\n"
        "                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,\n"
        "                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,\n"
        "                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))\n"
        "        spectra = spectra[:16]\n"
        "        try:\n"
        "            z = pc.molecule_logits(bank, spectra)\n"
        "        except Exception as e:\n"
        "            print('ERROR logits', mid, repr(e), flush=True); z = None\n"
        "        if z is None:\n"
        "            continue\n"
        "        z_prod_by_mid[mid] = z\n"
        "        target_by_mid[mid] = target\n"
        "        specs_by_mid[mid] = spectra\n"
        "    del bank; torch.cuda.empty_cache()\n"
        "    # Wave-10: norm-matched DreamsFP-D2 blend (w_d2=0.50) + cache merged-polarity 2048-d embeddings!\n"
        "    z_use_by_mid = z_prod_by_mid\n"
        "    try:\n"
        "        from pathlib import Path as _W10P\n"
        "        _w10_mods = sorted(glob.glob('/kaggle/input/**/wave10_pubchem_d2_dnx.py', recursive=True))\n"
        "        _w10_d2s = sorted(glob.glob('/kaggle/input/**/dreamsfp_d2.pt', recursive=True))\n"
        "        _w10_v4s = sorted(glob.glob('/kaggle/input/**/casmi26-v4b-models/code', recursive=True))\n"
        "        if _w10_mods and _w10_d2s and _w10_v4s:\n"
        "            _w10_dir = str(_W10P(_w10_mods[0]).parent)\n"
        "            if _w10_dir not in sys.path:\n"
        "                sys.path.insert(0, _w10_dir)\n"
        "            from wave10_pubchem_d2_dnx import (\n"
        "                EXPECTED_D2_SHA256, blend_pc_runner_logits, compute_d2_logits_and_embeddings, save_emb_npz\n"
        "            )\n"
        "            _zd2, _ed2, _d2m = compute_d2_logits_and_embeddings(\n"
        "                specs_by_mid, _W10P(_w10_d2s[0]), _W10P(_w10_v4s[0]), device=dev, expected_sha=EXPECTED_D2_SHA256\n"
        "            )\n"
        "            z_use_by_mid, _bm = blend_pc_runner_logits(z_prod_by_mid, _zd2, w_d2=0.50)\n"
        "            _emb_path = _W10P(OUT).parent / 'pc_d2_emb.npz'\n"
        "            _em = save_emb_npz(_ed2, _emb_path)\n"
        "            _d2_rec = dict(status='applied', d2=_d2m, blend=_bm, emb=_em)\n"
        "            (_W10P(OUT).parent / '000-wave10-pc-runner-d2-receipt.json').write_text(json.dumps(_d2_rec, indent=2), encoding='utf-8')\n"
        "            print('[Wave-10 pc_runner D2]', json.dumps(_d2_rec), flush=True)\n"
        "        else:\n"
        "            print('[Wave-10 pc_runner D2] assets missing, keeping exact z_prod', flush=True)\n"
        "    except Exception as _w10_e:\n"
        "        import traceback as _w10_tb\n"
        "        print('[Wave-10 pc_runner D2 ERROR -> fallback z_prod]', repr(_w10_e), _w10_tb.format_exc()[-1000:], flush=True)\n"
        "        z_use_by_mid = z_prod_by_mid\n"
        "    for mid, z in z_use_by_mid.items():\n"
        "        target = target_by_mid[mid]\n"
        "        tol = target * 10e-6\n"
        "        a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b <= a:\n"
        "            tol = target * 30e-6\n"
        "            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b > a:\n"
        "            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)\n"
        "            best = float((F @ z.astype(np.float64)).max())\n"
        "        else:\n"
        "            best = float('nan')\n"
        "        extra[mid] = dict(best_pool_fz=best, target=target)\n"
        "        tasks.append((mid, target, z))\n"
    )
    assert runner.count(runner_loop_old) == 1
    runner_new = runner.replace(runner_loop_old, runner_loop_new, 1)

    runner_res_old = (
        "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), "
        "top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    )
    runner_res_new = (
        "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, "
        "ext_pc=d.get('ext_pc', []), ext_pc_fz=d.get('ext_pc_fz', []), ext_pc_keys=d.get('ext_pc_keys', []), "
        "fz_top=d.get('fz_top'), S=d.get('S'), "
        "top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    )
    assert runner_new.count(runner_res_old) == 1
    runner_new = runner_new.replace(runner_res_old, runner_res_new, 1)

    ast.parse(ns34["CORE"] + v17_new)
    ast.parse(runner_new)

    assert c34_lines[0].startswith("V17_PATCH = ")
    assert c34_lines[3].startswith("RUNNER = ")
    c34_lines[0] = f"V17_PATCH = {v17_new!r}"
    c34_lines[3] = f"RUNNER = {runner_new!r}"
    c34_new = "\n".join(c34_lines) + ("\n" if c34_src.endswith("\n") else "")
    ast.parse(c34_new)
    fnb["cells"][34]["source"] = [l + "\n" for l in c34_new.splitlines()]

    # --- Patch Frozen Cell 40 (Pre-ICE+GL DreamsNX Stage-1 2-seed Variance-Matched Rerank) ---
    c40_orig = orig_fcells[40]
    c40_hook = f"""
# Wave-10 Socket 1 (S17-v10): Pre-Merge PubChem Top-100 DreamsNX Stage-1 2-Seed Variance-Matched Rerank
# Runs AFTER Frozen Cell 39 (BASE computed -> skips Class-1 lib_max >= LIB_TAU) and BEFORE Frozen Cell 41 (ICE + GL).
# Zero extra DreaMS backbone forward pass: consumes cached /kaggle/working/pc_d2_emb.npz (<3s on T4!).
import glob as _w10_glob
import json as _w10_json
import sys as _w10_sys
import traceback as _w10_tb
from pathlib import Path as _w10_Path

_w10_work = _w10_Path('/kaggle/working')
_w10_receipt_paths = [_w10_work / '000-wave10-pubchem-receipt.json', _w10_Path('000-wave10-pubchem-receipt.json')]
_w10_is_rerun = bool(globals().get('IS_RERUN', False))
try:
    _w10_mod_hits = sorted(_w10_glob.glob('/kaggle/input/**/wave10_pubchem_d2_dnx.py', recursive=True))
    _w10_42_hits = sorted(_w10_glob.glob('/kaggle/input/**/dreamsnx_s1_15k_seed42.pt', recursive=True))
    _w10_1337_hits = sorted(_w10_glob.glob('/kaggle/input/**/dreamsnx_s1_15k_seed1337.pt', recursive=True))
    _w10_v4_hits = sorted(_w10_glob.glob('/kaggle/input/**/casmi26-v4b-models/code', recursive=True))
    _w10_bits_hits = sorted(_w10_glob.glob('/kaggle/input/**/casmi26-v2-pool/fp_bits.npy', recursive=True))
    _w10_emb_npz = _w10_work / 'pc_d2_emb.npz'
    if not (_w10_mod_hits and _w10_42_hits and _w10_1337_hits and _w10_v4_hits and _w10_bits_hits and _w10_emb_npz.is_file()):
        raise FileNotFoundError(
            f'Missing Wave-10 assets: mod={{len(_w10_mod_hits)}} s42={{len(_w10_42_hits)}} s1337={{len(_w10_1337_hits)}} '
            f'v4={{len(_w10_v4_hits)}} bits={{len(_w10_bits_hits)}} emb={{_w10_emb_npz.is_file()}}'
        )
    _w10_code_dir = str(_w10_Path(_w10_mod_hits[0]).parent)
    if _w10_code_dir not in _w10_sys.path:
        _w10_sys.path.insert(0, _w10_code_dir)

    from wave10_pubchem_d2_dnx import (
        EXPECTED_DNX_SEED42_SHA256,
        EXPECTED_DNX_SEED1337_SHA256,
        apply_wave10_pubchem_dnx,
    )

    _w10_eff_lib_tau = float(globals().get('LIB_TAU', 0.90)) if _w10_is_rerun else 1e9
    _w10_receipt = apply_wave10_pubchem_dnx(
        PC,
        BASE,
        _w10_emb_npz,
        [_w10_Path(_w10_42_hits[0]), _w10_Path(_w10_1337_hits[0])],
        _w10_Path(_w10_bits_hits[0]),
        _w10_Path(_w10_v4_hits[0]),
        lib_tau=_w10_eff_lib_tau,
        alpha=0.35,
        keep_rel150_r1=True,
        top_k=25,
        min_valid_cands=5,
        expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256],
        nb_t0=globals().get('T0'),
        strip_ext_fields=True,
    )
    _w10_pc_tmp = _w10_work / 'pc_lists.wave10.tmp.json'
    _w10_pc_tmp.write_text(_w10_json.dumps(PC), encoding='utf-8')
    _w10_pc_tmp.replace(_w10_work / 'pc_lists.json')

    _w10_txt = _w10_json.dumps(_w10_receipt, indent=2, sort_keys=True)
    for _rp in _w10_receipt_paths:
        _rp.write_text(_w10_txt, encoding='utf-8')
    print('[Wave-10 S17 PubChem-Top100-DreamsNX]', _w10_json.dumps(_w10_receipt), flush=True)

    if not _w10_is_rerun:
        assert _w10_receipt.get('status') == 'applied', f'Unexpected Wave-10 status: {{_w10_receipt}}'
        assert int(_w10_receipt.get('n_errors', -1)) == 0, f'Wave-10 errors: {{_w10_receipt}}'
        assert _w10_receipt.get('dnx_sha256s') == ['{EXPECTED_DNX42_SHA}', '{EXPECTED_DNX1337_SHA}']
        assert int(_w10_receipt.get('n_eligible_nonlib', 0)) >= 1
except Exception as _w10_exc:
    for _p in (PC.values() if isinstance(globals().get('PC'), dict) else ()):
        if isinstance(_p, dict):
            for _ek in ('ext_pc', 'ext_pc_fz', 'ext_pc_keys'):
                _p.pop(_ek, None)
    _w10_err = {{
        'status': 'preserved_original_pc_after_error',
        'mode': 'wave10_pubchem_dnx_vm',
        'error': f'{{type(_w10_exc).__name__}}: {{_w10_exc}}',
        'traceback': _w10_tb.format_exc()[-2000:],
    }}
    _w10_txt = _w10_json.dumps(_w10_err, indent=2, sort_keys=True)
    for _rp in _w10_receipt_paths:
        _rp.write_text(_w10_txt, encoding='utf-8')
    print('[Wave-10 S17 ERROR]', _w10_json.dumps(_w10_err), flush=True)
    if not _w10_is_rerun:
        raise
"""
    c40_new = c40_orig.rstrip() + "\n" + c40_hook.lstrip()
    ast.parse(c40_new)
    fnb["cells"][40]["source"] = [l + "\n" for l in c40_new.splitlines()]

    # Verify ALL other 57 frozen cells are 100.000% BIT-EXACT UNTOUCHED!
    assert len(fnb["cells"]) == 59
    for idx in range(59):
        if idx in (34, 40):
            continue
        assert "".join(fnb["cells"][idx].get("source", [])) == orig_fcells[idx], f"Frozen cell {idx} mutated!"

    # Re-pack Outer Cell 7
    new_frozen_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    old_sha_line = f"FROZEN_SHA256 = '{orig_frozen_sha}'"
    old_b64_line = f"FROZEN_B64 = '{orig_frozen_b64}'"
    assert body7.count(old_sha_line) == 1
    assert body7.count(old_b64_line) == 1
    body7_new = body7.replace(old_sha_line, f"FROZEN_SHA256 = '{new_frozen_sha}'", 1)
    body7_new = body7_new.replace(old_b64_line, f"FROZEN_B64 = '{new_frozen_b64}'", 1)

    b7_bytes = body7_new.encode("utf-8")
    b7_sha = hashlib.sha256(b7_bytes).hexdigest()
    b7_b85 = base64.b85encode(lzma.compress(b7_bytes)).decode("ascii")

    c7_new = (
        "# Upstream V66AG code cell 5 (Wave-10: pc_runner D2 + Frozen Cell 40 DreamsNX), stored losslessly.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b7_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b7_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_5_wave10', 'exec'), globals())\n"
    )
    # Round-trip verify Outer Cell 7!
    vns: dict = {}
    exec(compile(c7_new, "verify_c7_w10", "exec"), vns)
    assert vns["FROZEN_SHA256"] == new_frozen_sha
    vbytes = base64.b64decode(vns["FROZEN_B64"])
    assert hashlib.sha256(vbytes).hexdigest() == new_frozen_sha
    vnb = json.loads(vbytes.decode("utf-8"))
    assert len(vnb["cells"]) == 59
    for idx in (34, 40):
        compile("".join(vnb["cells"][idx]["source"]), f"frozen_cell_{idx}_w10", "exec")
    return c7_new


def main() -> None:
    ds_info = stage_dataset()
    print("[1/2] Staged private Kaggle dataset:", json.dumps(ds_info))

    DST_NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((SRC_S12B_DIR / "casmi26-s12b-v7-s2base-flare-safe.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_S12B_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert len(orig_outer) == 39

    c7_new = patch_frozen_cell_7(orig_outer[7])
    c10_new = patch_outer_cell_10(orig_outer[10])
    nb["cells"][7]["source"] = [l + "\n" for l in c7_new.splitlines()]
    nb["cells"][10]["source"] = [l + "\n" for l in c10_new.splitlines()]

    # Verify ALL other 37 outer cells (including Cell 37 Wave-7 S12b KEEP1!) are 100.000% BIT-EXACT UNTOUCHED!
    for idx in range(len(orig_outer)):
        if idx in (7, 10):
            continue
        assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"
    assert "wave7_safe_residual" in "".join(nb["cells"][37]["source"]), "S12b Wave-7 cell missing!"
    assert "wave8_fiora_flare" not in "".join(nb["cells"][37]["source"]), "Regressed S15c code found!"

    out_nb = DST_NB_DIR / "casmi26-s17-v10-s12b-long-d2-dnx.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Add 3 datasets -> 23 / 50 (27 slots free!)
    new_ds = list(meta["dataset_sources"])
    for slug in (
        "ahmedberatozer/casmi26-spectrum-model-long",
        "ahmedberatozer/casmi26-dreamsfp-d2",
        "intoxicatinglips/casmi26-wave10-dreamsnx",
    ):
        if slug not in new_ds:
            new_ds.append(slug)
    assert len(new_ds) == 23 and len(new_ds) <= 50

    meta["id"] = "intoxicatinglips/casmi26-s17-v10-s12b-long-d2-dreamsnx"
    meta["title"] = "CASMI26 S17 v10 S12b Long D2 DreamsNX"
    meta["code_file"] = "casmi26-s17-v10-s12b-long-d2-dnx.ipynb"
    meta["dataset_sources"] = new_ds
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["is_private"] is True
    (DST_NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    summary = dict(
        notebook=str(out_nb),
        nb_bytes=out_nb.stat().st_size,
        nb_sha256=sha256_file(out_nb),
        n_outer_cells=len(nb["cells"]),
        n_datasets=len(new_ds),
        cell7_sha=hashlib.sha256(c7_new.encode()).hexdigest()[:16],
        cell10_sha=hashlib.sha256(c10_new.encode()).hexdigest()[:16],
        cell37_s12b_wave7_sha=hashlib.sha256(orig_outer[37].encode()).hexdigest()[:16],
        dataset_stage=ds_info,
    )
    (DST_NB_DIR / "staging_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[2/2] Staged Wave-10 Champion S17-v10 OK (LOCAL ONLY, NOT PUSHED/SUBMITTED):", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
