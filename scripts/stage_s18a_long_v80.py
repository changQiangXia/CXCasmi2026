#!/usr/bin/env python3
"""Stage `S18a` (`intoxicatinglips/casmi26-s18a-s12b-long-v80`):
Pure Single-Factor Split from `S17-v10` — `S12b (0.526)` + Outer Cell 10 `0.65*z(long) + 0.35*z(v80)` ONLY.

Codex + Claude Phase-1 Strict Invariants (`documents/casmi26-codex-next-candidate-incubation-design-20261206.md`):
  1. Rebased strictly on scored `S12b (0.526)` (`notebooks/submission/candidate-s12b-v7-s2base-flare-safe`).
  2. Modifies ONLY Outer Cell 10 (`38` other outer cells — including Outer Cell 7 Frozen Pipeline and
     Outer Cell 37 Wave-7 KEEP1 — are asserted 100.000% BIT-EXACT UNTOUCHED!).
  3. ZERO modifications to `pc_lists.json`, Frozen Cell 34 (`pc_runner`), Frozen Cell 40, `DreamsFP-D2`,
     or `DreamsNX` (strictly single-factor attribution!).
  4. Mounts ONLY 1 additional public Zero-NIST dataset (`ahmedberatozer/casmi26-spectrum-model-long`) ->
     21 / 50 datasets total, `enable_internet: false`, `enable_gpu: true`, `is_private: true`.
  5. Exposes explicit `S18A_LONG_ARM` (default `True`; overridable via env `S18A_LONG_ARM=0` for bit-exact
     no-op testing) and `S18A_W_LONG = 0.65`:
       - When `S18A_LONG_ARM=False`: executes unmodified `S12b` `0.50*v1 + 0.50*v80` bit-for-bit!
       - When `S18A_LONG_ARM=True`: verifies exact SHA-256 of `spectrum-model-long/final_model.pt`,
         writes `000-s18a-spec-long-receipt.json` (`status='applied'`), and FAILS HARD if missing
         (no silent fallback to `v1` claiming green!).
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
SRC_S12B_DIR = ROOT / "notebooks/submission/candidate-s12b-v7-s2base-flare-safe"
DST_NB_DIR = ROOT / "notebooks/submission/candidate-s18a-s12b-long-v80"
EXPECTED_LONG_SHA = "38019478009a6b6f78a31a1d32e776efdb6ec88b436a295ac15afd8ef11ffe80"
EXPECTED_S12B_NB_SHA = "9dec134684ecddedf3580cc35afeb20ffe347da8b11a69f338f7400a3f59d1ab"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_outer_cell_10(c10_src: str) -> str:
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c10_src)
    assert m_b85 is not None, "Could not locate b85 payload in Outer Cell 10"
    return lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")


def patch_outer_cell_10_s18a(c10_src: str, *, default_arm: bool = True, default_w_long: float = 0.65) -> str:
    body10 = decode_outer_cell_10(c10_src)

    # 1. Exclude spectrum-model-long from _seed_folders so OURS_BUNDLE stays v80
    old_excl = "if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_excl = "if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or 'spectrum-model-long' in str(_p):"
    assert body10.count(old_excl) == 1, f"Expected 1 occurrence of old_excl, got {body10.count(old_excl)}"
    body10 = body10.replace(old_excl, new_excl, 1)

    # 2. Add explicit S18A_LONG_ARM / S18A_W_LONG switches & strict SHA-verified _swap_to_long
    old_bind = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    new_bind = f"""S18A_LONG_ARM = os.environ.get('S18A_LONG_ARM', '{"1" if default_arm else "0"}').strip().lower() not in ('0', 'false', 'no', 'off')
S18A_W_LONG = float(os.environ.get('S18A_W_LONG', '{default_w_long:.4f}'))
assert 0.0 <= S18A_W_LONG <= 1.0, f'Invalid S18A_W_LONG: {{S18A_W_LONG}}'

def _s18a_swap_to_long(base_bundle, input_root='/kaggle/input', work_root='/kaggle/working'):
    import hashlib as _h, json as _j, shutil as _s
    from pathlib import Path as _P
    _exp = '{EXPECTED_LONG_SHA}'
    if not S18A_LONG_ARM:
        _rec = dict(status='disabled_noop', arm=False, bundle=str(base_bundle), w_pub=0.50, w_v80=0.50)
        (_P(work_root) / '000-s18a-spec-long-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
        print('S18A-LONG DISABLED (exact S12b 0.50*v1 + 0.50*v80 no-op)', flush=True)
        return base_bundle, False, ''
    _hits = [p for p in _P(input_root).rglob('final_model.pt') if 'spectrum-model-long' in str(p)]
    _hits.sort(key=lambda p: str(p))
    if not _hits:
        raise FileNotFoundError(
            f'S18A_LONG_ARM=True requires casmi26-spectrum-model-long/final_model.pt under {{input_root}} (no silent v1 fallback allowed!)'
        )
    _src_pt = _hits[0]
    _sha = _h.sha256(_src_pt.read_bytes()).hexdigest()
    assert _sha == _exp, f'S18a long spectrum model SHA256 mismatch: {{_sha}} != {{_exp}}'
    _dst = _P(work_root) / 'long_bundle'
    _dst.mkdir(parents=True, exist_ok=True)
    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')
    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')
    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')
    _s.copy2(_src_pt, _dst / 'final_model.pt')
    _rec = dict(
        status='applied',
        arm=True,
        bundle=str(_dst),
        src=str(_src_pt),
        sha256=_sha,
        w_long=float(S18A_W_LONG),
        w_v80=round(1.0 - float(S18A_W_LONG), 6),
    )
    (_P(work_root) / '000-s18a-spec-long-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
    print('S18A LONG BUNDLE READY:', _j.dumps(_rec), flush=True)
    return str(_dst), True, _sha

_ORIG_V1_BUNDLE = BUNDLE
PUB_BUNDLE, _S18A_LONG_ACTIVE, _S18A_LONG_SHA = _s18a_swap_to_long(_ORIG_V1_BUNDLE)
_S18A_WPUB = float(S18A_W_LONG) if _S18A_LONG_ACTIVE else 0.50
_S18A_WOURS = round(1.0 - float(S18A_W_LONG), 6) if _S18A_LONG_ACTIVE else 0.50
OURS_BUNDLE = _swap_to_ours(_ORIG_V1_BUNDLE)"""
    assert body10.count(old_bind) == 1, f"Expected 1 occurrence of old_bind, got {body10.count(old_bind)}"
    body10 = body10.replace(old_bind, new_bind, 1)

    # 3. Replace 0.5 / 0.5 weights with _S18A_WPUB / _S18A_WOURS for BOTH primary and outsider ensembles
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
        "    _a['neural_score'] = _S18A_WPUB * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + _S18A_WOURS * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "    _a['neural_cos'] = _S18A_WPUB * _a['neural_cos'] + _S18A_WOURS * _b['neural_cos'].fillna(0.0)\n"
        "    _a['neural_fp'] = _S18A_WPUB * _a['neural_fp'] + _S18A_WOURS * _b['neural_fp'].fillna(0.0)\n"
        "    _a['neural_std'] = _S18A_WPUB * _a['neural_std'] + _S18A_WOURS * _b['neural_std'].fillna(0.0)\n"
        "    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    print(f'ENSEMBLE primary neural = {_S18A_WPUB:.2f}*z(long={_S18A_LONG_ACTIVE}) + {_S18A_WOURS:.2f}*z(v80)', flush=True)"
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
        "        _oa['neural_score'] = _S18A_WPUB * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + _S18A_WOURS * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "        _oa['neural_cos'] = _S18A_WPUB * _oa['neural_cos'] + _S18A_WOURS * _ob['neural_cos'].fillna(0.0)\n"
        "        _oa['neural_fp'] = _S18A_WPUB * _oa['neural_fp'] + _S18A_WOURS * _ob['neural_fp'].fillna(0.0)\n"
        "        _oa['neural_std'] = _S18A_WPUB * _oa['neural_std'] + _S18A_WOURS * _ob['neural_std'].fillna(0.0)\n"
        "        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "        print(f'ENSEMBLE outsider neural = {_S18A_WPUB:.2f}*z(long={_S18A_LONG_ACTIVE}) + {_S18A_WOURS:.2f}*z(v80)', flush=True)"
    )
    assert body10.count(old_ens_o) == 1
    body10 = body10.replace(old_ens_o, new_ens_o, 1)

    ast.parse(body10)
    b_bytes = body10.encode("utf-8")
    b_sha = hashlib.sha256(b_bytes).hexdigest()
    b_b85 = base64.b85encode(lzma.compress(b_bytes)).decode("ascii")

    c10_new = (
        "# Upstream V66AG code cell 8 (S18a: pure single-factor 0.65*z(long) + 0.35*z(v80)), stored losslessly.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_8_s18a', 'exec'), globals())\n"
    )
    ast.parse(c10_new)
    return c10_new


def main() -> None:
    src_nb_path = SRC_S12B_DIR / "casmi26-s12b-v7-s2base-flare-safe.ipynb"
    src_sha = sha256_file(src_nb_path)
    assert src_sha == EXPECTED_S12B_NB_SHA, f"S12b source SHA mismatch: {src_sha} != {EXPECTED_S12B_NB_SHA}"

    DST_NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))
    meta = json.loads((SRC_S12B_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert len(orig_outer) == 39, f"Expected 39 outer cells, got {len(orig_outer)}"

    c10_new = patch_outer_cell_10_s18a(orig_outer[10], default_arm=True, default_w_long=0.65)
    nb["cells"][10]["source"] = [l + "\n" for l in c10_new.splitlines()]

    # Strict static invariant: ALL other 38 outer cells (including Cell 7 Frozen Pipeline & Cell 37 Wave-7) are BIT-EXACT!
    for idx in range(len(orig_outer)):
        if idx == 10:
            continue
        assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"

    # Verify ZERO forbidden strings (D2 / DreamsNX / FIORA / Frozen Cell 34/40 patches)
    full_nb_txt = json.dumps(nb)
    for forbidden in ("dreamsfp", "dreamsnx", "wave10_pubchem_d2_dnx", "wave8_fiora_flare", "wave9_", "pc_d2_emb"):
        assert forbidden not in full_nb_txt, f"Forbidden token found in S18a notebook: {forbidden}"
    assert "wave7_safe_residual" in "".join(nb["cells"][37]["source"]), "S12b Wave-7 cell missing!"

    out_nb = DST_NB_DIR / "casmi26-s18a-s12b-long-v80.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Add ONLY 1 public Zero-NIST dataset: ahmedberatozer/casmi26-spectrum-model-long -> 21 / 50 datasets
    new_ds = list(meta["dataset_sources"])
    assert len(new_ds) == 20, f"Expected S12b to have 20 datasets, got {len(new_ds)}"
    long_slug = "ahmedberatozer/casmi26-spectrum-model-long"
    if long_slug not in new_ds:
        new_ds.append(long_slug)
    assert len(new_ds) == 21 and len(new_ds) <= 50

    meta["id"] = "intoxicatinglips/casmi26-s18a-s12b-long-v80"
    meta["title"] = "CASMI26 S18a S12b Long v80"
    meta["code_file"] = "casmi26-s18a-s12b-long-v80.ipynb"
    meta["dataset_sources"] = new_ds
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["is_private"] is True
    (DST_NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    summary = dict(
        candidate="S18a",
        parent="S12b (0.526)",
        parent_nb_sha256=src_sha,
        notebook=str(out_nb),
        nb_bytes=out_nb.stat().st_size,
        nb_sha256=sha256_file(out_nb),
        n_outer_cells=len(nb["cells"]),
        changed_outer_cells=[10],
        n_datasets=len(new_ds),
        added_datasets=[long_slug],
        cell7_frozen_sha=hashlib.sha256(orig_outer[7].encode()).hexdigest()[:16],
        cell10_s18a_sha=hashlib.sha256(c10_new.encode()).hexdigest()[:16],
        cell37_wave7_sha=hashlib.sha256(orig_outer[37].encode()).hexdigest()[:16],
        expected_long_sha=EXPECTED_LONG_SHA,
    )
    (DST_NB_DIR / "staging_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[S18a STAGED OK - LOCAL ONLY]:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
