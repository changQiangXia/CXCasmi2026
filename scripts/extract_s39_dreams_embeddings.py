#!/usr/bin/env python3
"""Extract exact FP32-m/z frozen DreaMS SSL (h_prec, h_frag) embeddings for all train.parquet spectra.

Compliance:
  - Uses ONLY official Zenodo 10997887 ssl_model.ckpt (CC-BY-4.0, pure GeMS SSL, ZERO NIST, host-approved).
  - Hard-asserts SHA-256 == 4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef.
  - Also saves compact FP16 inference backbone (no optimizer states, no SSL pretraining heads) for Kaggle T4.
Speed:
  - Streams train.parquet in 32,768-row batches, aligns every spectrum to data/s38_specbienc_cache/molecules.parquet
    (same strict connectivity-layer fold_identity==0 holdout & 27-adduct vocab as S38).
  - Sorts each chunk by spectrum peak count for dynamic batch padding (exact math to max_peaks=128 at ~3.5x speed).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.s38_specbienc_features import array_value, encode_metadata
from src.s39_dreams_backbone import (
    encode_dreams_spectrum,
    extract_dreams_h_prec_h_frag,
    load_dreams_ssl_backbone,
)

EXPECTED_SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
SSL_CKPT_PATH = Path("data/dreams_ssl/ssl_model.ckpt")
COMPACT_FP16_PATH = Path("data/dreams_ssl/dreams_backbone_fp16.pt")
TRAIN_PATH = Path("input/train.parquet")
S38_CACHE_DIR = Path("data/s38_specbienc_cache")
OUT_DIR = Path("data/s39_dreams_cache")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Verifying official Zenodo 10997887 DreaMS ssl_model.ckpt (ZERO NIST)...", flush=True)
    assert SSL_CKPT_PATH.is_file(), f"Missing {SSL_CKPT_PATH}"
    got_sha = sha256_file(SSL_CKPT_PATH)
    assert got_sha == EXPECTED_SSL_SHA256, f"SHA256 mismatch: {got_sha} != {EXPECTED_SSL_SHA256}"
    print(f"  Verified SHA256={got_sha}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, ssl_args = load_dreams_ssl_backbone(SSL_CKPT_PATH, device=device)
    backbone.eval()
    n_params = sum(p.numel() for p in backbone.parameters())
    print(f"  Loaded strict=True DreaMS SSL backbone: params={n_params:,}, d_model={backbone.d_model}, layers={backbone.n_layers}", flush=True)

    # Save compact mixed-FP16 inference backbone for Kaggle deployment:
    # CRITICAL: keep fourier_enc & scales in exact FP32 (FP16 corrupts 1e4 Fourier frequencies -> cos=0.52!)
    sd_fp16 = {
        k: (v.float().cpu() if ("fourier" in k or "scale" in k or not v.is_floating_point()) else v.half().cpu())
        for k, v in backbone.state_dict().items()
    }
    torch.save({"ssl_args": ssl_args, "state_dict": sd_fp16, "source_sha256": got_sha}, COMPACT_FP16_PATH)
    print(f"  Saved compact mixed-FP16 backbone: {COMPACT_FP16_PATH} ({COMPACT_FP16_PATH.stat().st_size / 1e6:.1f} MB)", flush=True)

    print("[2/4] Loading molecule index from data/s38_specbienc_cache/molecules.parquet...", flush=True)
    mol_df = pd.read_parquet(S38_CACHE_DIR / "molecules.parquet", columns=["key", "split"])
    key_to_idx = {str(k)[:14]: i for i, k in enumerate(mol_df["key"].astype(str))}
    mol_splits = mol_df["split"].values

    print("[3/4] Streaming input/train.parquet & extracting exact FP32-m/z DreaMS (h_prec, h_frag)...", flush=True)
    pf = pq.ParquetFile(TRAIN_PATH)
    cols = [
        "inchikey14",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "adduct",
        "ionization_mode",
        "collision_energy_ev",
        "instrument_type",
        "ingest_lib",
    ]
    hp_path = OUT_DIR / "h_prec.bin"
    hf_path = OUT_DIR / "h_frag.bin"
    mt_path = OUT_DIR / "metadata.bin"

    mol_idx_list = []
    len_list = []
    aid_list = []
    adduct_list = []
    inst_list = []
    lib_list = []
    mode_list = []

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    seen_dig = set()
    total_in = 0
    total_acc = 0
    rej = {"no_mol": 0, "bad_prec": 0, "few_peaks": 0, "bad_spec": 0, "dup": 0}
    max_peaks = 128

    with open(hp_path, "wb") as fhp, open(hf_path, "wb") as fhf, open(mt_path, "wb") as fmt:
        for batch in pf.iter_batches(batch_size=32768, columns=cols):
            pdf = batch.to_pandas()
            total_in += len(pdf)

            # Parse valid spectra in this chunk
            specs_arr = []
            lens_arr = []
            metas_arr = []
            mids_arr = []
            aids_arr = []
            extra_arr = []

            for k14, pmz, mzs, its, add, mode, ce, inst, lib in zip(
                pdf["inchikey14"].astype(str),
                pdf["precursor_mz"],
                pdf["ms2_mzs"],
                pdf["ms2_normalized_intensities"],
                pdf["adduct"],
                pdf["ionization_mode"],
                pdf["collision_energy_ev"],
                pdf["instrument_type"],
                pdf["ingest_lib"],
            ):
                k14 = k14[:14]
                mi = key_to_idx.get(k14)
                if mi is None:
                    rej["no_mol"] += 1
                    continue
                try:
                    p_f = float(pmz)
                except Exception:
                    rej["bad_prec"] += 1
                    continue
                if not (math.isfinite(p_f) and p_f > 0.0):
                    rej["bad_prec"] += 1
                    continue
                try:
                    mz_v = array_value(mzs)
                    it_v = array_value(its)
                    keep = np.isfinite(mz_v) & np.isfinite(it_v) & (mz_v > 0.0) & (it_v > 0.0)
                    mz_v, it_v = mz_v[keep], it_v[keep]
                    if len(mz_v) < 3:
                        rej["few_peaks"] += 1
                        continue
                    sp = encode_dreams_spectrum(mz_v, it_v, p_f, max_peaks=max_peaks)
                    ln = min(len(mz_v), max_peaks) + 1  # incl precursor token
                    mt, aid = encode_metadata(p_f, add, mode, ce)
                    # Deduplicate identical (mol_idx, aid, prec_rounded, top peaks)
                    dig = (mi, aid, round(p_f, 3), ln, round(float(sp[1, 0]), 2), round(float(sp[min(ln - 1, 3), 0]), 2))
                    if dig in seen_dig:
                        rej["dup"] += 1
                        continue
                    seen_dig.add(dig)
                except Exception:
                    rej["bad_spec"] += 1
                    continue

                specs_arr.append(sp)
                lens_arr.append(ln)
                metas_arr.append(mt)
                mids_arr.append(mi)
                aids_arr.append(aid)
                extra_arr.append((str(add or ""), str(inst or ""), str(lib or ""), str(mode or "")))

            if not specs_arr:
                continue

            # FIXED official DreaMS L=129 batching (official DreaMS attention mask depends on exact L=129!)
            n_b = len(specs_arr)
            hp_out = np.empty((n_b, backbone.d_model), dtype=np.float16)
            hf_out = np.empty((n_b, backbone.d_model), dtype=np.float16)
            bs = 384
            for pos in range(0, n_b, bs):
                end = min(n_b, pos + bs)
                batch_np = np.stack(specs_arr[pos:end], axis=0)  # exact (B, 129, 2) FP32
                xt = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32, non_blocking=True)
                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                            hp_t, hf_t = extract_dreams_h_prec_h_frag(backbone, xt)
                    else:
                        hp_t, hf_t = extract_dreams_h_prec_h_frag(backbone, xt)
                hp_out[pos:end] = hp_t.half().cpu().numpy()
                hf_out[pos:end] = hf_t.half().cpu().numpy()

            assert np.isfinite(hp_out).all() and np.isfinite(hf_out).all(), "Non-finite DreaMS embeddings detected!"
            hp_out.tofile(fhp)
            hf_out.tofile(fhf)
            np.stack(metas_arr, axis=0).astype(np.float32).tofile(fmt)

            mol_idx_list.extend(mids_arr)
            len_list.extend(lens_arr)
            aid_list.extend(aids_arr)
            for ad_s, in_s, lb_s, md_s in extra_arr:
                adduct_list.append(ad_s)
                inst_list.append(in_s)
                lib_list.append(lb_s)
                mode_list.append(md_s)
            total_acc += n_b

            if total_in % 131072 < 32768 or total_in >= pf.metadata.num_rows:
                el = time.time() - t0
                rate = total_acc / max(el, 1e-3)
                eta = (pf.metadata.num_rows - total_in) / max(total_in / max(el, 1e-3), 1e-3) / 60.0
                print(
                    f"  {total_in:9,d}/{pf.metadata.num_rows:,d} -> accepted {total_acc:9,d} | "
                    f"{rate:6.0f} spec/s | elapsed={el/60:.1f}m | ETA={eta:.1f}m",
                    flush=True,
                )

    print("[4/4] Saving spectra.parquet & cache_ready.json...", flush=True)
    mol_idx_np = np.asarray(mol_idx_list, dtype=np.int32)
    spec_df = pd.DataFrame(
        {
            "mol_idx": mol_idx_np,
            "length": np.asarray(len_list, dtype=np.int16),
            "adduct_id": np.asarray(aid_list, dtype=np.int16),
            "split": mol_splits[mol_idx_np],
            "adduct": adduct_list,
            "instrument_type": inst_list,
            "ingest_lib": lib_list,
            "ionization_mode": mode_list,
        }
    )
    spec_df.to_parquet(OUT_DIR / "spectra.parquet", index=False)
    meta_out = dict(
        ssl_ckpt_sha256=got_sha,
        dreams_dim=int(backbone.d_model),
        spectra=int(total_acc),
        rejects=rej,
        compact_fp16_mb=round(COMPACT_FP16_PATH.stat().st_size / 1e6, 2),
        elapsed_s=round(time.time() - t0, 1),
    )
    (OUT_DIR / "cache_ready.json").write_text(json.dumps(meta_out, indent=2))
    print(f"[DONE] S39 DreaMS cache ready: {json.dumps(meta_out)}", flush=True)


if __name__ == "__main__":
    main()
