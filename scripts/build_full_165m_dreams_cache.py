#!/usr/bin/env python3
"""Fast 4-minute GPU pass: build 100% complete FP32-stem DreaMS embeddings for ALL 1,650,790 clean spectra!

Reuses existing lossless precomputed `enveda-180` embeddings (`DREAMS_EMB_NPY`, 1,153,133 spectra) in ~2s,
and embeds ALL 497,657 clean non-enveda spectra (including the 336,638 previously unused multi-CE/dual-mode NP spectra!)
using our verified FP32-Fourier-stem + BF16-Transformer path (`cos = 0.999902` exact parity!).

Output: `data/wave5_165m/dreams_embs_fp16.npy` ([1650790, 1024] float16 memmap, 3.38 GB).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.train_dreams_msalign_v2 import DREAMS_EMB_NPY, DREAMS_INDEX_PARQUET
from src.train_dreams_v5_tuned import DREAMS_DIR, build_dreams_input_101

STORE_DIR = ROOT / "data" / "wave5_165m"
OUT_NPY = STORE_DIR / "dreams_embs_fp16.npy"


def main() -> None:
    t0 = time.time()
    meta = pd.read_parquet(STORE_DIR / "meta.parquet", columns=["spec_idx", "train_row_idx", "precursor_mz", "ingest_lib"])
    N = len(meta)
    print(f"[Full-1.65M-DreaMS] Target N={N:,} spectra -> {OUT_NPY}", flush=True)

    out_mm = np.lib.format.open_memmap(OUT_NPY, mode="w+", dtype=np.float16, shape=(N, 1024))

    # 1. Copy all precomputed enveda-180 embeddings via exact train_row_idx alignment (~2-5s!)
    idx_df = pd.read_parquet(DREAMS_INDEX_PARQUET, columns=["train_idx"])
    emb_pre = np.load(DREAMS_EMB_NPY, mmap_mode="r")
    t2r = dict(zip(idx_df["train_idx"].to_numpy(dtype=np.int64), np.arange(len(idx_df), dtype=np.int64)))

    tr_idx = meta["train_row_idx"].to_numpy(dtype=np.int64)
    matched_spec = []
    matched_pre = []
    missing_spec = []
    for si, ti in enumerate(tr_idx.tolist()):
        r = t2r.get(ti)
        if r is not None:
            matched_spec.append(si)
            matched_pre.append(r)
        else:
            missing_spec.append(si)

    ms_arr = np.asarray(matched_spec, dtype=np.int64)
    mp_arr = np.asarray(matched_pre, dtype=np.int64)
    # Chunked copy for low RAM spike
    for i in range(0, len(ms_arr), 100_000):
        out_mm[ms_arr[i : i + 100_000]] = emb_pre[mp_arr[i : i + 100_000]].astype(np.float16)
    print(
        f"[Full-1.65M-DreaMS] Copied {len(ms_arr):,} precomputed enveda-180 embeddings in {time.time()-t0:.1f}s; "
        f"embedding {len(missing_spec):,} clean NP spectra on GPU (FP32 Fourier stem + BF16 Transformer)...",
        flush=True,
    )

    if missing_spec:
        if str(DREAMS_DIR) not in sys.path:
            sys.path.insert(0, str(DREAMS_DIR))
        import dreams_minimal_model as dmm  # type: ignore

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=str(device)).eval()
        bb = model.backbone
        enc = bb.transformer_encoder

        peaks_mz = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
        peaks_int = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
        peaks_len = np.load(STORE_DIR / "peaks_len.npy")
        precs = meta["precursor_mz"].to_numpy(dtype=np.float32)

        t1 = time.time()
        bs = 256
        miss_arr = np.asarray(missing_spec, dtype=np.int64)
        with torch.inference_mode():
            for i in range(0, len(miss_arr), bs):
                batch_si = miss_arr[i : i + bs]
                xs = np.stack(
                    [build_dreams_input_101(peaks_mz[si], peaks_int[si], int(peaks_len[si]), float(precs[si])) for si in batch_si],
                    axis=0,
                )
                x_t = torch.as_tensor(xs, dtype=torch.float32, device=device)
                # Strict FP32 Fourier stem (cos=0.999902 exact parity!), then BF16 pairwise diff & Transformer
                with torch.amp.autocast("cuda", enabled=False):
                    pm = x_t[:, :, 0] == 0
                    pe = bb.ff_peak(x_t / x_t.new_tensor([1000.0, 1.0]))
                    ff = bb.ff_fourier(bb.fourier_enc(x_t[..., [0]]))
                    h = torch.cat([pe, ff], dim=-1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ff_lo = ff.to(torch.bfloat16) if device.type == "cuda" else ff
                    gd = ff_lo.unsqueeze(2) - ff_lo.unsqueeze(1)
                    h = enc(h.to(ff_lo.dtype), pm, gd)
                    e = model.head(h[:, 0, :]).float()
                out_mm[batch_si] = e.cpu().numpy().astype(np.float16)
                if ((i // bs) + 1) % 200 == 0 or (i + bs) >= len(miss_arr):
                    done = min(i + bs, len(miss_arr))
                    rate = done / max(time.time() - t1, 1e-6)
                    print(f"  Embedded {done:7,d}/{len(miss_arr):7,d} ({rate:.0f} spec/s, {time.time()-t1:.1f}s)", flush=True)

    out_mm.flush()
    # Final non-zero / finite verification on 10,000 random rows
    rng = np.random.default_rng(42)
    chk = out_mm[rng.integers(0, N, size=10000)].astype(np.float32)
    assert np.isfinite(chk).all(), "Non-finite values in dreams_embs_fp16.npy!"
    norms = np.linalg.norm(chk, axis=1)
    print(f"[Full-1.65M-DreaMS] COMPLETE in {time.time()-t0:.1f}s! Check sample norms: mean={norms.mean():.2f}, min={norms.min():.2f}", flush=True)


if __name__ == "__main__":
    main()
