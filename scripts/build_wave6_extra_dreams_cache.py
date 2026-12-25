#!/usr/bin/env python3
"""Fast GPU pass (~5.5 min): build FP32-stem DreaMS embeddings for ALL 894,168 Wave-6 extra clean real spectra!

Uses the exact verified FP32-Fourier-stem + BF16-Transformer path (`cos = 0.999902` exact parity!).
Output: `data/wave6_extra_real/dreams_embs_fp16.npy` ([894168, 1024] float16 memmap, ~1.83 GB).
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

from src.train_dreams_v5_tuned import DREAMS_DIR, build_dreams_input_101

STORE_DIR = ROOT / "data" / "wave6_extra_real"
OUT_NPY = STORE_DIR / "dreams_embs_fp16.npy"


def main() -> None:
    t0 = time.time()
    meta = pd.read_parquet(STORE_DIR / "meta.parquet", columns=["spec_idx", "precursor_mz", "stored_peaks"])
    N = len(meta)
    print(f"[Wave6-Extra-DreaMS] Embedding N={N:,} clean real spectra -> {OUT_NPY}", flush=True)

    out_mm = np.lib.format.open_memmap(OUT_NPY, mode="w+", dtype=np.float16, shape=(N, 1024))
    if str(DREAMS_DIR) not in sys.path:
        sys.path.insert(0, str(DREAMS_DIR))
    import dreams_minimal_model as dmm  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=str(device)).eval()
    bb = model.backbone
    enc = bb.transformer_encoder

    peaks_mz = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
    peaks_len = meta["stored_peaks"].to_numpy(dtype=np.int64)
    precs = meta["precursor_mz"].to_numpy(dtype=np.float32)

    bs = 256
    with torch.inference_mode():
        for i in range(0, N, bs):
            end = min(i + bs, N)
            xs = np.stack(
                [build_dreams_input_101(peaks_mz[si], peaks_int[si], int(peaks_len[si]), float(precs[si])) for si in range(i, end)],
                axis=0,
            )
            x_t = torch.as_tensor(xs, dtype=torch.float32, device=device)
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
            out_mm[i:end] = e.cpu().numpy().astype(np.float16)
            if ((i // bs) + 1) % 400 == 0 or end == N:
                rate = end / max(time.time() - t0, 1e-6)
                print(f"  Embedded {end:7,d}/{N:7,d} ({rate:.0f} spec/s, {time.time()-t0:.1f}s)", flush=True)

    out_mm.flush()
    rng = np.random.default_rng(42)
    chk = out_mm[rng.integers(0, N, size=10000)].astype(np.float32)
    assert np.isfinite(chk).all(), "Non-finite values in wave6_extra dreams_embs_fp16.npy!"
    norms = np.linalg.norm(chk, axis=1)
    print(f"[Wave6-Extra-DreaMS] COMPLETE in {time.time()-t0:.1f}s | mean_norm={norms.mean():.2f}, finite=100%", flush=True)


if __name__ == "__main__":
    main()
