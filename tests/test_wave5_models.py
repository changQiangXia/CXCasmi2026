#!/usr/bin/env python3
"""GPU unit tests & throughput benchmarks for Wave-5 Model Family 1 (DreaMS-v5-Tuned) and Family 2 (RawPeak-FLARE)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dreams_v5_arch import DreaMSV5TunedNet
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_arch import RawPeakFLARENet

DREAMS_DIR = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
)


class TestWave5Models(unittest.TestCase):
    def test_dreams_v5_lora_parity_and_speed(self) -> None:
        if str(DREAMS_DIR) not in sys.path:
            sys.path.insert(0, str(DREAMS_DIR))
        import dreams_minimal_model as dmm

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_orig = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=str(device)).eval()
        base_wrap = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=str(device)).eval()

        # Synthetic batch of 16 preprocessed spectra [16, 101, 2]
        torch.manual_seed(42)
        spec = torch.zeros((16, 101, 2), device=device)
        spec[:, 0, 0] = 350.15
        spec[:, 0, 1] = 1.1
        spec[:, 1:40, 0] = torch.linspace(60.0, 340.0, 39, device=device).unsqueeze(0)
        spec[:, 1:40, 1] = torch.rand((16, 39), device=device)

        with torch.no_grad():
            ref_out = base_orig(spec)

        net = DreaMSV5TunedNet(base_wrap, freeze_layers=5, lora_rank=8).to(device).eval()
        with torch.no_grad():
            lora_init_out = net.encode_raw_spectra_flat(spec)
        max_diff = float((ref_out - lora_init_out).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"LoRA init broke pretrained parity: max_diff={max_diff}")

        # Verify trainable param count & tiny export size
        n_total = sum(p.numel() for p in net.parameters())
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
        sd_train = net.trainable_state_dict()
        sd_mb = sum(v.numel() * v.element_size() for v in sd_train.values()) / (1024.0 * 1024.0)
        print(f"[DreaMS-v5] total={n_total/1e6:.2f}M, trainable={n_train/1e6:.2f}M, export_fp16={sd_mb:.1f} MB", flush=True)
        self.assertLess(sd_mb, 60.0)

        # Forward + backward sanity across Set-Attention + Cross-Polarity + 5-layer GINE
        net.train()
        smis = ["CC(=O)Oc1ccccc1C(=O)O", "COc1cc(C=CC(=O)O)ccc1O", "O=C1c2c(O)cc(O)cc2OC(c2ccc(O)c(O)c2)C1O", "Cc1ccccc1"]
        gstore = build_packed_graph_store(smis, num_workers=1)
        gbatch = collate_packed_graphs(gstore, np.arange(4, dtype=np.int64), device, include_substructs=False)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            flat_e = net.encode_raw_spectra_flat(spec)  # [16, 1024] -> reshape [4, 4, 1024]
            se = flat_e.view(4, 4, 1024)
            ce_ev = torch.tensor([[20, 40, 60, 40], [40, 60, 0, 0], [20, 40, 60, 0], [60, 0, 0, 0]], dtype=torch.float32, device=device)
            ce_val = (ce_ev > 0).float()
            pol = torch.tensor([[0, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.long, device=device)
            ad = torch.zeros((4, 4), dtype=torch.long, device=device)
            inst = torch.zeros((4, 4), dtype=torch.long, device=device)
            sc = torch.zeros((4, 4, 6), dtype=torch.float32, device=device)
            hmz = torch.zeros((4, 4, 16), dtype=torch.float32, device=device)
            vmask = torch.tensor([[True, True, True, True], [True, True, False, False], [True, True, True, False], [True, False, False, False]], device=device)
            qz, qfp = net.encode_spectrum_set(se, ce_ev, ce_val, pol, ad, inst, sc, hmz, vmask)
            mz = net.encode_molecules(gbatch, torch.zeros((4, 2751), device=device))
            loss = -(qz * mz).sum(dim=-1).mean() + qfp.pow(2).mean() * 0.01
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())

        # Quick throughput benchmark on batch 128 spectra (BF16)
        if device.type == "cuda":
            sp128 = spec.repeat(8, 1, 1)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(5):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = net.encode_raw_spectra_flat(sp128)
                    o.sum().backward()
                net.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 5.0
            print(f"[DreaMS-v5] LoRA-L67 BF16 train throughput: {128.0/dt:.0f} spectra/sec ({dt*1000:.1f} ms / 128 spec)", flush=True)

    def test_rawpeak_flare_forward_backward_and_speed(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = RawPeakFLARENet(d_model=128, n_heads=4, peak_layers=2, cross_layers=2, gine_layers=4).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[RawPeak-FLARE] total params = {n_params/1e6:.2f}M", flush=True)
        self.assertLess(n_params, 8_000_000)

        smis = [
            "CC(=O)Oc1ccccc1C(=O)O",
            "COc1cc(C=CC(=O)O)ccc1O",
            "O=C1c2c(O)cc(O)cc2OC(c2ccc(O)c(O)c2)C1O",
            "OC[C@H]1O[C@@H](Oc2cc(O)cc3oc(-c4ccc(O)cc4)cc(=O)c23)[C@H](O)[C@@H](O)[C@@H]1O",
        ] * 4  # 16 candidates
        gstore = build_packed_graph_store(smis, num_workers=1)
        gbatch = collate_packed_graphs(gstore, np.arange(16, dtype=np.int64), device, include_substructs=True)

        Q = 16
        P = 150
        pmz = torch.linspace(55.0, 1450.0, P, device=device).unsqueeze(0).repeat(Q, 1)  # includes >1000 Da!
        pint = torch.rand((Q, P), device=device)
        prec = torch.full((Q,), 1500.5, device=device)
        ce = torch.full((Q,), 40.0, device=device)
        cev = torch.ones((Q,), device=device)
        pol = torch.zeros((Q,), dtype=torch.long, device=device)
        ad = torch.zeros((Q,), dtype=torch.long, device=device)
        inst = torch.zeros((Q,), dtype=torch.long, device=device)
        hmz = torch.zeros((Q, 16), device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ptok, ppad, pgvec = model.encode_peaks(pmz, pint, prec, ce, cev, pol, ad, inst)
            ctok, cpad, cgvec = model.encode_candidates(gbatch)
            scores = model.score_pairs(ptok, ppad, hmz, ctok, cpad)
            loss = scores.pow(2).mean() + (1.0 - (pgvec * cgvec).sum(dim=-1)).mean()
        loss.backward()
        self.assertEqual(scores.shape, (16,))
        self.assertTrue(torch.isfinite(scores).all().item())
        self.assertTrue(torch.isfinite(loss).item())

        # Inference speed benchmark for 400 mols x 25 cands = 10,000 pairs
        if device.type == "cuda":
            model.eval()
            ptok256 = ptok.repeat(16, 1, 1)
            ppad256 = ppad.repeat(16, 1)
            hmz256 = hmz.repeat(16, 1)
            ctok256 = ctok.repeat(16, 1, 1)
            cpad256 = cpad.repeat(16, 1)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                for _ in range(10):
                    _ = model.score_pairs(ptok256, ppad256, hmz256, ctok256, cpad256)
            torch.cuda.synchronize()
            sec_per_10k = (time.time() - t0) / 10.0 * (10000.0 / 256.0)
            print(f"[RawPeak-FLARE] FP16 cross-attn infer est for 10,000 pairs: {sec_per_10k:.2f}s on RTX 4080!", flush=True)


if __name__ == "__main__":
    unittest.main()
