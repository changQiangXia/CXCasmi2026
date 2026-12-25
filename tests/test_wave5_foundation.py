#!/usr/bin/env python3
"""Unit tests for Wave-5 foundation modules: Pure-PyTorch GINE graph cache & oscillation-free smooth physics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mol_graph_cache import (
    N_SUBSTRUCTS,
    PureGINEBackbone,
    build_packed_graph_store,
    collate_packed_graphs,
)
from src.smooth_physics import (
    PROTON_MASS,
    enumerate_candidate_fragment_masses,
    score_spectrum_vs_candidate_smooth,
)


class TestWave5Foundation(unittest.TestCase):
    def test_pure_gine_and_substructure_tokens(self) -> None:
        smis = [
            "CC(=O)Oc1ccccc1C(=O)O",  # aspirin (small, ester+carboxyl+benzene)
            "COc1cc(C=CC(=O)O)ccc1O",  # ferulic acid (phenol+methoxy+carboxyl)
            "O=C1c2c(O)cc(O)cc2OC(c2ccc(O)c(O)c2)C1O",  # taxifolin (flavonoid NP)
            "OC[C@H]1O[C@@H](Oc2cc(O)cc3oc(-c4ccc(O)cc4)cc(=O)c23)[C@H](O)[C@@H](O)[C@@H]1O",  # apigenin-7-glucoside (glycoside!)
            "",  # malformed/empty fallback
        ]
        store = build_packed_graph_store(smis, num_workers=1)
        self.assertEqual(len(store["node_ptr"]), len(smis) + 1)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch = collate_packed_graphs(store, np.arange(len(smis), dtype=np.int64), device, include_substructs=True)
        model = PureGINEBackbone(hidden_dim=128, num_layers=4, dropout=0.0).to(device)
        node_h, graph_h, sub_tok, sub_val = model(
            batch["atom_x"],
            batch["edge_index"],
            batch["edge_attr"],
            batch["batch"],
            batch["num_graphs"],
            sub_g=batch["sub_g"],
            sub_s=batch["sub_s"],
            sub_a=batch["sub_a"],
            sub_counts=batch["sub_counts"],
        )
        self.assertEqual(graph_h.shape, (len(smis), 256))
        self.assertEqual(sub_tok.shape, (len(smis), N_SUBSTRUCTS, 128))
        self.assertEqual(sub_val.shape, (len(smis), N_SUBSTRUCTS))
        self.assertTrue(torch.isfinite(graph_h).all().item())
        self.assertTrue(torch.isfinite(sub_tok).all().item())
        # Glycoside (index 3) MUST match pyranose sugar ring (substructure 18)
        self.assertTrue(bool(sub_val[3, 18].item()))
        # Backward pass sanity
        loss = graph_h.pow(2).mean() + sub_tok.pow(2).mean()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_smooth_physics_zero_oscillation_and_drift(self) -> None:
        # True molecule: apigenin-7-glucoside (aglycone mass = 270.0528, hexose loss = 162.0528, intact = 432.1056)
        smi_true = "OC[C@H]1O[C@@H](Oc2cc(O)cc3oc(-c4ccc(O)cc4)cc(=O)c23)[C@H](O)[C@@H](O)[C@@H]1O"
        # Distractor: same-ish mass non-glycoside hydrocarbon/amide without hexose
        smi_wrong = "CCCCCCCCCCCCCCCC(=O)Nc1ccccc1C(=O)Nc1ccccc1"
        ft, at, nlt, nlat, mt = enumerate_candidate_fragment_masses(smi_true)
        fw, aw, nlw, nlaw, mw = enumerate_candidate_fragment_masses(smi_wrong)

        # Synthetic timsTOF spectrum with -1.5 ppm drift on aglycone ion [270.0528 + H]+ and [M-H2O+H]+
        prec = (mt + PROTON_MASS) * (1.0 - 1.5e-6)
        obs_mz = np.array(
            [
                (270.052823 + PROTON_MASS) * (1.0 - 1.5e-6),
                (mt - 18.010565 + PROTON_MASS) * (1.0 - 1.5e-6),
                153.0182 * (1.0 - 1.5e-6),
            ],
            dtype=np.float64,
        )
        obs_it = np.array([1.0, 0.4, 0.3], dtype=np.float64)

        sc6 = score_spectrum_vs_candidate_smooth(
            obs_mz, obs_it, prec, "positive", "[M+H]+", ft, at, nlt, nlat, mt, mu_ppm=-1.5, sigma_ppm=4.0, support_sigma=6.0
        )
        sc10 = score_spectrum_vs_candidate_smooth(
            obs_mz, obs_it, prec, "positive", "[M+H]+", ft, at, nlt, nlat, mt, mu_ppm=-1.5, sigma_ppm=4.0, support_sigma=10.0
        )
        # Support-width invariance proves ZERO boundary discontinuity / oscillation!
        for k in sc6:
            self.assertLess(abs(sc6[k] - sc10[k]), 1e-6, f"Support boundary jitter detected in {k}")

        sc_wrong = score_spectrum_vs_candidate_smooth(
            obs_mz, obs_it, prec, "positive", "[M+H]+", fw, aw, nlw, nlaw, mw, mu_ppm=-1.5, sigma_ppm=4.0, support_sigma=6.0
        )
        self.assertGreater(sc6["phys_sub_explain"], sc_wrong["phys_sub_explain"] + 0.3)
        self.assertGreater(sc6["phys_nl_explain"], sc_wrong["phys_nl_explain"] + 0.3)


if __name__ == "__main__":
    unittest.main()
