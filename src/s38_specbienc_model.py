"""S38 Spectrum-to-Structure Bi-Encoder Model (Apache-2.0 derivative of sanpier/c0nn1e kit_v2)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpectrumCandidateModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = int(cfg["width"])
        self.cfg = cfg
        self.register_buffer("freq", (2.0 ** torch.arange(10, dtype=torch.float32)))
        self.peak = nn.Linear(44, d)
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(int(cfg.get("adduct_vocab", 27)), d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d,
            int(cfg["heads"]),
            d * 4,
            float(cfg["dropout"]),
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, int(cfg["layers"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, int(cfg["embedding"]))
        self.fp_head = nn.Linear(d, int(cfg["fp_bits"]))
        self.molecule = nn.Sequential(
            nn.Linear(int(cfg["fp_bits"]), 512),
            nn.GELU(),
            nn.Dropout(float(cfg["dropout"])),
            nn.Linear(512, int(cfg["embedding"])),
        )

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], dim=-1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], dim=1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.molecule(fp), dim=-1)
