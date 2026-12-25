#!/usr/bin/env python3
"""Production S38-SpecBiEnc-NP4 Ensemble Inference Engine (Zero-NIST, All-10-Test-Adducts, 0 NaNs).

Scores candidate SMILES lists per molecule using 1 or more trained SpectrumCandidateModel
checkpoints (e.g., w384/6L + w512/8L NP4). Each member produces per-candidate raw scores;
when multiple members are loaded, each member's scores are z-scored within each molecule's
candidate pool and averaged so both models contribute equally on a calibrated scale.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from src.s38_specbienc_features import encode_metadata, encode_peaks, encode_structure
from src.s38_specbienc_model import SpectrumCandidateModel


class S38SpecBiEncEnsemble:
    def __init__(self, ckpt_paths: Iterable[str | Path], device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ckpt_paths = [Path(p) for p in ckpt_paths]
        assert len(self.ckpt_paths) >= 1, "At least one S38 checkpoint required"
        self.members: list[tuple[SpectrumCandidateModel, dict]] = []
        for cp in self.ckpt_paths:
            ck = torch.load(cp, map_location=self.device, weights_only=True)
            cfg = ck["cfg"]
            model = SpectrumCandidateModel(cfg).to(self.device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            self.members.append((model, cfg))
        self._fp_cache: dict[str, np.ndarray | None] = {}

    def _get_fp(self, smi: str) -> np.ndarray | None:
        if smi not in self._fp_cache:
            try:
                self._fp_cache[smi] = encode_structure(smi, 2048)[-1]
            except Exception:
                self._fp_cache[smi] = None
        return self._fp_cache[smi]

    @torch.inference_mode()
    def score_all_molecules(
        self,
        test_df,
        cands_by_mid: dict[str, list[str]],
        *,
        deadline: float = float("inf"),
    ) -> tuple[dict[str, dict[str, float]], dict]:
        """Score every candidate SMILES for every molecule in cands_by_mid.

        Returns:
          out_map: {mid: {smiles: score_float}}
          audit: timing & coverage summary
        """
        t0 = time.time()
        # 1. Pre-fingerprint all unique candidate SMILES once
        uniq_smis = sorted({s for L in cands_by_mid.values() for s in L if s})
        valid_smis = []
        fps_list = []
        for s in uniq_smis:
            fp = self._get_fp(s)
            if fp is not None:
                valid_smis.append(s)
                fps_list.append(fp)
        smi_to_ix = {s: i for i, s in enumerate(valid_smis)}
        if not valid_smis:
            return {}, {"n_mols": 0, "n_unique_smiles": 0, "n_valid_smiles": 0, "seconds": 0.0}

        fp_all = torch.tensor(np.stack(fps_list, axis=0), device=self.device, dtype=torch.float32)

        # 2. Pre-encode all unique candidate molecules once per ensemble member
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        member_embs = []
        for model, cfg in self.members:
            chunks = []
            for s in range(0, len(fp_all), 8192):
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        chunks.append(model.encode_molecules(fp_all[s : s + 8192]).float())
                else:
                    chunks.append(model.encode_molecules(fp_all[s : s + 8192]).float())
            member_embs.append(torch.cat(chunks, dim=0))

        # 3. Group spectra by molecule_id
        groups = {str(m): g for m, g in test_df.groupby("molecule_id", sort=False)}
        out_map: dict[str, dict[str, float]] = {}
        n_scored_mols = 0
        n_total_pairs = 0
        n_nan_pairs = 0

        for mid, cand_list in cands_by_mid.items():
            if time.time() > deadline:
                raise TimeoutError("S38-SpecBiEnc inference deadline exceeded")
            grp = groups.get(str(mid))
            if grp is None or len(grp) == 0:
                continue
            pks, lens, mts, aids = [], [], [], []
            for r in grp.itertuples(index=False):
                try:
                    pmz = float(r.precursor_mz)
                    if not math.isfinite(pmz) or pmz <= 0.0:
                        continue
                    pk, ln = encode_peaks(r.ms2_mzs, r.ms2_normalized_intensities, pmz, 96)
                    if ln < 3:
                        continue
                    mt, ai = encode_metadata(
                        pmz,
                        getattr(r, "adduct", ""),
                        getattr(r, "ionization_mode", ""),
                        getattr(r, "collision_energy_ev", None),
                    )
                    pks.append(pk)
                    lens.append(ln)
                    mts.append(mt)
                    aids.append(ai)
                except Exception:
                    continue
            if not pks:
                continue

            xt = torch.tensor(np.stack(pks, axis=0), device=self.device, dtype=torch.float32)
            lt = torch.tensor(lens, device=self.device, dtype=torch.long)
            mtt = torch.tensor(np.stack(mts, axis=0), device=self.device, dtype=torch.float32)
            ait = torch.tensor(aids, device=self.device, dtype=torch.long)

            c_uniq = list(dict.fromkeys([s for s in cand_list if s]))
            v_smis = [s for s in c_uniq if s in smi_to_ix]
            if not v_smis:
                continue
            c_ix = torch.tensor([smi_to_ix[s] for s in v_smis], device=self.device, dtype=torch.long)
            fpc = fp_all[c_ix]

            acc = np.zeros(len(v_smis), dtype=np.float64)
            n_m = len(self.members)
            for (model, cfg), emb in zip(self.members, member_embs):
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        z, p = model.encode_spectra(xt, lt, mtt, ait)
                else:
                    z, p = model.encode_spectra(xt, lt, mtt, ait)
                zm = z.float().mean(dim=0)
                pm = p.float().mean(dim=0)
                sc = (
                    (emb[c_ix] @ zm) / float(cfg["temperature"])
                    + float(cfg["fp_score_weight"]) * (fpc @ pm) / float(cfg["fp_bits"])
                ).cpu().numpy().astype(np.float64)
                if n_m > 1:
                    sd = float(np.std(sc, ddof=0))
                    if sd > 1e-8:
                        sc = (sc - float(np.mean(sc))) / sd
                    else:
                        sc = np.zeros_like(sc)
                acc += sc / n_m

            md = {}
            for s, v in zip(v_smis, acc):
                if math.isfinite(float(v)):
                    md[s] = float(v)
                    n_total_pairs += 1
                else:
                    n_nan_pairs += 1
            if md:
                out_map[str(mid)] = md
                n_scored_mols += 1

        audit = {
            "n_members": len(self.members),
            "device": str(self.device),
            "n_mols_scored": n_scored_mols,
            "n_unique_smiles": len(uniq_smis),
            "n_valid_smiles": len(valid_smis),
            "n_total_pairs": n_total_pairs,
            "n_nan_pairs": n_nan_pairs,
            "seconds": round(time.time() - t0, 2),
        }
        return out_map, audit
