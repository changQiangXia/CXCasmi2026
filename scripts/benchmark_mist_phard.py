#!/usr/bin/env python3
"""Benchmark local pretrained MIST-MSG (MassSpecGym MIT Subformula Transformer -> Morgan4096) on P_HARD.

Directly loads the pinned MIT source and CC-BY-4.0 weights (`weights/mist_fp.ckpt`, verified SHA-256)
from `datasets/pretrained_wheels/casmi26-mist-msg-v1` and saves per-(molecule_id, smiles) scores
to `experiments/pretrained-wheels-bench/phard_mist_preds.parquet`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
PKG = ROOT / "datasets/pretrained_wheels/casmi26-mist-msg-v1"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
W5_DIR = ROOT / "data/wave5_165m"
OUT_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_SHA256 = "59562ea6b41fdef0202a69b4a30dedcbc6a4ae5bb13d91ccd229c0407a832e35"
SUPPORTED_ADDUCTS = ("[M+H]+", "[M+Na]+")
MAX_SUBFORM_PRODUCT = 250000
MAX_ENUM_MATRIX_BYTES = 160000000


def _package(name: str, parent: str | None = None):
    mod = types.ModuleType(name)
    mod.__path__ = []
    sys.modules[name] = mod
    if parent is not None:
        setattr(sys.modules[parent], name.rsplit(".", 1)[-1], mod)
    return mod


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    setattr(sys.modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[-1], mod)
    spec.loader.exec_module(mod)
    return mod


def load_mist(device: str = "cuda"):
    for _stub in ("h5py",):
        if _stub not in sys.modules:
            try:
                __import__(_stub)
            except ImportError:
                sys.modules[_stub] = types.ModuleType(_stub)
    source = PKG / "source/mist"
    _package("mist")
    utils = _package("mist.utils", "mist")
    _package("mist.data", "mist")
    _package("mist.models", "mist")
    for leaf in ("chem_utils", "spectra_utils"):
        mod = _load(f"mist.utils.{leaf}", source / "utils" / f"{leaf}.py")
        for k, v in vars(mod).items():
            if not k.startswith("_"):
                setattr(utils, k, v)
    data = _load("mist.data.data", source / "data" / "data.py")
    feats = _load("mist.data.featurizers", source / "data" / "featurizers.py")

    base = types.ModuleType("mist.models.base")

    class TorchModel(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def save_hyperparameters(self, *args, **kwargs):
            return None

    base.TorchModel = TorchModel
    base.register_model = lambda cls: cls
    sys.modules[base.__name__] = base
    sys.modules["mist.models"].base = base
    for leaf in ("transformer_layer", "form_embedders", "modules", "mist_model"):
        _load(f"mist.models.{leaf}", source / "models" / f"{leaf}.py")

    ckpt_p = PKG / "weights/mist_fp.ckpt"
    sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    assert sha == CHECKPOINT_SHA256, f"SHA mismatch {sha}"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    hp = dict(ck["hyper_parameters"])
    model = sys.modules["mist.models.mist_model"].MistNet(**hp)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval().to(device)

    workdir = OUT_DIR / "mist_subforms"
    workdir.mkdir(parents=True, exist_ok=True)
    feat_hp = dict(hp)
    feat_hp.update(
        subform_folder=str(workdir),
        cache_featurizers=False,
        augment_data=False,
        forward_labels=None,
        forward_aug_folder=None,
        magma_folder=None,
    )
    spec_featurizer = feats.PeakFormulaTest(**feat_hp)
    fp_featurizer = feats.FingerprintFeaturizer(fp_names=hp["fp_names"])
    print(f"[MIST] Loaded MistNet ({hp['fp_names']}, hidden={hp['hidden_size']}, attn={hp['peak_attn_layers']}) on {device}", flush=True)
    return dict(utils=utils, data=data, model=model, spec_feat=spec_featurizer, fp_feat=fp_featurizer, workdir=workdir, device=device)


def main() -> None:
    t0 = time.time()
    ctx = load_mist("cuda")
    utils, data, model, spec_feat, fp_feat, workdir, device = (
        ctx["utils"], ctx["data"], ctx["model"], ctx["spec_feat"], ctx["fp_feat"], ctx["workdir"], ctx["device"]
    )

    hi = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
    hi["rawpeak_flare_v2_120"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
    sp = pd.read_parquet(HARD_DIR / "hardiso_timstof500_spec_idx.parquet")
    peaks_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")

    spec_by_mid: dict[str, list[dict]] = {}
    for r in sp.itertuples(index=False):
        mode = str(r.ionization_mode).lower()
        adduct = str(r.adduct)
        if not (mode in ("positive", "+", "pos") and adduct in SUPPORTED_ADDUCTS):
            continue
        si = int(r.spec_idx)
        plen = int(r.peaks_len)
        mz_arr = peaks_mz[si, :plen].astype(np.float64)
        it_arr = peaks_int[si, :plen].astype(np.float64)
        keep = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0) & (it_arr > 0)
        if not np.any(keep):
            continue
        spec_by_mid.setdefault(str(r.molecule_id), []).append(
            dict(
                adduct=adduct,
                precursor_mz=float(r.precursor_mz),
                mz=mz_arr[keep],
                inten=it_arr[keep],
                instrument=str(r.instrument_type),
            )
        )

    scores = np.full(len(hi), np.nan, dtype=np.float32)
    fails = Counter()
    n_mols_scored = 0
    n_groups = 0

    for mi, (mid, g) in enumerate(hi.groupby("molecule_id", sort=False)):
        mid_s = str(mid)
        slist = spec_by_mid.get(mid_s)
        if not slist:
            continue
        grouped: dict[str, list[tuple[int, str, np.ndarray, int]]] = {}
        for idx, smi in zip(g.index.to_numpy(), g["smiles"].astype(str).tolist()):
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
                    fails["bad_mol"] += 1
                    continue
                obj = data.Mol(mol=mol, smiles=smi)
                formula = obj.get_molform()
                if not formula or not utils.has_valid_els(formula):
                    fails["bad_el"] += 1
                    continue
                dense = utils.formula_to_dense(formula)
                if (dense < 0).any() or (dense >= 255).any():
                    fails["bad_cnt"] += 1
                    continue
                product = math.prod(int(x) + 1 for x in dense if x > 0)
                if product > MAX_SUBFORM_PRODUCT:
                    fails["subform_cap"] += 1
                    continue
                fp = fp_feat.featurize(obj)
                grouped.setdefault(formula, []).append((int(idx), smi, fp, product))
            except Exception as e:
                fails[f"cand:{type(e).__name__}"] += 1

        mol_any = False
        for formula, members in grouped.items():
            product = members[0][3]
            feats_list = []
            for ri, row in enumerate(slist):
                try:
                    spec = utils.process_spec_file({"parentmass": row["precursor_mz"]}, [("m", np.column_stack((row["mz"], row["inten"])))])
                    if spec is None or len(spec) == 0:
                        continue
                    if len(spec) * product * 8 > MAX_ENUM_MATRIX_BYTES:
                        fails["enum_cap"] += 1
                        continue
                    name = hashlib.sha256(f"{mid_s}|{formula}|{ri}".encode()).hexdigest()[:24]
                    tree = utils.get_output_dict(spec_name=name, spec=spec, form=formula, mass_diff_type="ppm", mass_diff_thresh=20, ion_type=row["adduct"])
                    if tree["output_tbl"] is None or not tree["output_tbl"]["formula"]:
                        fails["no_subform"] += 1
                        continue
                    p = workdir / f"{name}.json"
                    p.write_text(json.dumps(tree), encoding="utf-8")
                    spec_feat.spec_name_to_subform_file[name] = p
                    sobj = data.Spectra(spectra_name=name, spectra_formula=formula, instrument=row["instrument"])
                    feats_list.append(spec_feat.featurize(sobj))
                except Exception as e:
                    fails[f"feat:{type(e).__name__}"] += 1
            if not feats_list:
                continue
            batch = spec_feat.collate_fn(feats_list)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            with torch.inference_mode():
                pred, _ = model.encode_spectra(batch)
            pred_np = pred.float().cpu().numpy()
            fps_np = np.stack([m[2] for m in members], axis=0)
            denom = np.linalg.norm(pred_np, axis=1)[:, None] * np.linalg.norm(fps_np, axis=1)[None, :]
            denom = np.maximum(denom, 1e-12)
            cos = np.clip((pred_np @ fps_np.T) / denom, 0.0, 1.0).mean(axis=0)
            for ci, (row_idx, _, _, _) in enumerate(members):
                scores[row_idx] = float(cos[ci])
            n_groups += 1
            mol_any = True
        if mol_any:
            n_mols_scored += 1
        if (mi + 1) % 100 == 0:
            print(f"[MIST] {mi+1}/500 mols | scored_mols={n_mols_scored} | groups={n_groups} | {time.time()-t0:.1f}s", flush=True)

    out_df = hi[["molecule_id", "smiles", "label", "formula", "polarity_stratum", "same_formula_isomer"]].copy()
    out_df["mist"] = scores
    out_path = OUT_DIR / "phard_mist_preds.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"[MIST] Done in {time.time()-t0:.1f}s | scored_mols={n_mols_scored}/500 | finite={np.isfinite(scores).mean():.3f} | fails={dict(fails)}", flush=True)

    hi["mist"] = scores
    cov = hi[hi["molecule_id"].isin(set(hi.loc[np.isfinite(hi["mist"]), "molecule_id"]))]
    def eval_col(df_sub, col):
        rrs = []
        for _, g in df_sub.groupby("molecule_id", sort=False):
            g2 = g.sort_values(col, ascending=False, na_position="last", kind="mergesort")
            pos = np.where(g2["label"].to_numpy() == 1)[0]
            rrs.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
        return float(np.mean(rrs)), float(np.mean([r == 1.0 for r in rrs]))

    m_m, r_m = eval_col(cov, "mist")
    m_fl, r_fl = eval_col(cov, "rawpeak_flare_v2_120")
    m_fr, r_fr = eval_col(cov, "fr_score")
    print(f"=== P_HARD MIST-MSG Covered (N={cov['molecule_id'].nunique()}) ===")
    print(f"  MIST-MSG   : MRR={m_m:.5f} | R1={r_m:.4f}")
    print(f"  FLARE-v2   : MRR={m_fl:.5f} | R1={r_fl:.4f}")
    print(f"  FRNet      : MRR={m_fr:.5f} | R1={r_fr:.4f}")

    for p_name, p_col in [
        (OUT_DIR / "phard_icegl_preds.parquet", "gl"),
        (OUT_DIR / "phard_fiora_preds.parquet", "fiora"),
    ]:
        if p_name.is_file():
            hi[p_col] = pd.read_parquet(p_name)[p_col].to_numpy(dtype=np.float32)
    fin = hi[np.isfinite(hi["mist"])]
    for col in ["fr_score", "base_oof_dreams34", "rawpeak_flare", "rawpeak_flare_v2_120", "gl", "fiora"]:
        if col in fin.columns:
            rho = spearmanr(fin["mist"], fin[col], nan_policy="omit").statistic
            print(f"  mist vs {col:22s}: rho={rho:+.4f}")


if __name__ == "__main__":
    main()
