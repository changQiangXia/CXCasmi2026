#!/usr/bin/env python3
"""Pure-PyTorch 2D Molecular Graph (GINE) + 32-Substructure Token Cache (Zero PyG dependency).

Used by BOTH:
  - Phase 1: `DreaMS-v5-Tuned` (5-layer GINE molecule tower + physchem/Morgan skip)
  - Phase 2: `RawPeak-FLARE` (4-layer GINE atom tokens + 32 BRICS/functional-group substructure tokens)

100% pure PyTorch + RDKit (zero external graph packages), Kaggle T4/P100 offline-safe!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ATOM_SYMBOLS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si")
ATOM_SYM_TO_IDX = {s: i for i, s in enumerate(ATOM_SYMBOLS)}
HYB_TYPES = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
HYB_TO_IDX = {h: i for i, h in enumerate(HYB_TYPES)}

# Atom dim: 12 element one-hot + 6 hyb one-hot + 10 continuous/binary = 28 dims
ATOM_FEAT_DIM = 28
# Bond dim: 4 bond-type one-hot + 6 continuous/binary = 10 dims
BOND_FEAT_DIM = 10

# 32 chemically meaningful natural-product / metabolomics substructure SMARTS
SUBSTRUCTURE_SMARTS: tuple[str, ...] = (
    "[CX3](=O)[OX2H1,OX1-]",                # 0: carboxyl
    "[OX2H]c",                               # 1: phenol OH
    "[OX2H][CX4]",                           # 2: aliphatic alcohol OH
    "[CX3](=O)[OX2][#6]",                    # 3: ester / lactone
    "[CX3](=O)[NX3]",                        # 4: amide / lactam
    "[NX3;H2;!$(NC=O);!$([n])]",             # 5: primary amine
    "[NX3;H1;!$(NC=O);!$([n])]",             # 6: secondary amine
    "[NX3;H0;!$(NC=O);!$([n])]",             # 7: tertiary amine
    "[#6][CX3](=O)[#6]",                     # 8: ketone
    "[CX3H1](=O)[#6]",                       # 9: aldehyde
    "[OD2]([#6])[#6]",                       # 10: ether
    "[OX2][CH3]",                            # 11: methoxy
    "c1ccccc1",                              # 12: benzene ring
    "[a;r5]",                                # 13: 5-membered aromatic heterocycle/ring
    "[a;r6]",                                # 14: 6-membered aromatic ring
    "[nX2,nX3]",                             # 15: aromatic nitrogen
    "[oX2]",                                 # 16: aromatic oxygen (furan/etc.)
    "[sX2]",                                 # 17: aromatic sulfur (thiophene/etc.)
    "[C;R1]1[O;R1][C;R1][C;R1][C;R1][C;R1]1", # 18: pyranose / hexose sugar ring
    "[C;R1]1[O;R1][C;R1][C;R1][C;R1]1",      # 19: furanose / pentose ring
    "[CX3]=[CX3]",                           # 20: alkene
    "[CX2]#[CX2]",                           # 21: alkyne
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",    # 22: nitro
    "[SX4](=O)(=O)",                         # 23: sulfonyl / sulfate
    "[PX4](=O)([OX2,OX1-])",                 # 24: phosphate / phosphonate
    "[F,Cl,Br,I]",                           # 25: halogen
    "[#6;R2]",                               # 26: fused ring junction atom
    "[C;R1](=O)O[C;R1]",                     # 27: lactone
    "[NX2]=[CX3]",                           # 28: imine / oxime
    "[CX2]#[NX1]",                           # 29: nitrile
    "[SX2H,SX2]",                            # 30: thiol / thioether
    "[CX4;H3]",                              # 31: methyl group
)
N_SUBSTRUCTS = len(SUBSTRUCTURE_SMARTS)  # 32

_COMPILED_SMARTS: list[Chem.Mol] | None = None


def _get_compiled_smarts() -> list[Chem.Mol]:
    global _COMPILED_SMARTS
    if _COMPILED_SMARTS is None:
        _COMPILED_SMARTS = [Chem.MolFromSmarts(p) for p in SUBSTRUCTURE_SMARTS]
    return _COMPILED_SMARTS


def smiles_to_graph_arrays(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert one SMILES into compact numpy arrays:
      - atom_x:       [V, 28] float16
      - edge_index:   [2, E]  int32 (directed both ways)
      - edge_attr:    [E, 10] float16
      - sub_atom_mask:[32, V] uint8 (binary atom membership per substructure SMARTS)
      - sub_counts:   [32]    float16 (log1p match counts)
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return (
            np.zeros((1, ATOM_FEAT_DIM), dtype=np.float16),
            np.zeros((2, 0), dtype=np.int32),
            np.zeros((0, BOND_FEAT_DIM), dtype=np.float16),
            np.zeros((N_SUBSTRUCTS, 1), dtype=np.uint8),
            np.zeros((N_SUBSTRUCTS,), dtype=np.float16),
        )
    Chem.RemoveStereochemistry(mol)
    n_atoms = mol.GetNumAtoms()
    ri = mol.GetRingInfo()

    atom_x = np.zeros((n_atoms, ATOM_FEAT_DIM), dtype=np.float32)
    for i, a in enumerate(mol.GetAtoms()):
        sym_idx = ATOM_SYM_TO_IDX.get(a.GetSymbol(), len(ATOM_SYMBOLS))
        atom_x[i, sym_idx] = 1.0  # 0..11
        hyb_idx = HYB_TO_IDX.get(a.GetHybridization(), len(HYB_TYPES))
        atom_x[i, 12 + hyb_idx] = 1.0  # 12..17
        atom_x[i, 18] = min(a.GetDegree(), 6) / 6.0
        atom_x[i, 19] = np.clip(a.GetFormalCharge(), -2, 2) / 2.0
        atom_x[i, 20] = min(a.GetTotalNumHs(), 4) / 4.0
        atom_x[i, 21] = 1.0 if a.GetIsAromatic() else 0.0
        atom_x[i, 22] = 1.0 if a.IsInRing() else 0.0
        atom_x[i, 23] = 1.0 if ri.IsAtomInRingOfSize(i, 5) else 0.0
        atom_x[i, 24] = 1.0 if ri.IsAtomInRingOfSize(i, 6) else 0.0
        atom_x[i, 25] = 1.0 if (a.IsInRing() and not ri.IsAtomInRingOfSize(i, 5) and not ri.IsAtomInRingOfSize(i, 6)) else 0.0
        atom_x[i, 26] = min(a.GetMass(), 130.0) / 130.0
        atom_x[i, 27] = min(a.GetTotalValence(), 6) / 6.0

    src_list: list[int] = []
    dst_list: list[int] = []
    e_feats: list[list[float]] = []
    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        bt = b.GetBondType()
        b_single = 1.0 if bt == Chem.rdchem.BondType.SINGLE else 0.0
        b_double = 1.0 if bt == Chem.rdchem.BondType.DOUBLE else 0.0
        b_triple = 1.0 if bt == Chem.rdchem.BondType.TRIPLE else 0.0
        b_arom = 1.0 if bt == Chem.rdchem.BondType.AROMATIC else 0.0
        b_conj = 1.0 if b.GetIsConjugated() else 0.0
        b_ring = 1.0 if b.IsInRing() else 0.0
        b_r5 = 1.0 if ri.IsBondInRingOfSize(b.GetIdx(), 5) else 0.0
        b_r6 = 1.0 if ri.IsBondInRingOfSize(b.GetIdx(), 6) else 0.0
        # Cleavable single non-ring bond (key for MS/MS bond-cleavage fragmentation!)
        b_cleave = 1.0 if (b_single > 0.5 and b_ring < 0.5) else 0.0
        # Heteroatom-adjacent bond (C-O, C-N, C-S — prime CID cleavage site!)
        au_s, av_s = b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()
        b_het = 1.0 if (au_s != "C" or av_s != "C") else 0.0
        feat = [b_single, b_double, b_triple, b_arom, b_conj, b_ring, b_r5, b_r6, b_cleave, b_het]
        src_list.extend((u, v))
        dst_list.extend((v, u))
        e_feats.append(feat)
        e_feats.append(feat)

    if src_list:
        edge_index = np.asarray([src_list, dst_list], dtype=np.int32)
        edge_attr = np.asarray(e_feats, dtype=np.float16)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int32)
        edge_attr = np.zeros((0, BOND_FEAT_DIM), dtype=np.float16)

    sub_mask = np.zeros((N_SUBSTRUCTS, n_atoms), dtype=np.uint8)
    sub_counts = np.zeros((N_SUBSTRUCTS,), dtype=np.float32)
    for si, pat in enumerate(_get_compiled_smarts()):
        if pat is None:
            continue
        matches = mol.GetSubstructMatches(pat)
        if matches:
            sub_counts[si] = math.log1p(len(matches))
            for m in matches:
                for ai in m:
                    sub_mask[si, ai] = 1

    return atom_x.astype(np.float16), edge_index, edge_attr, sub_mask, sub_counts.astype(np.float16)


def _featurize_chunk(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a chunk of SMILES into flat CSR-like arrays for ultra-fast batch collation."""
    ax_list, ei_list, ea_list = [], [], []
    node_ptr = [0]
    edge_ptr = [0]
    sub_counts_list = []
    # Store compact substructure atom memberships as (sub_idx, local_atom_idx) pairs per graph
    sub_pair_s, sub_pair_a = [], []
    sub_pair_ptr = [0]

    for smi in smiles_chunk:
        ax, ei, ea, smask, sc = smiles_to_graph_arrays(smi)
        ax_list.append(ax)
        ei_list.append(ei)
        ea_list.append(ea)
        node_ptr.append(node_ptr[-1] + ax.shape[0])
        edge_ptr.append(edge_ptr[-1] + ei.shape[1])
        sub_counts_list.append(sc)
        s_idx, a_idx = np.nonzero(smask)
        sub_pair_s.append(s_idx.astype(np.uint8))
        sub_pair_a.append(a_idx.astype(np.uint16))
        sub_pair_ptr.append(sub_pair_ptr[-1] + len(s_idx))

    all_ax = np.concatenate(ax_list, axis=0) if ax_list else np.zeros((0, ATOM_FEAT_DIM), dtype=np.float16)
    all_ei = np.concatenate(ei_list, axis=1) if ei_list else np.zeros((2, 0), dtype=np.int32)
    all_ea = np.concatenate(ea_list, axis=0) if ea_list else np.zeros((0, BOND_FEAT_DIM), dtype=np.float16)
    all_sc = np.stack(sub_counts_list, axis=0) if sub_counts_list else np.zeros((0, N_SUBSTRUCTS), dtype=np.float16)
    all_sps = np.concatenate(sub_pair_s, axis=0) if sub_pair_s else np.zeros((0,), dtype=np.uint8)
    all_spa = np.concatenate(sub_pair_a, axis=0) if sub_pair_a else np.zeros((0,), dtype=np.uint16)
    return (
        all_ax,
        all_ei,
        all_ea,
        np.asarray(node_ptr, dtype=np.int64),
        np.asarray(edge_ptr, dtype=np.int64),
        (all_sc, all_sps, all_spa, np.asarray(sub_pair_ptr, dtype=np.int64)),
    )


def build_packed_graph_store(
    smiles_list: Sequence[str],
    *,
    num_workers: int = 8,
    chunk_size: int = 2048,
) -> dict[str, np.ndarray]:
    """Build a flat CSR packed molecular graph store for up to 760k+ molecules in parallel."""
    smis = [str(s) for s in smiles_list]
    chunks = [smis[i : i + chunk_size] for i in range(0, len(smis), chunk_size)]
    if num_workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            parts = list(ex.map(_featurize_chunk, chunks))
    else:
        parts = [_featurize_chunk(c) for c in chunks]

    ax_parts, ei_parts, ea_parts, sc_parts, sps_parts, spa_parts = [], [], [], [], [], []
    node_ptr = [0]
    edge_ptr = [0]
    sub_ptr = [0]
    for ax, ei, ea, nptr, eptr, (sc, sps, spa, sptr) in parts:
        n_off = node_ptr[-1]
        e_off = edge_ptr[-1]
        s_off = sub_ptr[-1]
        ax_parts.append(ax)
        ei_parts.append(ei)
        ea_parts.append(ea)
        sc_parts.append(sc)
        sps_parts.append(sps)
        spa_parts.append(spa)
        node_ptr.extend((nptr[1:] + n_off).tolist())
        edge_ptr.extend((eptr[1:] + e_off).tolist())
        sub_ptr.extend((sptr[1:] + s_off).tolist())

    return {
        "atom_x": np.concatenate(ax_parts, axis=0),
        "edge_index": np.concatenate(ei_parts, axis=1),
        "edge_attr": np.concatenate(ea_parts, axis=0),
        "node_ptr": np.asarray(node_ptr, dtype=np.int64),
        "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
        "sub_counts": np.concatenate(sc_parts, axis=0),
        "sub_pair_s": np.concatenate(sps_parts, axis=0),
        "sub_pair_a": np.concatenate(spa_parts, axis=0),
        "sub_pair_ptr": np.asarray(sub_ptr, dtype=np.int64),
    }


def collate_packed_graphs(
    store: dict[str, np.ndarray],
    mol_indices: np.ndarray,
    device: torch.device,
    *,
    include_substructs: bool = True,
) -> dict[str, torch.Tensor]:
    """Collate arbitrary `mol_indices` from a packed graph store into a single batched GPU graph."""
    node_ptr = store["node_ptr"]
    edge_ptr = store["edge_ptr"]
    atom_x_all = store["atom_x"]
    edge_idx_all = store["edge_index"]
    edge_attr_all = store["edge_attr"]

    ax_list, ei_list, ea_list, batch_list = [], [], [], []
    node_offset = 0
    for b_i, mi in enumerate(mol_indices.tolist()):
        ns, ne = int(node_ptr[mi]), int(node_ptr[mi + 1])
        es, ee = int(edge_ptr[mi]), int(edge_ptr[mi + 1])
        n_v = ne - ns
        ax_list.append(atom_x_all[ns:ne])
        if ee > es:
            ei_list.append(edge_idx_all[:, es:ee] + node_offset)
            ea_list.append(edge_attr_all[es:ee])
        batch_list.append(np.full(n_v, b_i, dtype=np.int64))
        node_offset += n_v

    B = len(mol_indices)
    ax = torch.as_tensor(np.concatenate(ax_list, axis=0), dtype=torch.float32, device=device)
    if ei_list:
        ei = torch.as_tensor(np.concatenate(ei_list, axis=1), dtype=torch.long, device=device)
        ea = torch.as_tensor(np.concatenate(ea_list, axis=0), dtype=torch.float32, device=device)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long, device=device)
        ea = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32, device=device)
    batch = torch.as_tensor(np.concatenate(batch_list, axis=0), dtype=torch.long, device=device)

    out = {"atom_x": ax, "edge_index": ei, "edge_attr": ea, "batch": batch, "num_graphs": B}
    if include_substructs:
        sc = torch.as_tensor(store["sub_counts"][mol_indices], dtype=torch.float32, device=device)
        sub_ptr = store["sub_pair_ptr"]
        sps_all = store["sub_pair_s"]
        spa_all = store["sub_pair_a"]
        g_idx_l, s_idx_l, a_idx_l = [], [], []
        n_off = 0
        for b_i, mi in enumerate(mol_indices.tolist()):
            ss, se = int(sub_ptr[mi]), int(sub_ptr[mi + 1])
            if se > ss:
                cnt = se - ss
                g_idx_l.append(np.full(cnt, b_i, dtype=np.int64))
                s_idx_l.append(sps_all[ss:se].astype(np.int64))
                a_idx_l.append(spa_all[ss:se].astype(np.int64) + n_off)
            n_off += int(node_ptr[mi + 1] - node_ptr[mi])
        out["sub_counts"] = sc
        if g_idx_l:
            out["sub_g"] = torch.as_tensor(np.concatenate(g_idx_l), dtype=torch.long, device=device)
            out["sub_s"] = torch.as_tensor(np.concatenate(s_idx_l), dtype=torch.long, device=device)
            out["sub_a"] = torch.as_tensor(np.concatenate(a_idx_l), dtype=torch.long, device=device)
        else:
            out["sub_g"] = torch.zeros((0,), dtype=torch.long, device=device)
            out["sub_s"] = torch.zeros((0,), dtype=torch.long, device=device)
            out["sub_a"] = torch.zeros((0,), dtype=torch.long, device=device)
    return out


class PureGINEBlock(nn.Module):
    """Pure-PyTorch GINE (Graph Isomorphism Network with Edge features) layer with pre-LN residual."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        agg = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg = F.gelu(x[src] + edge_emb)
            agg.index_add_(0, dst, msg)
        out = (1.0 + self.eps) * x + agg
        return h + self.mlp(out)


class PureGINEBackbone(nn.Module):
    """Multi-layer Pure-PyTorch GINE encoder returning both atom embeddings and pooled graph / 32-substructure tokens."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.atom_in = nn.Sequential(
            nn.Linear(ATOM_FEAT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(BOND_FEAT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([PureGINEBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        # Attention pooling head for global graph readout
        self.pool_gate = nn.Linear(hidden_dim, 1)
        # Learned substructure identity embeddings (32 SMARTS slots)
        self.sub_type_emb = nn.Embedding(N_SUBSTRUCTS, hidden_dim)
        self.sub_count_proj = nn.Linear(1, hidden_dim)

    def forward(
        self,
        atom_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        *,
        sub_g: torch.Tensor | None = None,
        sub_s: torch.Tensor | None = None,
        sub_a: torch.Tensor | None = None,
        sub_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Returns:
          - node_h:     [V_total, D]
          - graph_h:    [B, 2*D] (concat of attention-pooled + mean-pooled readout)
          - sub_tokens: [B, 32, D] (or None if sub_* not supplied)
          - sub_valid:  [B, 32] bool (True where substructure is present in molecule)
        """
        h = self.atom_in(atom_x)
        e = self.edge_in(edge_attr) if edge_attr.numel() > 0 else torch.zeros((0, self.hidden_dim), device=h.device, dtype=h.dtype)
        for layer in self.layers:
            h = layer(h, edge_index, e)
        h = self.final_norm(h)

        # Global mean pool + attention pool (computed in float32 for AMP stability)
        h_f = h.float()
        B = int(num_graphs)
        counts = torch.zeros(B, 1, device=h.device, dtype=torch.float32)
        counts.index_add_(0, batch, torch.ones((h.size(0), 1), device=h.device, dtype=torch.float32))
        mean_h = torch.zeros(B, self.hidden_dim, device=h.device, dtype=torch.float32)
        mean_h.index_add_(0, batch, h_f)
        mean_h = mean_h / counts.clamp_min(1.0)

        logits = self.pool_gate(h).float().squeeze(-1)  # [V_total]
        # Per-graph stabilized softmax via scatter max
        max_l = torch.full((B,), -1e9, device=h.device, dtype=torch.float32)
        max_l.scatter_reduce_(0, batch, logits, reduce="amax", include_self=True)
        exp_l = torch.exp((logits - max_l[batch]).clamp(-20.0, 20.0))
        sum_exp = torch.zeros(B, device=h.device, dtype=torch.float32)
        sum_exp.index_add_(0, batch, exp_l)
        attn_w = (exp_l / sum_exp[batch].clamp_min(1e-8)).unsqueeze(-1)
        attn_h = torch.zeros(B, self.hidden_dim, device=h.device, dtype=torch.float32)
        attn_h.index_add_(0, batch, h_f * attn_w)

        graph_h = torch.cat([attn_h, mean_h], dim=-1).to(h.dtype)

        sub_tokens = None
        sub_valid = None
        if sub_g is not None and sub_s is not None and sub_a is not None and sub_counts is not None:
            flat_idx = sub_g * N_SUBSTRUCTS + sub_s
            sub_sum = torch.zeros((B * N_SUBSTRUCTS, self.hidden_dim), device=h.device, dtype=torch.float32)
            sub_cnt = torch.zeros((B * N_SUBSTRUCTS, 1), device=h.device, dtype=torch.float32)
            if flat_idx.numel() > 0:
                sub_sum.index_add_(0, flat_idx, h_f[sub_a])
                sub_cnt.index_add_(0, flat_idx, torch.ones((flat_idx.numel(), 1), device=h.device, dtype=torch.float32))
            sub_mean = (sub_sum / sub_cnt.clamp_min(1.0)).view(B, N_SUBSTRUCTS, self.hidden_dim)
            sub_valid = (sub_cnt.view(B, N_SUBSTRUCTS) > 0.5)
            type_ids = torch.arange(N_SUBSTRUCTS, device=h.device)
            sub_tokens = (
                sub_mean.to(h.dtype)
                + self.sub_type_emb(type_ids).unsqueeze(0)
                + self.sub_count_proj(sub_counts.unsqueeze(-1).to(h.dtype))
            )
            sub_tokens = sub_tokens * sub_valid.unsqueeze(-1).to(h.dtype)

        return h, graph_h, sub_tokens, sub_valid


import math  # noqa: E402
