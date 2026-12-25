#!/usr/bin/env python3
"""Generate 4 publication-grade architecture & post-mortem figures for CXCasmi2026."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path("/root/autodl-tmp/CXCasmi2026")
OUT = ROOT / "assets/diagrams"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 220,
})


def box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155", title_color="#0F172A",
        body_color="#334155", title_fs=10.5, body_fs=8.5, lw=1.6, pad=0.012, radius=0.018):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_fs, color=body_color, linespacing=1.32, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.3, zorder=4)
    return patch


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.8, rad=0.0, ls="-", label="", lx=None, ly=None, lcolor=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 if lx is None else lx
        my = (y1 + y2) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=8.0, fontweight="bold",
                color=lcolor or color,
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.88), zorder=6)


# ==============================================================================
# FIGURE 1: Public vs Private LB Shakeup across all 50 Submissions + Gold Bands
# ==============================================================================
def make_fig1():
    rows = list(csv.DictReader((ROOT / "archive/SUBMISSION_LEDGER.csv").open()))
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.set_facecolor("#F8FAFC")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)

    groups = {
        "Independent Zero-NIST (S20a / S21 v2)": ("#059669", "D", 95),
        "Strong Downstream Override (S32b / S33b)": ("#0284C7", "s", 80),
        "BioNP 37->25 Full R2-25 Rerank (S54-T1A/T2/T2B)": ("#7C3AED", "^", 90),
        "Wave 1 & Wave 2 Pure-0.532 Overlays (Clean2 / P3 / P4 / P2)": ("#D97706", "o", 85),
        "Public 0.532 / 0.531 Anchors & Conservative": ("#DC2626", "X", 95),
        "Early Baselines & Other Experiments": ("#94A3B8", "o", 45),
    }

    def bucket(r):
        ref = int(r["ref"])
        w = r["wave"]
        if ref in (59458787, 59456704):
            return "Independent Zero-NIST (S20a / S21 v2)"
        if ref in (59564096, 59564098):
            return "Strong Downstream Override (S32b / S33b)"
        if ref in (59830977, 59828639, 59833214, 59827261):
            return "BioNP 37->25 Full R2-25 Rerank (S54-T1A/T2/T2B)"
        if "Wave-2" in w or "Wave-1" in w:
            return "Wave 1 & Wave 2 Pure-0.532 Overlays (Clean2 / P3 / P4 / P2)"
        if ref in (59741605, 59623339, 59598956, 59508016, 59623338):
            return "Public 0.532 / 0.531 Anchors & Conservative"
        return "Early Baselines & Other Experiments"

    plotted = set()
    for r in rows:
        b = bucket(r)
        col, mk, sz = groups[b]
        pub, priv = float(r["public_lb"]), float(r["private_lb"])
        lbl = b if b not in plotted else None
        plotted.add(b)
        ax.scatter(pub, priv, c=col, marker=mk, s=sz, edgecolors="#FFFFFF", linewidths=0.9, alpha=0.92, label=lbl, zorder=4)

    # Benchmark horizontal lines (exact official N=7,276 ranked teams cutoffs)
    benchmarks = [
        (0.433, "Gold Cutoff (#24 / 7,276): 0.433  [ #1 MarvinTMB = 0.509 | #2 Ignis = 0.486 ]", "#B45309", "--"),
        (0.381, "Silver Cutoff (#363, Top 5%): 0.381  [ Our Official: #372 Bronze (0.381) ]", "#475569", ":"),
        (0.370, "Public 0.532 Cliff (#1,126-#1,982, 857 tied): 0.370  (-0.162 drop!)", "#DC2626", "-."),
    ]
    for yv, txt, col, ls in benchmarks:
        ax.axhline(yv, color=col, linestyle=ls, linewidth=1.3, alpha=0.8, zorder=2)
        y_off = 0.0022 if yv != 0.381 else 0.0018
        ax.text(0.443, yv + y_off, txt, fontsize=8.1, fontweight="bold", color=col, va="bottom")

    # Annotated callouts for key submissions
    annots = [
        (0.508, 0.403, "S21 v2 (0.508 -> 0.403)\nBest Private (#84-#88, Top 1.2%!)\nIndependent Zero-NIST", (0.478, 0.415), "#059669"),
        (0.508, 0.395, "S33b (0.508 -> 0.395)\n#148-#153 Adaptive R1", (0.454, 0.394), "#0284C7"),
        (0.525, 0.393, "S54-T2 (0.525 -> 0.393)\n#163-#165 BioNP 37->25\n(+0.023 vs 0.532!)", (0.520, 0.410), "#7C3AED"),
        (0.537, 0.382, "Wave-2 P3 SafePlus\n(0.537 -> 0.382, #325-#362 Silver!)\nL3B=OFF beat P4/P2 (0.381)", (0.517, 0.348), "#D97706"),
        (0.532, 0.370, "0.532 Anchor\n(0.532 -> 0.370)", (0.483, 0.353), "#DC2626"),
    ]
    for x, y, txt, (tx, ty), col in annots:
        rad_v = -0.10 if col == "#DC2626" else 0.12
        ax.annotate(
            txt, xy=(x, y), xytext=(tx, ty),
            fontsize=8.0, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec=col, lw=1.4, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, connectionstyle=f"arc3,rad={rad_v}"),
            zorder=7,
        )

    ax.set_xlim(0.441, 0.547)
    ax.set_ylim(0.344, 0.448)
    ax.set_xlabel("Public Leaderboard MRR@25  (~125 molecules, 1 Rank-1 flip ~ +/-0.008)", fontsize=10.5, fontweight="bold", color="#1E293B", labelpad=8)
    ax.set_ylabel("Private Leaderboard MRR@25  (~275 hidden timsTOF NPs)", fontsize=10.5, fontweight="bold", color="#1E293B", labelpad=8)
    ax.set_title("CASMI 2026 All 50 Submissions: Public Overfitting vs Private Generalization (N=7,276)", fontsize=13.0, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95)
    plt.tight_layout()
    fig.savefig(OUT / "fig1_public_vs_private_shakeup.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 2: Our Final Wave-2 Pipeline Architecture (P3 SafePlus / P4 Full)
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.96, "Our Final Wave-2 Architecture (P3 SafePlus / P4 Full — Pure 0.532 Base + Zero-Leak Multi-Lane Overlay)",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.922, "42/42 upstream cells untouched | Per-molecule fail-closed safety | 0.532 -> 0.537 Public & 0.370 -> 0.382 Private",
            ha="center", va="center", fontsize=9.2, color="#475569")

    # Stage 1: Inputs & Base
    box(ax, 0.02, 0.55, 0.17, 0.25, "1. Query MS/MS", "Pos / Neg / Dual scans\nMulti-CE (20/40/60 eV)\n14-Adduct Neutral Mass\n& Unsup. PPM Calibration\n(med_off: -1.7 to -2.3 ppm)",
        fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A")
    box(ax, 0.02, 0.17, 0.17, 0.25, "Pure 0.532 Base", "42/42 Cells Frozen\nOutputs Base-25 list\n+ RAM Cache (Base-25 only):\nICEBERG, GLACIER,\nV11, V10, V9, V7CP",
        fc="#F1F5F9", ec="#64748B", title_color="#1E293B")

    # Stage 2: Candidate Pool
    box(ax, 0.24, 0.62, 0.18, 0.20, "2A. BioNP-547k", "Dual-Encoder (S38+S39)\n547,478 Natural Products\n+/-12 ppm -> Top-12 Novel\n(54.1% public NP C3 recall)",
        fc="#ECFDF5", ec="#059669", title_color="#065F46")
    box(ax, 0.24, 0.28, 0.18, 0.22, "2B. Candidate Slate", "Base-25 + Novel-12\n(up to 37 candidates)\nRAM Parity Rule:\nMask ICE/GL/V11 = NaN\non all Novel-12 rows!",
        fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E")

    # Stage 3: 3 Independent Zero-ICEBERG Neural Families
    bg = FancyBboxPatch((0.46, 0.15), 0.23, 0.70, boxstyle="round,pad=0.012,rounding_size=0.02",
                        facecolor="#F5F3FF", edgecolor="#7C3AED", linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(bg)
    ax.text(0.575, 0.825, "3. Three Independent Families", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color="#5B21B6", zorder=2)
    ax.text(0.575, 0.793, "(Zero-ICEBERG, 0-Leak Trained)", ha="center", va="center",
            fontsize=8.2, color="#6D28D9", zorder=2)

    box(ax, 0.48, 0.60, 0.19, 0.15, "Block 1: Forward+Graph", "2x V12-XL (s42, s137)\n+ 1x V14-D3 (s42, 3-hop)\nWeights: 1.15 V12 + 1.30 V14",
        fc="#FFFFFF", ec="#7C3AED", title_fs=9.3, body_fs=7.9)
    box(ax, 0.48, 0.40, 0.19, 0.15, "Block 2: Cross-Attention", "2x S56-v2 (s42, s137)\nPeak <-> Substructure\nHard-isomer trained",
        fc="#FFFFFF", ec="#7C3AED", title_fs=9.3, body_fs=7.9)
    box(ax, 0.48, 0.20, 0.19, 0.15, "Block 3: Bi-Encoder", "Pure S38 (w38 = 1.00)\nEliminates baseline FPs\n(2 -> 0 on CLEAN_F0)",
        fc="#FFFFFF", ec="#7C3AED", title_fs=9.3, body_fs=7.9)

    # Stage 4: Multi-Lane Decision & Safety Gates
    box(ax, 0.74, 0.56, 0.24, 0.29, "4. Multi-Lane R1 Parliament",
        "L3A Mass Rescue: |ppm0-ctr|>9.5\nL1 Self3P (lm<0.80): >=2/3 top-1,\n    bm>=0.50, mm>0.15, common fin.\nL2 V11 RAM Verifier (ig_drop<0)\nGuards: Noncomp + NegAcid (8:1)\nL3B (lm>=0.80): OFF in P3 SafePlus!",
        fc="#FFF7ED", ec="#EA580C", title_color="#9A3412", title_fs=9.8, body_fs=7.9)

    box(ax, 0.74, 0.27, 0.24, 0.21, "5. KEEP1 R2-25 Refiners",
        "Guarded MASS-TOP8 (Ranks 2-8,\n    calibrated polarity only)\nR2-Swap (KEEP1, ANY lm):\n    bm>=0.80, mm>0.25 (12W / 0L)",
        fc="#F0FDF4", ec="#16A34A", title_color="#166534", title_fs=9.8, body_fs=8.0)

    box(ax, 0.74, 0.06, 0.24, 0.13, "6. Fail-Closed Output",
        "Pre-written 0.532 fallback if\ntimeout (>8.6h) or error -> 0 errs!",
        fc="#0F172A", ec="#0F172A", title_color="#FFFFFF", body_color="#CBD5E1", title_fs=9.8, body_fs=8.0)

    # Arrows
    arrow(ax, 0.19, 0.71, 0.24, 0.71, "#059669")
    arrow(ax, 0.19, 0.62, 0.24, 0.44, "#2563EB")
    arrow(ax, 0.19, 0.33, 0.24, 0.37, "#64748B")
    arrow(ax, 0.33, 0.62, 0.33, 0.50, "#059669")
    arrow(ax, 0.42, 0.42, 0.46, 0.48, "#7C3AED", lw=2.2)
    arrow(ax, 0.69, 0.62, 0.74, 0.68, "#EA580C", lw=2.0)
    arrow(ax, 0.69, 0.40, 0.74, 0.38, "#16A34A", lw=2.0)
    # Clean underneath polyline for RAM V11 + ICE/GL veto (zero box overlap!)
    ax.plot([0.105, 0.105, 0.715, 0.715], [0.158, 0.085, 0.085, 0.61],
            color="#64748B", lw=1.7, ls="--", zorder=4)
    arrow(ax, 0.715, 0.61, 0.74, 0.61, "#64748B", lw=1.7, ls="--")
    ax.text(0.41, 0.085, "RAM V11 + ICE/GL Veto (0.0s GPU, Base-25 only)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#475569",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.9), zorder=6)
    arrow(ax, 0.86, 0.56, 0.86, 0.48, "#475569")
    arrow(ax, 0.86, 0.27, 0.86, 0.19, "#0F172A")

    plt.tight_layout()
    fig.savefig(OUT / "fig2_our_wave2_architecture.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Gold-Medal Blueprint (0.45-0.51) vs Public-Stack Overlay (0.37-0.39)
# ==============================================================================
def make_fig3():
    fig, ax = plt.subplots(figsize=(13.5, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.965, "Why Gold Reached 0.45-0.51 Private While Public-0.532 Stacks Collapsed to 0.37-0.39",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.928, "Synthesis of #1 MarvinTMB (0.509), #2 Ignis (0.486), #3 Camaro (0.473), #4 Jensen (0.465), #8 DrHB (0.453), #12 deano (0.447)",
            ha="center", va="center", fontsize=8.8, color="#475569")

    # TOP HALF: GOLD MEDAL ARCHITECTURE
    g_bg = FancyBboxPatch((0.02, 0.44), 0.96, 0.45, boxstyle="round,pad=0.01,rounding_size=0.02",
                          facecolor="#FFFBEB", edgecolor="#D97706", linewidth=2.0, zorder=1)
    ax.add_patch(g_bg)
    ax.text(0.04, 0.862, "GOLD-MEDAL PARADIGM (Private LB: 0.433 - 0.509, Top 24 | Independent & Zero Public-Stack Anchoring)",
            ha="left", va="center", fontsize=10.4, fontweight="bold", color="#92400E", zorder=2)

    box(ax, 0.04, 0.52, 0.20, 0.28, "Pillar 1: Data Flywheel",
        "Retrain Pos+Neg timsTOF\nForward Simulator (GLACIER)\n-> Simulate 3M - 29M Spectra\nover 1M - 6M Unseen NPs!\n(+0.084 single jump in #12)",
        fc="#FEF3C7", ec="#D97706", title_color="#78350F", title_fs=9.5, body_fs=8.0)

    box(ax, 0.28, 0.52, 0.21, 0.28, "Pillar 2: 100M + Class 3",
        "PubChem 90M-106M Index\n+ RDKit Stereo->Tautomer Dedup\n+ True Class-3 Generation:\n  * Qwen3.5-0.8B Spec->SMILES\n  * Analog Edits / BRICS (+0.069!)",
        fc="#ECFDF5", ec="#059669", title_color="#065F46", title_fs=9.5, body_fs=7.9)

    box(ax, 0.53, 0.52, 0.21, 0.28, "Pillar 3: Fine-Grained Rerank",
        "Break the 94% Isomer Wall:\n  * Candidate x Peak Axial Attn\n    (penalize missing pred peaks)\n  * 80ch Pairwise FP Attention\n  * Net Support: logP(spec)-logP(f)",
        fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A", title_fs=9.5, body_fs=7.9)

    box(ax, 0.78, 0.52, 0.18, 0.28, "Pillar 4: Pure CV",
        "Strict Family/Scaffold Split\nDrop Instrument Shortcuts\nZero Popularity Shortcuts\nIgnore 125-mol Public LB!\n(CV-Priv r = +0.87 to +0.96)",
        fc="#F5F3FF", ec="#7C3AED", title_color="#4C1D95", title_fs=9.5, body_fs=7.9)

    arrow(ax, 0.24, 0.66, 0.28, 0.66, "#D97706", lw=2.2)
    arrow(ax, 0.49, 0.66, 0.53, 0.66, "#059669", lw=2.2)
    arrow(ax, 0.74, 0.66, 0.78, 0.66, "#2563EB", lw=2.2)
    # Flywheel feedback arc cleanly underneath Pillar 1 & Pillar 2 (zero text overlap!)
    arrow(ax, 0.38, 0.505, 0.14, 0.505, "#B45309", lw=1.8, rad=-0.14, ls="--",
          label="Data Flywheel: Retrain Retrievers & De Novo on Simulated NPs", lx=0.26, ly=0.460)

    # BOTTOM HALF: PUBLIC-STACK OVERLAY TRAP (INCLUDING OUR LATE WAVE)
    p_bg = FancyBboxPatch((0.02, 0.04), 0.96, 0.35, boxstyle="round,pad=0.01,rounding_size=0.02",
                          facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.8, zorder=1)
    ax.add_patch(p_bg)
    ax.text(0.04, 0.362, "PUBLIC-STACK OVERLAY CEILING (0.532 Anchor = 0.370 | Our Wave-2 = 0.382 | Our S54-T2 = 0.393 | Independent S21 = 0.403)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#991B1B", zorder=2)

    box(ax, 0.04, 0.08, 0.21, 0.23, "Real Spectra Only",
        "Only 270k train molecules\n(heavy synthetic/Orbitrap bias)\nNo multi-million NP\nsimulated data flywheel",
        fc="#FFFFFF", ec="#DC2626", title_color="#991B1B", title_fs=9.3, body_fs=7.9)

    box(ax, 0.29, 0.08, 0.21, 0.23, "Base-25 + BioNP-547k",
        "Anchored to 0.532's Base-25\nBioNP covers public NPs only\n(0% recall on truly novel\nout-of-DB Class-3 NPs)",
        fc="#FFFFFF", ec="#DC2626", title_color="#991B1B", title_fs=9.3, body_fs=7.9)

    box(ax, 0.54, 0.08, 0.21, 0.23, "KEEP1 / Narrow Overlays",
        "Strict R1-only rules protect\n125-mol Public LB (0.537),\nbut lock in 0.532's overfitted\nR2-25 (-0.011 vs S54-T2!)",
        fc="#FFFFFF", ec="#DC2626", title_color="#991B1B", title_fs=9.3, body_fs=7.9)

    box(ax, 0.79, 0.08, 0.17, 0.23, "Selection Trap",
        "Picking by Public 0.537\nleft S21 v2 (0.403) &\nS54-T2 (0.393) unselected\n(-0.022 Private cost!)",
        fc="#FFFFFF", ec="#DC2626", title_color="#991B1B", title_fs=9.3, body_fs=7.9)

    arrow(ax, 0.25, 0.195, 0.29, 0.195, "#DC2626", lw=1.8)
    arrow(ax, 0.50, 0.195, 0.54, 0.195, "#DC2626", lw=1.8)
    arrow(ax, 0.75, 0.195, 0.79, 0.195, "#DC2626", lw=1.8)

    plt.tight_layout()
    fig.savefig(OUT / "fig3_gold_vs_ours_architecture.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 4: The Two Core Mass-Spec Bottlenecks (Class 1/2/3 & Isomer Wall)
# ==============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2))
    fig.suptitle("Visual Guide to the Two Core Mass-Spec Bottlenecks in CASMI 2026",
                 fontsize=13.5, fontweight="bold", color="#0F172A", y=0.97)

    # LEFT: 3 Question Classes + Dedup
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    ax1.text(0.50, 0.93, "A. Three Molecule Classes (Community Est., #74)",
             ha="center", va="center", fontsize=11, fontweight="bold", color="#1E293B")

    box(ax1, 0.04, 0.66, 0.92, 0.20, "Class 1: Open-Book Match (Est. ~16%)",
        "Reference spectrum exists in library -> High spectral cosine / entropy wins.\nTrap: Library isomer lookalikes & Public-125 overfitting on popularity.",
        fc="#ECFDF5", ec="#059669", title_color="#065F46", title_fs=9.8, body_fs=8.4)

    box(ax1, 0.04, 0.39, 0.92, 0.22, "Class 2: Known Structure, No Reference Spectrum (Est. ~45%)",
        "Molecule exists in PubChem/COCONUT, never measured by MS/MS.\nKey Levers: 100M PubChem lookup + RDKit (RemoveStereo -> Tautomer)\nreclaims 52.5% duplicate slots + Forward/Axial Isomer Rerankers!",
        fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A", title_fs=9.8, body_fs=8.3)

    box(ax1, 0.04, 0.10, 0.92, 0.23, "Class 3: Truly Novel Natural Product (Est. ~39%)",
        "Structure does NOT exist in PubChem OR COCONUT (0% DB recall!).\nKey Levers: End-to-end Spectrum->SMILES (#2: +0.069 pure C3 MRR!),\nAnalog-Seeded 1-Step Edits & BRICS Recombination (#3, #16, #23).",
        fc="#FEF3C7", ec="#D97706", title_color="#92400E", title_fs=9.8, body_fs=8.3)

    arrow(ax1, 0.50, 0.66, 0.50, 0.61, "#475569", lw=1.6)
    arrow(ax1, 0.50, 0.39, 0.50, 0.33, "#475569", lw=1.6)
    ax1.text(0.50, 0.04, "Harder & Higher Private-LB Payoff  --->", ha="center", va="center",
             fontsize=9.2, fontweight="bold", color="#B45309")

    # RIGHT: Isomer Wall — Measured vs Candidate A (True) vs Candidate B (Wrong Isomer)
    ax2.set_facecolor("#F8FAFC")
    mzs = np.array([85, 112, 138, 165, 194, 221, 268, 312, 345])
    meas = np.array([0.45, 0.95, 0.35, 0.02, 0.72, 0.01, 0.58, 0.28, 0.85])
    cand_true = np.array([0.42, 0.90, 0.38, 0.00, 0.68, 0.00, 0.55, 0.25, 0.82])
    cand_wrong = np.array([0.44, 0.92, 0.34, 0.62, 0.05, 0.54, 0.52, 0.26, 0.84])

    # Plot 3 stacked mini-tracks inside ax2 via y-offsets
    ax2.axhline(2.15, color="#CBD5E1", lw=0.8)
    ax2.axhline(1.05, color="#CBD5E1", lw=0.8)
    ax2.axhline(0.0, color="#334155", lw=1.0)

    # Highlight diagnostic region m/z >= 150
    ax2.axvspan(150, 360, color="#FEF9C3", alpha=0.45, zorder=0)
    ax2.text(255, 3.12, "Diagnostic Region (m/z >= 150, >=5% intensity)\n80% of strong peaks separate same-formula isomers!",
             ha="center", va="top", fontsize=8.3, fontweight="bold", color="#854D0E")

    # Track 1: Measured Query Spectrum (y in [2.15, 3.0])
    for m, h in zip(mzs, meas):
        c = "#0F172A" if m < 150 else ("#059669" if h >= 0.1 else "#94A3B8")
        ax2.vlines(m, 2.15, 2.15 + h * 0.72, color=c, lw=3.2, zorder=3)
    ax2.text(60, 2.98, "Measured Query", fontsize=8.8, fontweight="bold", color="#0F172A")

    # Track 2: True Isomer Predicted (y in [1.05, 1.95])
    for m, h in zip(mzs, cand_true):
        c = "#64748B" if m < 150 else "#059669"
        ax2.vlines(m, 1.05, 1.05 + h * 0.72, color=c, lw=3.2, zorder=3)
    ax2.text(60, 1.88, "True Isomer (Pred)", fontsize=8.8, fontweight="bold", color="#059669")
    ax2.annotate("Matches key\nhigh-m/z peak!", xy=(194, 1.56), xytext=(156, 1.86),
                 fontsize=7.6, fontweight="bold", color="#059669",
                 arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.2))

    # Track 3: Wrong Same-Formula Isomer Predicted (y in [0.0, 0.90])
    for m, h in zip(mzs, cand_wrong):
        is_phantom = m in (165, 221)
        c = "#DC2626" if is_phantom else ("#64748B" if m < 150 else "#94A3B8")
        ax2.vlines(m, 0.0, h * 0.72, color=c, lw=3.2, zorder=3)
    ax2.text(60, 0.85, "Wrong Isomer (Pred)", fontsize=8.8, fontweight="bold", color="#DC2626")
    ax2.annotate("Phantom peaks!\n(Predicted but\nmissing in query)", xy=(221, 0.40), xytext=(232, 0.66),
                 fontsize=7.5, fontweight="bold", color="#DC2626",
                 arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.2))
    ax2.annotate("Misses m/z 194!", xy=(194, 0.06), xytext=(154, 0.78),
                 fontsize=7.5, fontweight="bold", color="#DC2626",
                 arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.2))

    ax2.set_xlim(55, 365)
    ax2.set_ylim(-0.08, 3.25)
    ax2.set_yticks([])
    ax2.set_xlabel("Fragment m/z (Da) — Axial Attention compares candidates peak-by-peak",
                   fontsize=8.8, fontweight="bold", color="#1E293B", labelpad=6)
    ax2.set_title("B. The Isomer Wall (83-94% of DB Misses)", fontsize=11, fontweight="bold", color="#1E293B", pad=8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig4_mass_spec_bottlenecks.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 5: Our 13-Day Exploration Trajectory (7 Phases, All 50 Submissions)
# ==============================================================================
def make_fig5():
    rows = list(csv.DictReader((ROOT / "archive/SUBMISSION_LEDGER.csv").open()))
    xs = np.array([int(r["idx"]) for r in rows])
    pubs = np.array([float(r["public_lb"]) for r in rows])
    privs = np.array([float(r["private_lb"]) for r in rows])

    fig = plt.figure(figsize=(14.0, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 0.95], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax_flow = fig.add_subplot(gs[1])

    # ---- TOP PANEL: Chronological Public vs Private Dual-Curve across 7 Phases ----
    ax.set_facecolor("#F8FAFC")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)

    # Exact submission idx spans from SUBMISSION_LEDGER.csv:
    # Check phases cleanly by idx:
    # P1 (1-9): Dec 2-3 Early Baselines & S1-S4
    # P2 (10-16): Dec 4-5 Wave 5-7 FLARE & S12b (0.526)
    # P3 (17-20): Dec 5-6 Wave 8-9 FIORA Detour
    # P4 (21-22): Dec 6 Independent Peak (S20a 0.394 -> S21 v2 0.403!)
    # P5 (23-35): Dec 7-10 Pivot to 0.531 Base (S28-S37, incl. S33b 0.395)
    # P6 (36-45): Dec 12-13 0.532 Anchor + S52 + S54 BioNP 37->25 (T2 0.393!)
    # P7 (46-50): Dec 14 Wave 1 & Wave 2 Pure-0.532 Overlays (P3 0.537 -> 0.382)
    phases = [
        (0.5, 9.5,  "P1: Dec 2-3\nBaselines & S1-S4", "#E2E8F0", "#475569", 0.558),
        (9.5, 17.5, "P2: Dec 4-5\nFLARE & S12b", "#DBEAFE", "#1D4ED8", 0.558),
        (17.5, 21.5,"P3: Dec 5-6\nFIORA", "#FEE2E2", "#B91C1C", 0.558),
        (21.5, 23.5,"P4: Dec 6\nS21!", "#D1FAE5", "#047857", 0.540),
        (23.5, 35.5,"P5: Dec 7-10\n0.531 Pivot (S28-S37)", "#FEF3C7", "#B45309", 0.558),
        (35.5, 45.5,"P6: Dec 12-13\n0.532 + S54 37->25", "#EDE9FE", "#6D28D9", 0.558),
        (45.5, 50.8,"P7: Dec 14\nWave 1-2", "#FFEDD5", "#C2410C", 0.558),
    ]
    for x0, x1, lbl, bgc, tc, ly in phases:
        ax.axvspan(x0, x1, color=bgc, alpha=0.45, zorder=0)
        ax.text((x0 + x1) / 2, ly, lbl, ha="center", va="top", fontsize=7.5, fontweight="bold", color=tc, zorder=3)

    # Plot curves
    ax.plot(xs, pubs, color="#EA580C", lw=2.0, ls="--", marker="o", markersize=4.5, alpha=0.88,
            label="Public LB MRR@25 (~125 mols)", zorder=4)
    ax.plot(xs, privs, color="#059669", lw=2.5, ls="-", marker="D", markersize=5.0, alpha=0.95,
            label="Private LB MRR@25 (~275 mols)", zorder=5)

    # Reference horizontal lines
    ax.axhline(0.381, color="#475569", lw=1.2, ls=":", alpha=0.85, zorder=2)
    ax.text(1.0, 0.3835, "Silver Cutoff (#363): 0.381", fontsize=7.6, fontweight="bold", color="#475569")
    ax.axhline(0.370, color="#DC2626", lw=1.1, ls="-.", alpha=0.75, zorder=2)
    ax.text(50.3, 0.358, "Public 0.532 Cliff: 0.370 (#1,126-#1,982)", fontsize=7.6, fontweight="bold", color="#DC2626", ha="right")

    # Key milestone callouts on exact submission indices
    by_ref = {int(r["ref"]): (int(r["idx"]), float(r["public_lb"]), float(r["private_lb"])) for r in rows}
    callouts = [
        (59377946, "priv", "S12b\n0.526->0.382", (12.0, 0.415), "#1D4ED8"),
        (59458787, "priv", "S21 v2 (Peak!)\n0.508->0.403\n(#84-#88 Silver)", (21.5, 0.440), "#047857"),
        (59564096, "priv", "S33b\n0.508->0.395", (29.8, 0.430), "#B45309"),
        (59741605, "priv", "0.532 Anchor\n0.532->0.370", (35.5, 0.335), "#DC2626"),
        (59830977, "priv", "S54-T2 (37->25)\n0.525->0.393", (41.2, 0.432), "#6D28D9"),
        (59873884, "pub",  "Wave-2 P3\n0.537->0.382", (47.8, 0.482), "#C2410C"),
    ]
    for ref, which, txt, (tx, ty), col in callouts:
        ix, pu, pr = by_ref[ref]
        yv = pr if which == "priv" else pu
        ax.annotate(
            txt, xy=(ix, yv), xytext=(tx, ty),
            fontsize=7.6, fontweight="bold", color="#0F172A", ha="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=col, lw=1.3, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, connectionstyle="arc3,rad=0.10"),
            zorder=7,
        )

    ax.set_xlim(0.5, 51.0)
    ax.set_ylim(0.322, 0.565)
    ax.set_xlabel("Chronological Submission Index (#1 on Dec 2  --->  #50 on Dec 14, 2026)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax.set_ylabel("MRR@25 Score", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax.set_title("Our 13-Day Exploration Trajectory: Chronological Public vs Private LB Evolution (All 50 Submissions)",
                 fontsize=13.0, fontweight="bold", color="#0F172A", pad=10)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95)

    # ---- BOTTOM PANEL: 7-Phase Strategic Evolution & Two Crucial Forks ----
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    ax_flow.axis("off")
    ax_flow.text(0.50, 0.94, "Strategic Evolution & Key Decision Forks Across the 7 Exploration Phases",
                 ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A")

    cards = [
        ("P1 (Dec 2-3)", "Baselines ->\nDreaMS + FRNet\nPub 0.524\nPriv 0.382", "#F1F5F9", "#475569"),
        ("P2 (Dec 4-5)", "FLARE + KEEP1\nSafe Residual\nS12b: 0.526\nPriv 0.382", "#EFF6FF", "#2563EB"),
        ("P3 (Dec 5-6)", "FIORA Detour\nPub fell -> 0.494\nKilled FIORA +\nBuilt 5 Gates", "#FEF2F2", "#DC2626"),
        ("P4 (Dec 6)", "Independent Peak\nS19-H1P + Fwd384\nS21 v2: 0.508\nPriv 0.403!", "#ECFDF5", "#059669"),
        ("P5 (Dec 7-10)", "FORK A: 0.531\nS33b: 0.395\nV12/V14 built\n0.531: 0.367-0.376", "#FEFCE8", "#CA8A04"),
        ("P6 (Dec 12-13)", "S54 BioNP 37->25\n+S55/S56-v2\nT2: 0.525\nPriv 0.393!", "#F5F3FF", "#7C3AED"),
        ("P7 (Dec 14)", "FORK B: Pure 0.532\n3P+L3A+L2+R2Sw\nP3: 0.537\nPriv 0.382", "#FFF7ED", "#EA580C"),
    ]
    w_c = 0.110
    step = 0.141
    xs_c = [0.018 + i * step for i in range(len(cards))]
    for i, (title, body, fc, ec) in enumerate(cards):
        x0 = xs_c[i]
        box(ax_flow, x0, 0.34, w_c, 0.49, title, body, fc=fc, ec=ec, title_color=ec,
            title_fs=8.5, body_fs=7.4, lw=1.6, pad=0.005, radius=0.014)
        if i < len(cards) - 1:
            arrow(ax_flow, x0 + w_c + 0.007, 0.585, xs_c[i + 1] - 0.007, 0.585, "#475569", lw=1.6)

    # Bottom takeaway banners pointing to Fork A and Fork B
    box(ax_flow, 0.14, 0.04, 0.36, 0.18,
        "Key Turning Point #1 (Fork A: Dec 7)",
        "Left independent S21 v2 (0.403 Priv) to chase Public 0.531/0.532 (-0.022 Priv cost)",
        fc="#FEF2F2", ec="#DC2626", title_color="#991B1B", title_fs=8.4, body_fs=7.5, lw=1.3, pad=0.006)
    box(ax_flow, 0.54, 0.04, 0.43, 0.18,
        "Key Turning Point #2 (Fork B: Dec 14)",
        "Retreated from S54 37->25 (0.393) to Pure-0.532 R1-only (0.382); P3 L3B=OFF beat P4/P2 (0.381)",
        fc="#FFF7ED", ec="#EA580C", title_color="#9A3412", title_fs=8.4, body_fs=7.5, lw=1.3, pad=0.006)

    arrow(ax_flow, xs_c[4] + w_c / 2, 0.33, 0.43, 0.23, "#DC2626", lw=1.4, ls="--")
    arrow(ax_flow, xs_c[6] + w_c / 2, 0.33, 0.80, 0.23, "#EA580C", lw=1.4, ls="--")

    plt.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.03)
    fig.savefig(OUT / "fig5_our_exploration_roadmap.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    for p in sorted(OUT.glob("*.png")):
        print(f"GENERATED: {p.name} ({p.stat().st_size/1024:.1f} KB)")
