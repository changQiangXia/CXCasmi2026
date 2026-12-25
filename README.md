# Enveda CASMI 2026 — Plain-Language Research, Code & Post-Mortem Archive (`CXCasmi2026`)

> **[English](README.md)** | **[简体中文](README.zh-CN.md)**

---

## 1. The Competition in 30 Seconds (Plain English)

- **The Task**: Given a tandem mass spectrum (MS/MS — what happens when you smash an unknown natural-product molecule into fragments and measure their masses and intensities), predict its **2D chemical structure (SMILES)**.
- **The Metric**: Up to **25 ranked guesses** per molecule, scored by **MRR@25** (1st place hit = `1.0`, 2nd = `0.5`, 5th = `0.2`, miss = `0.0`).
- **The Scale & The Twist**: **7,276 final ranked teams (7,425 pre-cleanup) and 262,000+ submissions** competed on **~400 hidden `timsTOF` natural-product molecules** — **~125 on Public LB (31%)** and **~275 on Private LB (69%)**.
- **The Big Takeaway**: The popular public `0.532` notebook stack was heavily overfitted to those ~125 Public molecules and crashed to **`0.370` Private** (`857` teams tied at `#1,126–#1,982`). Our final **Wave-2** overlays pushed Public to `0.537` and genuinely lifted Private to **`0.381–0.382`** (Official Rank **`#372 / 7,276`**, Top `5.11%` **Bronze Medal**, just 9 spots shy of Silver `#363 = 0.381`, while Slot 5 **`P3 SafePlus = 0.382`** itself sits inside Silver `#325–#362`!). Even more striking, our **highest-scoring Private runs were our earlier independent zero-NIST pipeline `S21 v2` (`0.403`, `#84–#88`, Top `1.2%` High Silver!) and our full R2–25 `BioNP 37→25` reranker `S54-T2` (`0.393`, `#163–#165`)**.

![Public vs Private LB Shakeup Across All 50 Submissions](assets/diagrams/fig1_public_vs_private_shakeup.png)
*Figure 1: All 50 of our scored submissions (Public vs Private MRR@25). Higher Public scores on the right were anchored to the `0.532` public stack and inherited its `-0.16` shakeup; independent zero-NIST models (`S21 v2`, `0.403`) and full `BioNP 37→25` reranking (`S54-T2`, `0.393`) generalized far better on Private LB.*

---

## 2. Results Snapshot: Our Best Runs vs Leaderboard Benchmarks

| Route / Submission | Kaggle Ref | Public LB (~125 mols) | **Private LB (~275 mols)** | Shakeup | Δ vs `0.532` (`0.370`) | Plain-English Summary |
|---|---|---:|---:|---:|---:|---|
| **Best Independent Pipeline (`S21 v2`)** | `59458787` | `0.508` | **`0.403`** | `-0.105` | **`+0.033`** | *Unselected (`#84–#88`, Top `1.2%` High Silver!)* — Independent `S20a + 2×S20-XPhys-Fwd384`, zero-NIST, NOT anchored to `0.532` |
| **Strong Downstream Override (`S33b`)** | `59564096` | `0.508` | **`0.395`** | `-0.113` | **`+0.025`** | *Unselected (`#148–#153` Silver)* — Standalone `D2 + DNX` adaptive Rank-1 override on `0.531` |
| **Best `0.532` Reranker (`S54-T2`)** | `59830977` | `0.525` | **`0.393`** | `-0.132` | **`+0.023`** | *Unselected (`#163–#165` Silver)* — Full `R2–25` reranking with `BioNP 37→25` 8-Judge (`+S55 +S56-v2`); dipped on Public, crushed Private! |
| **Wave 1 `Clean2`** | `59864509` | `0.532` | **`0.383`** | `-0.149` | **`+0.013`** | *Unselected (`#286–#324` Silver)* — Pure `0.532` + zero-leak 3-family Rank-1 voting (`0.80/0.50`) |
| **Wave 2 Slot 5 `P3 SafePlus` v3** | `59873884` | **`0.537`** | **`0.382`** | `-0.155` | **`+0.012`** | Best Public LB & Best Wave-2 Private (`#325–#362` Silver; `L3B=OFF` + `cdx` 5 safety fixes + `R2-Swap`) |
| **Wave 2 `P4 Full` / `P2` (Official)** | `59871114` / `59871117` | **`0.537`** | **`0.381`** | `-0.156` | **`+0.011`** | **Official Final Standing: `#372 / 7,276` (Top `5.11%` Bronze, 9 spots shy of Silver `#363`)** |
| **Public `0.532` Control Anchor** | `59741605` | `0.532` | `0.370` | **`-0.162`** | `0.000` | Public-notebook cliff (`857` teams tied at **`#1,126–#1,982`**) |
| **Gold Medal Benchmarks (Top 24)** | — | — | **`0.509` (`#1`) / `0.433` (`#24`)** | — | `+0.139` / `+0.063` | Official cutoffs (`N=7,276`): `Gold #24 = 0.433`, `Silver #363 = 0.381`, `Bronze #727 = 0.374` |

---

## 3. Architecture at a Glance: Our System vs Gold-Medal Blueprint

### Our 13-Day Exploration Trajectory (7 Phases, All 50 Submissions)
![Our 13-Day Exploration Trajectory](assets/diagrams/fig5_our_exploration_roadmap.png)
*Figure 2: Chronological Public vs Private evolution across our 7 exploration phases (`Dec 2 → Dec 14`), highlighting the two decisive strategic forks (Dec 7 pivot from independent `S21 v2 = 0.403` onto `0.531/0.532`; Dec 14 retreat from `S54 37→25 = 0.393` to pure-`0.532` R1-only). Full phase-by-phase breakdown in [`archive/OUR_EXPLORATION_ROADMAP.md`](archive/OUR_EXPLORATION_ROADMAP.md).*

### Our Final Wave-2 Pipeline (`P3 SafePlus`)
![Our Final Wave-2 Architecture](assets/diagrams/fig2_our_wave2_architecture.png)
*Figure 3: Our fail-closed Wave-2 inference stack. We kept the `0.532` base intact, expanded candidates with 12 natural products from `BioNP-547k`, calibrated mass drift automatically, and let 3 independent zero-leak neural families (`V12+V14`, `S56-v2`, `S38`) vote on Rank-1/Rank-2 rescues with strict physical guards and zero runtime errors.*

### Why Gold Medalists Hit `0.45–0.51` While Public-Stack Overlays Plateaued at `0.37–0.39`
![Gold-Medal Architecture vs Public-Stack Overlay](assets/diagrams/fig3_gold_vs_ours_architecture.png)
*Figure 4: Architectural gap between Gold medalists (top) and public-stack overlays (bottom). Gold teams won on 4 fundamental pillars: (1) retraining forward simulators to generate **3M–29M synthetic spectra** over millions of unseen natural products, (2) 100M PubChem lookup + true **Class-3 de novo / fragment-recombination** generation, (3) **peak-level axial (`Candidate × Peak`) and 80ch pairwise rerankers** to break the 94% isomer wall, and (4) strict independence from the overfitted `0.532` public stack.*

---

## 4. Repository Navigation

| Path | What's Inside |
|---|---|
| **[`archive/OUR_EXPLORATION_ROADMAP.md`](archive/OUR_EXPLORATION_ROADMAP.md)** | Chronological 7-phase breakdown of our 13-day exploration journey (`Dec 2 → Dec 14`), hypotheses, dead-ends, and the two decisive forks. |
| **[`archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md`](archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md)** | Full plain-language forensic post-mortem of all 50 submissions + 4-step Gold roadmap. |
| **[`writeups/TOP_SOLUTIONS_SYNTHESIS.md`](writeups/TOP_SOLUTIONS_SYNTHESIS.md)** | Deep cross-team synthesis of **19 published top solutions (`#1`–`#24` Gold + key Silver shakeup/de-novo reports)**, plus per-team notes ([`writeups/notes/`](writeups/notes/)) and verbatim raw write-ups ([`writeups/raw/`](writeups/raw/)). |
| **[`archive/PLAYBOOKS.md`](archive/PLAYBOOKS.md)** | Reusable playbooks: LC-MS/MS physics, anti-shakeup validation, fail-closed Kaggle T4 ops, and Human + Multi-Agent (`Gemini + Codex`) red-team workflows. |
| **[`archive/SUBMISSION_LEDGER.md`](archive/SUBMISSION_LEDGER.md)** & **[`.csv`](archive/SUBMISSION_LEDGER.csv)** | Complete quantitative ledger of all 50 scored Kaggle submissions. |
| **[`archive/MODEL_AND_EXPERIMENT_CATALOG.md`](archive/MODEL_AND_EXPERIMENT_CATALOG.md)** | Lineage of all trained model families (`S1–S56`) + graveyard of 10 falsified directions. |
| **[`archive/KNOWLEDGE_CARDS.jsonl`](archive/KNOWLEDGE_CARDS.jsonl)** | 18 machine-searchable bilingual-keyword knowledge cards for rapid human or AI-agent lookup. |
| **[`archive/DOCUMENTS_INDEX.md`](archive/DOCUMENTS_INDEX.md)** | Tag-indexed catalog of all 116 archived historical docs & Codex debates in `history/`. |
| **[`notebooks/README.md`](notebooks/README.md)** | 13 curated milestone submission notebooks (`< 1.05 MiB` each), from `S21 v2` (`0.403`) to `Wave-2` (`0.537`). |
| **`src/` · `scripts/` · `tests/` · `configs/`** | Full zero-NIST codebase, training/eval scripts, notebook builders, diagram generator (`scripts/generate_archive_diagrams.py`), and unit tests. |

---

## 5. Plain-English Glossary

- **Class 1 / Class 2 / Class 3** *(test proportions are community estimates from #74, not official host disclosures)*:
  - **Class 1 (Est. ~16%)**: *Open-book match* — reference spectrum exists in a spectral library.
  - **Class 2 (Est. ~45%)**: *Known molecule, unseen spectrum* — structure exists in PubChem/COCONUT, never measured by MS/MS.
  - **Class 3 (Est. ~39%)**: *Truly novel natural product* — absent from all public databases; pure retrieval scores `0.0`, requiring de novo generation or fragment recombination.
- **Isomer Wall**: Molecules sharing the exact same molecular formula but wired differently; responsible for **83–94%** of in-database misses.
- **Forward vs Inverse/De Novo Models**: *Forward* models (`GLACIER`, `ICEBERG`, `V12/V14`) predict a spectrum from a candidate molecule; *Inverse/De Novo* models (`FPNet`, `Qwen3.5-0.8B`) predict fingerprints or write SMILES directly from a spectrum.
- **`KEEP1` & `lib_shield`**: Conservative overlay rules that lock Rank-1 or skip reranking when library cosine `≥ 0.80` — safe on small Public LB, but locks in an overfitted base's Private errors.

---

## 6. Quick Lookup Commands

```bash
# Search the 18 bilingual knowledge cards
grep -i "class3\|synthetic\|shakeup\|axial-attention\|tautomer" archive/KNOWLEDGE_CARDS.jsonl

# List our top 10 submissions by Private LB
python3 -c "import csv; rows=list(csv.DictReader(open('archive/SUBMISSION_LEDGER.csv'))); \
  [print(r['private_lb'], r['public_lb'], r['ref'], r['wave'], r['description'][:60]) \
   for r in sorted(rows, key=lambda x: float(x['private_lb']), reverse=True)[:10]]"
```
