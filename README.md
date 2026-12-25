# Enveda CASMI 2026 — Complete Research, Code & Post-Mortem Archive (`CXCasmi2026`)

> **[English](README.md)** | **[简体中文](README.zh-CN.md)**

Comprehensive archival repository for our **Enveda CASMI 2026 — Molecule ID From Mass Spectra** Kaggle campaign (`enveda-CASMI26-molecule-id-mass-spectra`, 7,425 teams, 262,000+ submissions, metric: **MRR@25** on 400 hidden `timsTOF` natural-product spectra — `125` Public / `275` Private).

Designed for **long-term knowledge extraction** by both humans and future AI agents: preserves our full zero-NIST codebase (`src/`, `scripts/`, `tests/`), 13 curated milestone submission notebooks, all 50 scored Kaggle submissions with Public-vs-Private shakeup forensics, 116 archived research/Codex-debate documents, reusable domain/engineering playbooks, machine-searchable bilingual knowledge cards, and **19 verbatim top competitor write-ups (`#1`–`#24` Gold + key Silver post-mortems)** with deep cross-team synthesis.

---

## Final Competition Snapshot

| Track / Submission | Kaggle Ref | Public LB | **Private LB** | Shakeup (Priv−Pub) | Δ vs `0.532` Anchor (`0.370`) | Notes |
|---|---|---:|---:|---:|---:|---|
| **Best Independent Self-Built (`S21 v2`)** | `59458787` | `0.508` | **`0.403`** | `-0.105` | **`+0.033`** | *Unselected peak (~Rank `#85` Silver!)* — Independent `S20a + 2×S20-XPhys-Fwd384` (20ch Zero-NIST, NOT anchored to `0.532`) |
| **Strong Downstream Override (`S33b`)** | `59564096` | `0.508` | **`0.395`** | `-0.113` | **`+0.025`** | *Unselected* — Standalone `D2 + DNX` Adaptive R1 on `0.531` |
| **Independent Upstream (`S20a`)** | `59456704` | `0.501` | **`0.394`** | `-0.107` | **`+0.024`** | *Unselected* — `S12b + S18a Spec-Long + S19-H1P 80k` |
| **Best `0.532` + `BioNP 37→25` (`S54-T2`)** | `59830977` | `0.525` | **`0.393`** | `-0.132` | **`+0.023`** | *Unselected* — Full `R2–25` re-ranking + `BioNP 37→25` 8-Judge (`+S55 +S56-v2`) |
| **`S54-T1A` / `S54-T2B`** | `59828639` / `59833214` | `0.523` / `0.529` | **`0.392` / `0.389`** | `-0.131` / `-0.140` | `+0.022` / `+0.019` | *Unselected* — `BioNP 37→25` + 3-Tricks / Zero-ICEBERG R1 |
| **Wave 1 `Clean2`** | `59864509` | `0.532` | **`0.383`** | `-0.149` | **`+0.013`** | Pure `0.532` + `BioNP Novel-12` + relaxed `Self3P` R1 (`0.80/0.50`) |
| **Wave 2 Slot 5 `P3 SafePlus` v3** | `59873884` | **`0.537`** | **`0.382`** | `-0.155` | **`+0.012`** | Best Public LB & Best Wave-2 Private LB (`L3B=OFF`, `cdx` 5 fixes + `R2-Swap`) |
| **Wave 2 `P4 Full` / `P2 TightFull` (Official)** | `59871114` / `59871117` | **`0.537`** | **`0.381`** | `-0.156` | **`+0.011`** | **Official Final Standing: Rank `#372` / 7,425 (`0.381`)** |
| **Public `0.532` Exact Control Anchor** | `59741605` | `0.532` | `0.370` | **`-0.162`** | `0.000` | Public notebook cliff (~Rank `#1,200–#1,975`) |
| **Competition Gold Benchmarks** | — | — | **`0.509` (`#1`) / `0.443` (`#15`)** | — | `+0.139` / `+0.073` | `#1 MarvinTMB 0.509`, `#2 Ignis 0.486`, `#3 Camaro 0.473`, `#4 Jensen 0.465` |

---

## Repository Map (4-Layer Knowledge Architecture)

### Layer 1 — Executive Post-Mortem, Playbooks & Searchable Knowledge Cards (`archive/`)
- **[`archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md`](archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md)** — Forensic dissection of the `-0.162` Public-stack collapse, why our independent `S21 v2` (`0.403`) & `BioNP 37→25` `S54-T2` (`0.393`) beat `KEEP1` Wave-2 (`0.382`), what Wave-2 got right (`P3 SafePlus 0.382 > P4/P2 0.381 > 0.532 0.370`), and a 4-step Gold blueprint.
- **[`archive/SUBMISSION_LEDGER.md`](archive/SUBMISSION_LEDGER.md)** & **[`SUBMISSION_LEDGER.csv`](archive/SUBMISSION_LEDGER.csv)** — Complete quantitative ledger of all **50 scored submissions** (Public LB, Private LB, shakeup delta, wave classification).
- **[`archive/MODEL_AND_EXPERIMENT_CATALOG.md`](archive/MODEL_AND_EXPERIMENT_CATALOG.md)** — Full lineage of all model families (`S1–S56`: `S19-H1P`, `S20-XPhys-Fwd384`, `V12-XL`, `V14-D3`, `S38/S39 BioNP`, `S55`, `S56-v2`) plus the **killed / falsified ideas graveyard**.
- **[`archive/PLAYBOOKS.md`](archive/PLAYBOOKS.md)** — Four reusable playbooks: (1) LC-MS/MS domain physics, (2) anti-shakeup validation, (3) fail-closed Kaggle T4 production engineering, and (4) Human + Multi-Agent (`Gemini + Codex`) adversarial audit workflow.
- **[`archive/KNOWLEDGE_CARDS.jsonl`](archive/KNOWLEDGE_CARDS.jsonl)** — **18 machine-searchable bilingual-keyword knowledge cards** (designed for rapid grep/RAG retrieval by humans and future AI agents).
- **[`archive/DOCUMENTS_INDEX.md`](archive/DOCUMENTS_INDEX.md)** — Tag-indexed catalog of all **116 historical research reports, audits, and Codex debates** in `history/`.
- **[`archive/audits/`](archive/audits/)** — Raw live Kaggle JSON audits (`Wave 1/2`, `P3/P4/P2/B25`, `wave2_nod2_strict_stack_audit.json`, `final_all_submissions_20261225.json`).

### Layer 2 — Top Competitors' Write-Ups (`writeups/`)
- **[`writeups/TOP_SOLUTIONS_SYNTHESIS.md`](writeups/TOP_SOLUTIONS_SYNTHESIS.md)** — Deep cross-team synthesis of **19 published top solutions (`#1`–`#24` Gold + key Silver shakeup/de-novo reports)**, distilling the **6 Gold-medal pillars** (million-scale GLACIER synthetic spectra flywheel, true Class-3 de novo / edit generation, 100M PubChem retrieval + RDKit stereo-first tautomer dedup, peak-level axial & 80ch pairwise rerankers, public-stack independence & instrument-shortcut removal, and 1+1 orthogonal final selection) plus gap analysis vs our stack.
- **[`writeups/notes/`](writeups/notes/)** — Structured per-team analytical notes: [`#1 MarvinTMB`](writeups/notes/rank01_MarvinTMB.md), [`#2 Ignis in Specu`](writeups/notes/rank02_Ignis_in_Specu.md), [`#3 Camaro`](writeups/notes/rank03_Camaro.md), [`#4 Jensen's mole(cule)s`](writeups/notes/rank04_Jensens_molecules.md), [`#6 Kamil Machalica`](writeups/notes/rank06_Kamil_Machalica.md), [`#8 DrHB`](writeups/notes/rank08_DrHB.md), [`#11 ShunkiKyoya`](writeups/notes/rank11_ShunkiKyoya.md), [`#12 deanodotdotdot`](writeups/notes/rank12_deanodotdotdot.md), [`#16 24/365`](writeups/notes/rank16_24_365.md), [`#18 赞美愚者`](writeups/notes/rank18_ZanMeiYuZhe.md), [`#19/#23/#24 Gold Summary`](writeups/notes/rank19_23_24_Gold_Summary.md), [`#33/#36/#40/#42/#61/#74 Silver Highlights`](writeups/notes/silver_shakeup_and_denovo_highlights.md).
- **[`writeups/raw/`](writeups/raw/)** — Verbatim offline Markdown archives of all **19 fetched Kaggle write-ups** + [`LEADERBOARD_WRITEUPS_INDEX.json`](writeups/LEADERBOARD_WRITEUPS_INDEX.json) (all 63 discovered leaderboard write-up links).

### Layer 3 — Reproducible Codebase & Curated Milestone Notebooks (`src/`, `scripts/`, `tests/`, `notebooks/`)
- **`src/`** — Core Python library (physics encoders, `s19_h1p_model.py`, mass-spec utilities, candidate/adduct engines).
- **`scripts/`** — Training, strict 0-leak evaluation (`eval_wave2_nod2_strict_stack.py`, `eval_cv_v3.py`, `strict_0leak_p0_eval.py`), and production notebook builders (`build_wave2_nod2_nb.py`, `build_s55_residual_0532_nb.py`, `build_s54_final_0leak_nb.py`).
- **`tests/`** & **`configs/`** — Unit/regression tests, fail-closed checks, and pipeline configs (`requirements.txt`, `requirements-repro312.txt`).
- **[`notebooks/`](notebooks/README.md)** — **13 milestone submission notebooks** (`< 1.05 MiB` each), spanning `S21 v2` (`0.403`), `S33b` (`0.395`), `S20a` (`0.394`), `S54-T2` (`0.393`), `Wave 1 Clean2` (`0.383`), `Wave 2 P3 SafePlus` (`0.382`), `P4 Full`, `P2 TightFull`, `B25 R2`, and `0.532` Control.

### Layer 4 — Historical Research & Adversarial Audit Trail (`history/`)
- **`history/docs/`**, **`history/artifacts/`**, **`history/documents/`**, **`history/wave2_debates/`** — All **116 chronological design docs, zero-leak audits, and Gemini ↔ Codex (`xhigh`) debates** preserved verbatim and indexed in [`archive/DOCUMENTS_INDEX.md`](archive/DOCUMENTS_INDEX.md).

---

## Quick Retrieval Commands (For Future You / AI Agents)

```bash
# Search structured knowledge cards by keyword (Chinese or English)
grep -i "class3\|synthetic\|shakeup\|轴向注意力\|互变异构" archive/KNOWLEDGE_CARDS.jsonl

# Inspect all 50 submissions sorted by Private LB
python3 -c "import csv; rows=list(csv.DictReader(open('archive/SUBMISSION_LEDGER.csv'))); \
  [print(r['private_lb'], r['public_lb'], r['ref'], r['wave'], r['description'][:60]) \
   for r in sorted(rows, key=lambda x: float(x['private_lb']), reverse=True)[:10]]"
```

*Note: Raw competition data (~105 GB: `input/`, `data/`, `.parquet` caches, and `.pt` checkpoints) are intentionally excluded via `.gitignore`; all code, notebooks, configs, audits, and knowledge artifacts are self-contained (~25 MB).*
