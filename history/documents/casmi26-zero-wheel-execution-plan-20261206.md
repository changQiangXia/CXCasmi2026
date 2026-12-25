# CASMI 2026 — Zero-Wheel-Reinvention Execution Addendum (Antigravity × Codex)

- **Date**: 2026-12-06 02:12+08 | **Mandate**: "Don't reinvent the wheel; don't make unfounded assumptions."
- **Source Codex Lock**: [codex_execution_detail_lock.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/codex_execution_detail_lock.md)

## 1. Strategic Pivot (Verified Against Code, Datasets & `discussions.db`)
| Area | Old Plan | Locked Zero-Wheel-Reinvention Decision |
|---|---|---|
| **4th/5th Orthogonal Families** | Code & train random-init `SpecGen-v2` immediately | **PAUSE custom `SpecGen-v2`**. Download & benchmark 4 ready-to-use, host-approved, Zero-NIST Kaggle wheels FIRST: `ahmedberatozer/casmi26-iceberg` (64MB), `ahmedberatozer/casmi26-glacier` (56MB), `ahmedberatozer/casmi26-fiora-os-v1` (64MB, Pos+Neg+CE exact-mass GNN!), `ahmedberatozer/casmi26-mist-msg-v1` (96MB, MIT Subformula Transformer 4096-d FP!). Fine-tune `FIORA-OS` / `MIST-MSG` on our 2.54M clean timsTOF spectra if they pass; fall back to custom `SpecGen-v2` ONLY if both fail. |
| **`S11-v6 (+0.010)` Claim** | Assume `e004 + acr` caused `+0.010` | **INVALIDATED by forensic check**: `e004`/`eng` files did not exist in `S11-v6` notebook, and `acr` looked for key `"structures"` instead of `"smiles"` (`0` added). Keep `S12b (0.526)` as verified baseline; enforce fail-closed non-zero asset checks. |
| **Class-3 Rules / MC** | Explore 2-step biotransformation rules | **KILLED**: `blaiseyonga [753400]` & `toshikomiyake [755089]` already proved 65 rules / MC graph rewiring lose net MRR. |
| **`S15` (`ICE+GL`) & `S16` (`Y2`)** | Consider `Y1+Y2` in `S15` | **Two-step isolation**: Benchmark `ICE+GL` locally on `P_CB`, `P_HARD`, `P_2K`, `P_NP1500` first. Ship **`S15` = pure `Y1 (KEEP1)`** (`S2-v2 + nonweak ICE+GL Ranks 2–10 + FLARE-v1/v2(120p)`) today if gates pass (`P_CB >= +0.003`, `P_HARD >= +0.001`, `P_2K >= 0`, `P_NP1500 >= -0.001`, `100%` R1 retention). Keep `Y2` R1 unlock for `S16` ONLY after grouped-CV calibration on `P_CB` + verified `R1_harm <= 0.005` on real ground-truth labels. |
| **Coverage (`Recall@25`)** | Assume DB expansion / Atlas helps | **Audit FIRST (4-Bucket Partition)** on `NP250`, `timsTOF-2000`, `NP1500` (query removed, 10 adducts, `<=5 ppm`): Bucket 1 (in V66AG Top-25), Bucket 2 (in `v2-pool` outside Top-25 → ranker rescue), Bucket 3 (outside `v2-pool`, inside `18M/460k` DB → DB expansion), Bucket 4 (absent everywhere). Defer bulk `ICEBERG PubChem Atlas` unless Bucket 3 proves massive headroom. |

## 2. Hard Gates for Frozen & Fine-Tuned Wheels
- **45-min Adapter Kill Gate**: Each wheel (`ICE+GL`, `FIORA-OS`, `MIST-MSG`) gets max 45 min to emit finite scores under unified contract `(query_id, candidate_id, score, model_version, polarity, ce)`.
- **Contamination Audit**: `FIORA-OS` trained on GNPS/MassBank/MoNA → treat `timsTOF` (`P_HARD`, `P_2K`) as primary external check!
- **Frozen Wheel Pass Gate**: Ensemble increment `>= +0.003 MRR` on `P_HARD` or `P_2K` (excluding `P_CB`), no panel drops `> 0.003`, negative mode non-regression, T4 runtime `<= 1.3x S12b` & `< 80%` notebook cap. (`MIST-MSG` retrieval gate: `>= +1 pp Recall@25` on 2 panels.)
- **Fine-Tune Gate (RTX 4080 32GB)**: Grouped by molecule/family, timeboxed pilot beats frozen wheel by `>= +0.002 MRR` on `P_HARD` or negative mode with no panel harm `> 0.003`.

## 3. Next 24-Hour Concrete Checklist (`T0 = 2026-12-06 02:10+08`)
1. **`T0+00:00–00:30`**: Download all 4 pretrained wheels & inspect real entrypoints/READMEs (zero invented flags); freeze `S12b` contract.
2. **`T0+00:30–03:00`**: Benchmark `ICE+GL` locally across `P_CB`, `P_HARD`, `P_2K`, `P_NP1500` (`Y0` vs `Y1 KEEP1` vs narrow `Y1+Y2`).
3. **`T0+03:00–04:00`**: Build, fail-closed verify, and push **`S15` (`Y1 KEEP1`)** to Kaggle if gates pass (do not wait for FIORA/MIST).
4. **`T0+04:00–08:00`**: Benchmark `FIORA-OS` and `MIST-MSG` on `Shadow-LB v2` (incremental MRR, Recall@25, contamination audit, T4 smoke timing).
5. **`T0+08:00–11:00`**: Run 4-Bucket Upstream Coverage Audit (`NP250`, `timsTOF-2000`, `NP1500`) + launch fine-tuning pilot on passing wheel (`FIORA-OS` / `MIST-MSG`) on 32GB RTX 4080.
6. **`T0+11:00–24:00`**: Complete fine-tune pilot + winning coverage path; freeze Day-2 Go/No-Go report.
