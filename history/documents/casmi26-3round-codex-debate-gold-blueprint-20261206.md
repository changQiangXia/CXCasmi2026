# CASMI 2026 — 3-Round Adversarial Debate (Antigravity × Codex) & Locked 8-Day Gold-Climb Blueprint

- **Date**: 2026-12-06 (Beijing Time) | **Competition Deadline**: `2026-12-14 23:59 UTC` (~8.5 days remaining)
- **Current Best LB**: **`S12b = 0.526`** (`ref: 59377946`, `+0.002` over `S2-v2 0.524` and public `Omer 0.524`); `S14c` (`S1-v2 0.523 Zero-Bio + FLARE-v1/v2(120p)`, `ref: 59400907`) currently `PENDING`
- **Target**: **Gold Zone `0.545–0.555+`** (Top-10 currently `0.547–0.575`; Public/Private split **`31:69`**, `~124` public / `~276` private)
- **Verified Local Compute & Data**: `1× NVIDIA RTX 4080 32 GB VRAM` (`32,229 MiB` free), `89 GB` disk free, **`2.54M` clean Zero-NIST real spectra** (`data/wave5_165m` `1.65M` + `data/wave6_extra_real` `0.89M`, `283K` molecules, `1.15M` timsTOF), plus `Shadow-LB v2` (`P_CB N=120`, `P_HARD N=500`, `P_2K N=2000`, `P_NP1500 N=1500`, `NP250`).
- **Source Transcripts & Supporting Docs**:
  - [codex_debate_round1.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/codex_debate_round1.md)
  - [codex_debate_round2.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/codex_debate_round2.md)
  - [codex_debate_round3.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/codex_debate_round3.md)
  - [casmi26-public-0524-and-skills-intel-20261206.md](file:///root/.gemini/antigravity/enveda-casmi-2026/documents/casmi26-public-0524-and-skills-intel-20261206.md)
  - [casmi26-joint-calibration-and-gold-plan-20261206.md](file:///root/.gemini/antigravity/enveda-casmi-2026/documents/casmi26-joint-calibration-and-gold-plan-20261206.md)

---

## 1. Executive Summary of How the 3-Round Debate Evolved

| Topic | Initial Hypothesis (Pre-Debate) | Round 1 Critique (Codex) | Round 2 Convergence | Round 3 Code-Verified Final Lock |
|---|---|---|---|---|
| **Gold Ceiling Math** | Stack `Omer 0.524` + `S12b 0.526` + keep tuning `KEEP1` | **Rejected as insufficient**: `KEEP1 + nonweak` tops out at `0.533–0.537` (`0.540` optimistic). Reaching `0.545–0.555` (`+0.019..+0.029`) requires **8–12 missing→R1 rescues OR 16–24 clean R2→R1 flips** across 400 mols. | Accepted. Split roadmap into (1) immediate safe stack `S15`, (2) true 4th orthogonal family on 32GB RTX 4080, (3) strictly falsified coverage rescue. | Locked into 8-day schedule with hard kill gates and 31:69 Private-LB portfolio hedging. |
| **Merging `Omer 0.524` + `S12b 0.526`** | **Design X**: `weak = S12b`, `nonweak = Omer on V66AG` | **Killed Design X** (discards `S2-v2` & `FLARE` on `nonweak`), deferred uncalibrated **Design Z**, chose **Design `Y′`**: `S2-v2 → AN2 → nonweak ICE+GL → FLARE`. | Locked **`Y1 (KEEP1) + narrow consensus Y2`**, rejected `Y3` (blind Omer `AS355` R1 unlock). Required candidate-ID-keyed `b[c]` map. | **Code audit caught double-insertion bug**: `S2-v2` ALREADY runs MS2-verified [`T5-Analog`](file:///root/autodl-tmp/enveda-casmi-2026/src/analog_rescue_v2.py)! **Dropped blind `AN2` completely**, dropped `rerank_multi`'s crude `1/(i+1)`, and fused raw continuous `s_ICE, s_GL` directly with `S2-v2` `b[c]` + `FLARE-v1/v2(120p)` on `nonweak` (`~8–12 min` T4). |
| **4th Orthogonal Family (RTX 4080 32GB, 2.54M spectra)** | Option A (`1.0 Da` `TimSTOFSpecGenNet` already in [`src/specgen_arch.py`](file:///root/autodl-tmp/enveda-casmi-2026/src/specgen_arch.py)) vs Option C (cleavage GNN) | Warned against high-correlation discriminative clones; insisted on orthogonal forward/physics signal covering negative mode & CE. | **Killed Option A** (`1.0 Da` destroys `10 ppm` timsTOF separation: `CO 27.9949` vs `C2H4 28.0313`) and **Killed Option C** (duplicates `FRNet + FLARE-v2` 24-NL bias). Selected **Option B (`SpecGen-v2`)**. | **Caught Gaussian vanishing-gradient flaw** in unanchored continuous tokens (`σ=0.005 Da` → `exp(-18) ≈ 0` at 30 mDa). Locked **`Dual-Slot Nominal-Bin (k=floor(mz+0.30)) + Exact Mass-Defect`** (`[B, 1024, 2]` Frag & NL) with direct ppm Huber loss + 15 ppm cosine/entropy + `L_iso` contrastive margin + 6-hour 1-fold kill gate. |
| **Coverage / `S11-v6 (+0.010)` Clue & `NP250`** | Spend 3–4h building NP250 benchmark; maybe revive `S11-v6` rescue | **Rejected 4h NP250 build** (removed-PubChem ≠ Class-3 biotransformation novel NPs). | Recognized `S10-v6 (0.483) → S11-v6 (0.493)` (`+0.010` = `ΔΣRR ≈ 1.24` on ~124 public mols) as real clue but possibly **S10 list repair**, not S2-v2 coverage gain. | Verified `s10_v6_v1`/`s11_v6_v1` receipts are byte-identical except `enable_recall_rescue + enable_acr_pool`. Locked **30-min offline falsification** on existing panels; only port as **Rank-1-locked Top-5 surgical insert (`k<=2, lib<0.78`, dual-family same-candidate vote)** if GO gates pass. |
| **Zero-NIST Compliance** | Unverified whether `ICE+GL` public weights were NIST-clean | Flagged compliance audit mandatory. | Maintained strict Zero-NIST rule. | **Verified via `discussions.db`** (topics `744338`, `748882`): `ahmedberatozer/casmi26-iceberg` & `casmi26-glacier` ship **MIT MassSpecGym-trained** weights (`sha256 5a47cecca707d3ab...`, zero NIST/METLIN), host-approved by name. `DreaMS ssl_model.ckpt` (GeMS-A10) & `EXTLIB_NIST_CLEAN=True` also clean. |

---

## 2. Locked Architecture #1 — `S15 (Design Y′)`: Bug-Free `S2-v2 + nonweak ICE+GL + FLARE-v1/v2(120p)`

### Core Engineering Locks (Code-Verified)
1. **Drop Blind `AN2` & `formula_consensus overlay`**:
   - `S2-v2` ALREADY runs MS2-verified [`T5-Analog`](file:///root/autodl-tmp/enveda-casmi-2026/src/analog_rescue_v2.py) (`FRNet + DreaMS-v2` verification on top-5 analogs, `Tier-1 -> R2`, `Tier-2 -> R4`, `Tier-3 -> Rejected`, `lib < 0.85, direct < 0.80`, R1 hard-locked). Adding blind `AN2` would double-insert and undo MS2 rejection.
   - `S2-v2` ALREADY has `Gated-BioPrior` (`Pop/LOTUS/Mass`); adding `formula_consensus overlay` would double-count popularity priors (which `S8-v5` proved hurts LB by `-0.005`).
2. **Do NOT Call `rerank_multi` (`1/(i+1)`)**:
   - Extract raw continuous `_ice_out[mid][smi]` (`s_ICE`) and `_gl_out[mid][smi]` (`s_GL`) directly from `run_ice` / `run_gl` (`AS355` policy, `covered_only=True`).
   - Preserve frozen `S2-v2` continuous candidate scores `b[c]` keyed strictly by `(canonical_smiles)` — NEVER index `b` by post-mutation list position.
3. **Exact `nonweak` Scope (`~8–12 min` on T4 vs `~35–50 min` full 400)**:
   - `W(q)` (`weak`, ~67.5%): `lib_max < 0.825 AND extlib_r1_unchanged AND pos_only`.
   - `N(q) = not W(q)` (`nonweak`, ~32.5%): union of `lib_max >= 0.825`, `extlib_r1_changed & lib < 0.825`, and `has_negative_mode & lib < 0.825`.
   - Run `ICE+GL` **only** on `E(q) = N(q) AND has_positive_spectra AND same_formula_isomer_group_size >= 2`.
   - On `W(q)` and negative-only molecules: exact `S12b` (`Y1`: `FLARE-v1/v2(120p)` Bounded Consensus Safe Residual on Ranks 2–10, `KEEP1`, `TailLock 11-25`, `disp <= 2`).

### Exact Continuous Fusion & Ordering Constraints (Ranks 2–10)
Within the active Top-10 window (and within each positive-mode same-formula isomer group for `ICE` and `GL`), clip standardized z-scores to `[-3, +3]`:
- `z_b(c)`: frozen `S2-v2` continuous base score (keyed by candidate ID).
- `z_I(c)`, `z_G(c)`: raw `ICE` and `GL` scores standardized **within the same-formula isomer group** (`0.0` if missing — **no renormalization** so a single modality never acquires artificial full weight).
- `z_cons(c) = min(z_I(c), z_G(c))` (rewards ONLY `ICE` + `GL` agreement; `0.0` if either is missing).
- `z_F(c)`: `FLARE-v1/v2(120p)` consensus score (`0.50*z_v1 + 0.50*z_v2` gated by direction/distance agreement as in [`src/wave7_safe_residual.py`](file:///root/autodl-tmp/enveda-casmi-2026/src/wave7_safe_residual.py)).

```text
F(c) = 0.60 * z_b(c)
     + 0.20 * z_cons(c)
     + 0.08 * z_I(c)
     + 0.08 * z_G(c)
     + 0.12 * z_F(c)
```

- **Hard Invariants (`Y1` Backbone)**:
  - Rank 1 (`L[0]`) is **KEEP1-frozen** unless the narrow `Y2` gate fires.
  - Ranks 11–25 are **TailLocked byte-for-byte**; exact candidate multiset preserved.
  - Maximum displacement from `R0` is `<= 2`, enforced via margin threshold `τ = 0.08` (displacement 1 requires `ΔF > 0.08`; displacement 2 requires `ΔF > 0.16`) + `wave7_safe_residual` alpha-halving fallback.
  - No candidate may cross the Rank 1 or Rank 10/11 boundary.

### Narrow Consensus `Y2` Rank-1 Gate (Offline-Gated Before Submission!)
Only enabled in `S15` **IF** offline Shadow-LB v2 passes **`R1_harm <= 0.005` on BOTH `P_CB` and `P_HARD`** (otherwise ship pure **`Y1` (`KEEP1` everywhere)**!). When enabled, at most one challenger `c` may move-to-front (`L' = [c] + [x for x in L if x != c]`) if **ALL** hold:
1. `q in N(q)` with positive-mode spectra (`ICE` and `GL` both observed, neither imputed);
2. `lib_max < 0.900` — specifically tested in two disjoint pre-registered sub-gates offline:
   - **Sub-gate `Y2a` (`0.825 <= lib_max < 0.900`)**: `c` in `R0` ranks 2–5, **same canonical formula** as `R1`, `z_I(c) >= +1.00`, `z_G(c) >= +1.00`, `z_I(c) - z_I(R1) >= +0.50`, `z_G(c) - z_G(R1) >= +0.50`, `F(c) - F(R1) >= +0.50`, `z_b(c) >= -0.75` (and if per-candidate `lib[c]` exists, `lib[c] >= max(0.800, lib[R1] - 0.050)`), `z_F(c) >= -0.25`.
   - **Sub-gate `Y2b` (dual-mode / extlib `nonweak` with `lib_max < 0.825`)**: `c` in `R0` ranks 2–3, same canonical formula, `z_b(c) >= z_b(R1) - tau_m` (where `tau_m` retains `>= 99.5%` of correct `nonweak` R1 decisions OOF), `z_FLARE(c) - z_FLARE(R1) >= 0.75`, `z_ICEGL(c) - z_ICEGL(R1) >= 0.75`, AND **`argmax_FLARE == argmax_ICEGL == c`** (strict same-candidate nomination!).
3. For `lib_max >= 0.900`: **hard-locked unconditionally** (`0` changes).

---

## 3. Locked Architecture #2 — `SpecGen-v2` (4th Orthogonal Model Family on 32GB RTX 4080)

### Why `Dual-Slot Nominal-Bin + Exact Mass-Defect` Beats Both `1.0 Da` and Unanchored Tokens
- **True Orthogonality**: Opposite generative direction (`molecule + (CE, polarity, adduct, instrument, source) → full exact-mass MS/MS spectrum`) vs discriminative/embedding encoders (`V66AG`, `DreaMS`, `FLARE`). Crucially covers **Negative Mode AND continuous timsTOF CE (`20/40/60 eV`)**, where `ICEBERG/GLACIER` are blind or weak!
- **Why Not 1.0 Da (Option A)**: `10 ppm` at `m/z 400` is `±0.004 Da`; `1.0 Da` collapses `CO (27.9949)` and `C2H4 (28.0313)` into one bin.
- **Why Not Unanchored Continuous Tokens**: With narrow Gaussian kernel `σ = 0.005 Da`, a 30 mDa initial error produces `exp(-18) ≈ 1.5e-8` (severe gradient vanishing in BF16/FP16).
- **Locked Solution (`Dual-Slot Nominal-Bin + Exact Mass-Defect` upgrading [`src/specgen_arch.py`](file:///root/autodl-tmp/enveda-casmi-2026/src/specgen_arch.py))**:
  - **Backbone**: `4-layer GINE + 2751-d Skip-FP + FiLM(CE_fourier, polarity, adduct, instrument, source)` (`<10s` inference on Kaggle T4).
  - **Single Coordinate Convention (ZERO 0.30 Da offset bugs)**:
    ```text
    k = floor(mz + 0.30)               # integer nominal bin in [0..1023]
    u = mz + 0.30 - k                  # shifted exact defect in [0, 1)
    mz_hat = k - 0.30 + u_hat          # exact inverse reconstruction
    ```
  - **Heads** (both Fragment and Neutral Loss): `[B, 1024, 2]` intensity logits + `[B, 1024, 2]` shifted defects `u_hat ∈ (0, 1)` (via sigmoid), with exact physical masking (`m_frag <= prec_mz + 2.5`, `0 <= m_nl <= prec_mass - 35`, negative NL discarded).
  - **Slot Assignment & Edge Cases**:
    - Deduplicate target peaks within `15 ppm` before slot assignment; sort occupied peaks in bin `k` by exact mass (Slot 0 = lower defect e.g. `CO`, Slot 1 = higher defect e.g. `C2H4`); deterministic 2-slot permutation/Hungarian match for active bins; empty slots have target intensity `0` and masked mass loss.
    - Log bin-overflow rate (`>2` peaks in a nominal bin) and `m/z >= 1023.70` overflow rate on Day-1 audit (`if >2%`, expand `K=3` or `1280` bins before training — never silently clamp).
    - Doubly-charged ions use observed `m/z` with charge encoded in FiLM; `ppm` uses observed `m/z` denominator.

### Locked Multi-Task Loss (with Corrected Contrastive Sign!)
> **Audit Note**: Round 3 draft contained a typo writing `Cos15(hat, random_decoy) - Cos15(hat, hard_isomer)`. Corrected below to the true positive-vs-decoy margin objective:

```text
L_mass = Huber_{delta=10ppm}( (mz_hat - mz_true) / mz_true * 1e6 )      # active slots only, FP32!
S_15(m; x, z) = Cos15_frag + Cos15_NL + 0.25 * (SE15_frag + SE15_NL)    # 15 ppm Gaussian exact-mass score

L_iso  = mean_{m- in HardIsomers(3) U RandomDecoys(3)}
            softplus( 0.05 + S_15(m-; x, z) - S_15(m+; x, z) )

L_total = L_cos,1Da + 0.20 * L_entropy,1Da
        + 0.50 * L_cos,15ppm + 0.10 * L_entropy,15ppm
        + 0.50 * L_mass
        + 0.25 * L_iso
```

### Locked RTX 4080 (32 GB VRAM) Recipe & 6-Hour 1-Fold Kill Gate
- **Sampling & Split**: Strictly **molecule/scaffold-disjoint** 5-fold split (zero cross-CE molecule leakage, zero overlap with `Cohort B / P_HARD / P_2K / P_NP1500`); source-balanced sampling proportional to `n_s^0.5` with all negative-mode spectra represented; hold out `40 eV` CE subset in diagnostics to verify CE interpolation.
- **Training Hyperparameters**: Seed `2026`, `batch_size = 128`, `grad_accum = 2` (effective `256`), `AdamW(lr=3e-4, wd=1e-2)`, 5% linear warmup + cosine decay, grad clip `1.0`, `BF16` autocast for GINE backbone + **strict `FP32` for exact-defect head and mass/entropy losses**, TF32 enabled, max `60` epochs / early-stop patience `10`.
- **Hard 6-Hour 1-Fold Kill Gate** (~500k source-stratified fold: `5.5h` train/val + `0.5h` eval):
  1. One-batch overfit drops `L_mass` cleanly with finite exact masses (`0` NaNs).
  2. Validation exact-mass median error `<= 10 ppm`, p90 `<= 30 ppm` (both polarities, peaks `>1%` base peak).
  3. 15 ppm matched-peak rate `>= 90%` (or beats 1.0 Da control by `>= +0.02` spectral cosine/entropy across Pos, Neg, timsTOF, non-timsTOF, and does not collapse on held-out 40 eV CE).
  4. Held-out 15 ppm retrieval score improves over coarse `1.0 Da` baseline by `>= +0.01`, AND adding `SpecGen-v2` to our ensemble on Shadow-LB v2 (`P_HARD` / `P_2K` / `P_NP1500`) improves MRR with positive 95% paired-bootstrap LB (target `>= +0.004..+0.006`, surviving on `lib < 0.825` / Class-3-like queries).
  5. Hard-isomer Top-1 beats random-decoy Top-1 by `>= 10 pp` and exceeds `50%`.
  6. Full batch scoring runs in **`< 10–15 s` on Kaggle T4** in Pure-FP32.
- **Kill Rule**: If `SpecGen-v2` fails its 6-hour gate, **kill the branch permanently** on Day 2 and reallocate Days 3–7 cleanly (no sunk-cost rescue loops!).

---

## 4. `S14c` Decision Branch & 30-Minute `S11-v6` Coverage Falsification Protocol

### Pending `S14c` (`S1-v2 0.523 Zero-Bio + FLARE-v1/v2(120p) Safe Residual`, `ref: 59400907`)
- **If `S14c >= 0.525`** (`+0.002+` lift confirmed independently on a 2nd Zero-Bio base!):
  - Freeze `S14c` artifact SHA immediately as our **Zero-Bio Conservative Anchor (`Portfolio Slot A` baseline)** — huge Private-LB hedge if Private has higher Class-3 novelty where Bio-prior fades!
  - Port verified `S15` (`nonweak ICE+GL`) and (if passed) `SpecGen-v2` onto BOTH `S2-v2` and `S1-v2` bases.
- **If `S14c <= 0.524`**:
  - Confirm `S12b (0.526)` remains our top validated anchor; diagnose why `FLARE` lift was smaller on `S1-v2` vs `S2-v2` (e.g., `S1-v2` lacks `DreaMS-v2` so its base candidate pool/ordering differs); keep `FLARE` strictly as a Rank 2–10 residual (`KEEP1`), never R1 override.

### 30-Minute Offline Falsification of `S11-v6 (+0.010 LB)` Rescue
Before spending a single Kaggle slot on `S11-v6`'s `e004 (fusion_overflow/prefusion/base_tail) + vt + eng + acr(ppm<=10)` pool:
1. Measure **candidate overlap**: what fraction of `S11`-admitted rescues already sit inside `S2-v2` Top-25 / Top-5? (High overlap ⇒ `S11` was repairing `S10`'s broken list, NOT adding true coverage!)
2. Replay the exact **Rank-1-Protected Surgical Top-5 Insert** (`k <= 2` candidates absent from current Top-25, `lib_q < 0.78`, `z_FLARE(r) - z_FLARE(R2) >= 0.75 AND z_DreaMS(r) - z_DreaMS(R2) >= 0.75`, **same-candidate nomination**, insert at `p = min(5, 2 + count(ranks 2..4 with u(x) > u(r)))`, evict ONLY Rank 25, NEVER touch Rank 1) on top of `S12b / S15` across `P_CB`, `P_HARD`, `P_2K`, `NP250`, plus a **matched random-insertion control**.
3. **Strict GO / KILL Criteria** (2,000 stratified paired bootstrap replicates):
   - **GO**: `macro_delta >= +0.005`, `NP250 delta >= 0`, `P_HARD delta >= 0`, positive on `>= 3/4` panels, `good_flips > bad_flips`, `P_boot(delta > 0) >= 0.80`, beats matched random insertion, no stratum (`N >= 10`) losing `> 0.05`.
   - **KILL**: `macro_delta <= 0` OR `NP250 delta < -0.005` OR `P_HARD delta < -0.005` OR `good_flips <= bad_flips`.
   - **BORDERLINE**: Permitted at most as one experimental challenger arm, never in both final slots.

---

## 5. Locked 8-Day Master Execution Schedule (Dec 6 – Dec 14, 2026)

> Hard operational rules: **Max 2 Kaggle submissions/day** (5/day cap gives slack for rerun failures); **Shadow-LB v2 2-Gate Check (`R1_harm <= 0.005` on `P_CB` & `P_HARD`) mandatory before every push**; **Pure-FP32** on Kaggle; verify `000-*-receipt.json` before submitting.

| Day | Local RTX 4080 (32 GB) Task | Kaggle Submissions (<= 2/day) | Hard Gate & Fallback Branch |
|---|---|---|---|
| **Day 1 — Dec 6** | 1) Run 30-min `S11-v6` overlap & surgical-insert falsification.<br>2) Build & verify `SpecGen-v2` Dual-Slot target builder (`k=floor(mz+0.30)`), overflow audit (`<=2%`), and 1-batch overfit smoke test.<br>3) Offline Shadow-LB v2 gate for `S15 (Y1 vs Y1+Y2)`. | **Slot A**: Monitor pending `S14c` (`ref: 59400907`).<br>**Slot B**: Push & submit **`S15` (`S2-v2 + nonweak ICE+GL + FLARE-v1/v2(120p)`)** once offline-clean (`Y1+Y2` if `R1_harm <= 0.005`, else pure `Y1`). | If `S15` regresses `P_CB` or `P_HARD` offline, ship pure `Y1` (`KEEP1`) or hold Slot B until fixed. Never push unverified `Y2`. |
| **Day 2 — Dec 7** | Run **6-hour 1-fold `SpecGen-v2` Kill-Gate** (~500k source-stratified, molecule-disjoint fold) + full 6-criterion evaluation on Shadow-LB v2 & T4 timing check. | **Slot A**: Submit `S15-ZeroBio` (if `S14c >= 0.525`) OR `S15 + S11-Surgical` (ONLY if Day-1 S11 falsification = GO).<br>**Slot B**: Reserved for `S15` LB follow-up / bug-free rerun if needed. | **SpecGen-v2 Kill Gate**: Fail ANY of the 6 criteria → **permanently kill SpecGen-v2** and pivot Days 3–5 to **Fallback Branch** (below). |
| **Day 3 — Dec 8** | **If SpecGen-v2 PASSED**: Train full **5-fold `SpecGen-v2`** on all **2.54M clean real spectra** (molecule-disjoint, source-balanced `n_s^0.5`, ~2–3h/fold on 32GB RTX 4080; Folds 0–2 today).<br>**If FAILED (Fallback)**: Upgrade `FLARE-v2` (`120p` hard-isomer / negative-mode CE fine-tune) + clean OOF calibration of `S15 (ICE+GL + FLARE + DreaMS-v4)` weights & `Y2` thresholds. | **Slot A**: `S16` = `S15 + SpecGen-v2 (Fold 0 pilot)` (ONLY if Shadow-LB v2 passes) OR best calibrated `S15` refinement.<br>**Slot B**: Keep reserved (<= 1–2 subs/day). | Every `SpecGen-v2` integration must retain `R1_harm <= 0.005` and positive lift on `P_HARD` & `P_NP1500` / low-`lib` strata. |
| **Day 4 — Dec 9** | **If SpecGen-v2 PASSED**: Finish Folds 3–4 of `SpecGen-v2` + build full 5-fold OOF predictions on `P_CB`, `P_HARD`, `P_2K`, `P_NP1500`, `NP250`; upload clean private Kaggle weights dataset.<br>**If FAILED**: Evaluate `S15 + 2-of-3 / 3-family` gated `Y2` consensus (`ICE+GL + FLARE + DreaMS-v4`) and negative-mode specialist calibration. | **Slot A**: **`S17` = Full 5-fold `SpecGen-v2` integrated into `S15`** (`S2-v2 + nonweak ICE+GL + FLARE-v1/v2(120p) + SpecGen-v2 5f`, `KEEP1` first!).<br>**Slot B**: Zero-Bio mirror **`S17-ZeroBio`** (if `S14c >= 0.525`). | Verify `S17` Pure-FP32 T4 runtime `< 7.5h` (leaving `>= 1.5h` safety margin under 9h cap) and `SpecGen-v2` `< 15s`. |
| **Day 5 — Dec 10** | Calibrate **4-Family Consensus `Y2` Rank-1 Gate** (`S2-v2 + ICE+GL + FLARE-v1/v2 + SpecGen-v2` — plus `2-of-3` vote on `FLARE / DreaMS-v4 / SpecGen-v2` for negative-mode & Class-3!) + replay `S11` surgical insert with `2-of-3` vote (`FLARE + DreaMS + SpecGen`) across all 4 panels. | **Slot A**: **`S18`** = `S17 + Calibrated Multi-Family Consensus Y2 R1 Gate` (strictly `R1_harm <= 0.005` offline!).<br>**Slot B**: **`S18-Rescue`** (ONLY if `2-of-3` surgical Top-5 rescue passes GO criteria offline!). | Reject any R1 or rescue rule that drops `NP250` or `P_HARD`, regardless of public LB. |
| **Day 6 — Dec 11** | **Architecture Freeze & Compliance Audit**: Zero-NIST/METLIN provenance audit across every attached Kaggle dataset & weight SHA, double-insertion check, deterministic two-run repeatability check across all 4 panels + pair-correlation analysis between candidate finalists. | **Slot A**: Conservative Finalist (`Zero-Bio` or `KEEP1` fortress with full validated stack).<br>**Slot B**: Distinct Challenger Finalist (full validated `Y2` + `SpecGen-v2` / surgical rescue). | Must produce identical SHA-256 across repeated deterministic inference runs; zero non-finite scores; full receipts saved. |
| **Day 7 — Dec 12** | Final end-to-end replay of the 2 finalists on all 4 panels + private-proxy (`NP250 / Class-3 / P_HARD`) vs public guardrail audit. | **Slot A/B**: Clean backup / verification reruns ONLY if any runtime/receipt anomaly found; otherwise preserve submissions. | Any finalist failing reproducibility or compliance is immediately replaced by verified `S12b (0.526)` / `S14c`. |
| **Day 8 — Dec 13–14** | **HARD FREEZE at Dec 13 18:00 UTC**. Zero training, zero speculative edits. Final verification of Kaggle competition submission checkboxes. | Monitor & lock final 2 submission selections before `2026-12-14 23:59 UTC`. | Emergency deadline-recovery buffer only. |

---

## 6. Final 2-Submission Portfolio Selection Rule (31:69 Public/Private Split Hedge)

Because Public LB covers only **~31% (~124 molecules)** — where a `±0.008` shift can be a single molecule and differences `< 0.01` are noisy — while Private LB covers **~69% (~276 molecules)** with potentially **higher Class-3 natural-product / biotransformation analog density**:

1. **Private-Proxy Priority**: Rank finalists by a source-stratified offline Private Proxy weighting **`NP250 / Class-3` > `P_HARD` (hard isomers) > `P_CB / P_2K`**, using Public LB strictly as a **veto guardrail** (never an optimization target).
2. **Hard Non-Regression Veto**: Reject any finalist that regresses `NP250/Class-3` or `P_HARD` relative to our frozen anchor, even if its Public LB is slightly higher.
3. **Slot A — Conservative High-Floor Anchor (Zero-Bio / Low-Variance Hedge)**:
   - Best panel-validated **Zero-Bio / `KEEP1` Fortress** (`S14c` / `S17-ZeroBio` if `S14c >= 0.525` and panel-clean; otherwise `S12b (0.526)` or `S15-Y1 KEEP1`). Protects against Private LB Class-3 novelty shift where PubChem/LOTUS Bio-priors degrade.
4. **Slot B — Distinct High-Ceiling Challenger (Gold-Zone Push)**:
   - Best validated **orthogonal multi-family challenger** in strict priority order:
     1. Full 5-fold **`SpecGen-v2` + `S15` + calibrated consensus `Y2`** (with `2-of-3` surgical rescue ONLY if GO-validated);
     2. `S15` (`S2-v2 + nonweak ICE+GL + FLARE-v1/v2`) + GO-validated surgical rescue;
     3. `S15` without rescue;
     4. Verified `S12b (0.526)` if neither generator nor rescue passes gates.
5. **Mandatory Orthogonality Between Slot A and Slot B**: Never fill both final slots with two seeds of the same SpecGen run or two variants of the same rescue rule; Slot A and Slot B must hedge different Private-LB risk axes (Bio-prior / R1-unlock conservatism vs multi-family generative physics + guarded R1/coverage upside).
