## Round-1 verdict

We have **not exhausted the installed skills**: I count **51 Gemini plugin `SKILL.md` files and 10 Codex skills**. But “untapped plugin” is not the right abstraction. Three of these five mechanisms were already tested in some form, one is a data-integrity check, and the remaining value is mostly in the modeling plan, not plugin inventory.

| Lever | Preliminary rating | Reason |
|---|---|---|
| **A — MAGMa + coverage** | **KILL** | Offline packaging possible only with a shim; no ranking output; high overlap; already tested at `+0.000595` on the full ensemble and negative on five-family. |
| **B — neutral-loss/SMARTS atlas** | **KILL** | The plugin is only an m/z-difference lookup. The proposed SMARTS extension was already implemented and failed; a fresh NP250 replay produces at best one favorable rank-2→rank-1 flip. |
| **C — pH 7.4 ionization** | **KILL** | Not a real pKa model; `--ph` is unused; same mechanism as the already-banned `adduct_smarts` feature; it would falsely penalize most real formate/chloride ions. |
| **D — adduct exact-mass audit** | **KILL as an alpha lever; retain as an assertion** | No electron-mass or test-set bug. There is a 339-row training-only unsupported-adduct gap, worth `0.0133%`, not a model improvement. |
| **E — score-climb techniques** | **CONDITIONAL PILOT** | This is the only lever group with a plausible gold-path contribution, but not as another broad ensemble blend. It must become a cross-fitted, identity-safe posterior/gating layer. |

The Round-8 plan already ranks same-formula challenger work far above another broad feature family: [gold plan](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-round8-gold-plan-20261206.md:98). I would keep Waves 11–13 concentrated on that.

---

## Lever A — MAGMa 1.3

### What is actually installed

The core engine is Python, but the supplied CLI is not a self-contained offline tool.

- [run_magma.py](/root/.gemini/config/plugins/mass-spectrometry/skills/magma/scripts/run_magma.py:27) declares `rdkit`, `numpy`, `setuptools<70`, `ppft`, `macauthlib`, `lxml`, `sqlalchemy`, and `requests`.
- If the source is absent, `--auto_setup yes` downloads a pinned GitHub tarball with `curl` at [run_magma.py](/root/.gemini/config/plugins/mass-spectrometry/skills/magma/scripts/run_magma.py:393).
- The wrapper imports `magma.fragmentation_py` at [run_magma.py](/root/.gemini/config/plugins/mass-spectrometry/skills/magma/scripts/run_magma.py:453), which executes MAGMa’s package `__init__.py`. That module eagerly imports `pkg_resources`, `lxml`, SQLAlchemy, `macauthlib`, and `pp`.
- In the current Python 3.12 environment, the as-shipped import failed immediately on missing `pkg_resources`; `pp`, `macauthlib`, `lxml`, and `sqlalchemy` are also absent. I did not have CPython 3.13 locally to certify the wrapper.

A local source checkout does exist at `tools/magma_src/.../job`, only about 556 KiB. The existing benchmark bypasses the package `__init__` by creating a dummy `magma` package in memory at [bench_magma_nl_fold1.py](/root/autodl-tmp/enveda-casmi-2026/scripts/bench_magma_nl_fold1.py:119). With that shim, `fragmentation_py` ran with only NumPy and RDKit.

So the precise answer is:

- **No C compiler is needed** for the `fragmentation_py` path; the Cython extension is not used.
- **As supplied, it is not offline-ready on Kaggle** because it requires a source checkout plus several unlisted-by-Kaggle dependencies and `uv`.
- A batch shim that packages only `pars.py` and `fragmentation_py.py` could work offline. That is an engineering rewrite, not a drop-in plugin integration.

### Ranking and overlap

MAGMa does **not** produce a candidate ranking score. Its own skill states “no ranking” and returns counts only at [SKILL.md](/root/.gemini/config/plugins/mass-spectrometry/skills/magma/SKILL.md:44). `spectral-coverage` merely converts an allowed/explained peak list into count and intensity ratios; it does not choose or rank candidates.

Overlap with the existing stack is substantial:

- [frag_rescore.py](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s12_v7_v1/_v66ag_public_analog_input/frag_rescore.py:1) already enumerates one- and two-bond graph cuts, H shifts, adduct-specific charge carriers, and intensity-weighted coverage.
- [smooth_physics.py](/root/autodl-tmp/enveda-casmi-2026/src/smooth_physics.py:37) already includes exact `SO3`, `HPO3`, hexose, glucuronide, `CO2`, and related losses.
- FLARE-v2 already embeds 24 neutral-loss centers at [rawpeak_flare_v2_arch.py](/root/autodl-tmp/enveda-casmi-2026/src/rawpeak_flare_v2_arch.py:38).
- S2-v2 already contains graph-cut coverage, top-5/top-10 explanation, negative mode, and query-relative versions of those features in [manifest.json](/root/autodl-tmp/enveda-casmi-2026/models/s2_v2_dreams_apex/manifest.json:8).
- On a 30-candidate stratified probe, MAGMa coverage and the existing graph-cut coverage had Pearson **0.568**, so MAGMa is not identical, but it is clearly the same evidence axis.
- The earlier benchmark measured MAGMa-d3 correlations of **0.714 with FPNet, 0.727 with ICE, 0.717 with GL, and 0.684 with FIORA**.

### Runtime

The existing strict Fold-1 benchmark over 100 molecules and 2,500 candidates reports:

- d2: mean **8.32 ms/candidate**, p95 15.62 ms.
- d3: mean **32.75 ms/candidate**, p95 65.26 ms.
- At 10k–20k candidate annotations, that is roughly **5.5–11 minutes** of raw engine work for d3.

The wrapper also calls `get_fragment_info` for every hit. In a separate 32-candidate, heavy-atom-stratified probe using 50 peaks:

- median **55 ms/candidate**
- mean **360 ms/candidate**
- p95 **1.07 s**
- max **6.07 s** for a 77-heavy-atom molecule

That projects to roughly **1–2 CPU hours** for 10k–20k full-wrapper-equivalent annotations. Runtime is affordable within 8.5 hours, but it is not free enough to justify a feature with essentially no established residual value.

### Existing performance evidence

This is already answered empirically in [magma_nl_fold1_bench.json](/root/autodl-tmp/enveda-casmi-2026/experiments/magma_nl_fold1_bench.json:18):

- MAGMa-d3 standalone MRR: **0.5642**.
- Added to the base five-family ensemble: **−0.005**.
- Added to the full seven-family ensemble: **+0.000595**, two wins, zero losses, `P(Δ>0)=0.87`.
- MAGMa-d2 in the full ensemble: **−0.000091**.

That does not clear any useful gate.

**Round-2 reopening probe:** only if someone insists, run a single residual arm—d3 coverage/penalty only on S17 ranks 2–10, KEEP1, no candidate insertion, same five identity/scaffold folds, paired bootstrap, and BH correction across all Wave-11 variants. Kill unless it produces at least **+0.002 MRR on two panels**, positive P_HARD/NP250, and has correlation below roughly 0.95 with existing fragment/FLARE evidence. Based on current evidence, I would not spend the run.

---

## Lever B — MS2Analyzer neutral losses plus SMARTS

### The plugin does less than the claim

[lookup_losses.py](/root/.gemini/config/plugins/mass-spectrometry/skills/neutral_loss_lookup/scripts/lookup_losses.py:15) has **zero dependencies** and no RDKit import. Its computation compares m/z differences to 32 atlas entries. It knows nothing about a candidate’s SMARTS or functional groups.

The proposed candidate-conditioned extension was already implemented in [bench_magma_nl_fold1.py](/root/autodl-tmp/enveda-casmi-2026/scripts/bench_magma_nl_fold1.py:49), including sulfate, phosphate, sugar, uronic-acid, and N-acetylhexosamine patterns.

### Existing implementation and result

A broader, better-engineered version already exists in the natural-product knowledge table:

- Structure annotations use an O-glycoside ring algorithm plus sulfate/phosphate SMARTS in [sugarloss_units.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/sugar_and_acyl_units/sugarloss_units.py:8).
- Frozen reliability rules were fitted on train identity folds 1–4 in [selected_rules.json](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/sugar_and_acyl_units/selected_rules.json:1).
- Its own report says the simple ranking bonus did not improve the panel: main-list MRR **0.3605→0.3597**, PubChem search **0.969→0.969** at [TECHNICAL_NOTES.md](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/TECHNICAL_NOTES.md:289).
- The strict Fold-1 benchmark found NL-SMARTS standalone MRR **0.1908**; adding it to FIORA was 0.0, to Base-5 was **−0.000519**, and to Full-7 was **−0.000231**.

Selected-rule precision also hurts the hypothesis:

- Positive hexose precision **0.589**, recall **0.180**.
- Negative hexose precision **0.705**, recall **0.272**.
- Positive phosphate precision **0.615**, recall **0.132**.
- Negative phosphate precision **0.096**, recall **0.013**.
- Sulfate was not ranking-enabled in either polarity because the usable precision/coverage gate did not pass.

### How often is the claimed ambiguity real?

Using the 277,566 training-structure table and the precomputed structure-unit annotations:

| Ambiguous formula groups | Count |
|---|---:|
| Formula groups with ≥2 training structures | 24,881 |
| Sulfate-present versus sulfate-absent | **18 groups** |
| Phosphate-present versus phosphate-absent | **16 groups** |
| Any O-glycoside-present versus absent | 1,027 groups |
| Hexose-specific mixed group | 300 groups |
| Both sulfate and phosphate structural groups in same full formula | **0** |

The corresponding NP250 Top-100 probe, noting that the supplied score table covers 231 molecules:

| Top-100 same-formula groups | Count |
|---|---:|
| Ambiguous groups | 720 |
| Sulfate mixed | **10** |
| Phosphate mixed | **6** |
| Any O-glycoside mixed | 82 |
| Hexose mixed | 67 |
| ≥2 O-glycoside types | 52 |

At Top-25, there were **zero** sulfate-mixed groups, **three** phosphate-mixed groups, and 46 glycoside-mixed groups.

I then replayed the existing observed-loss reliability flags on the NP250 Top-100 with FPNet-AB as the base. The best additive perturbation among a small predeclared grid was **+0.001974 MRR**, from one rank-2→rank-1 event, with **no change in Top-25 coverage**. Other sensible match/penalty settings were negative. That is exactly the one-event noise scale that should not trigger a new ranker.

The exact-mass information is scientifically real, but it is already present in `smooth_physics` and FLARE, and the candidate-specific structural discriminator has failed twice.

**Round-2 reopening probe:** add only positive-mode hexose and phosphate reliability interactions to the cross-fitted H4s conditional-logit challenger, never the broad ranker. It must beat the continuous-margin H4s control by at least **+0.002**, with a positive lower bound in at least three panels and no leader degradation. Otherwise close it permanently.

---

## Lever C — pH 7.4 ionization

### What the code really does

[standardize_physiological_ionization.py](/root/.gemini/config/plugins/chemistry/skills/cheminformatics_core/scripts/standardize_physiological_ionization.py:1) uses only RDKit, NumPy, and pandas. It imports `Chem`, molecular descriptors, and `rdMolStandardize`; it does **not** use Dimorphite-DL, OpenBabel, or the NIST WebBook client. Zero NIST contamination is confirmed.

But it is not a pH model:

- Carboxylic acids, sulfonic acids, one phosphonic OH, and tetrazoles are hard-coded as charged at [lines 50–105](/root/.gemini/config/plugins/chemistry/skills/cheminformatics_core/scripts/standardize_physiological_ionization.py:50).
- Aliphatic amines, amidines, and guanidines are hard-coded as protonated at [lines 108–144](/root/.gemini/config/plugins/chemistry/skills/cheminformatics_core/scripts/standardize_physiological_ionization.py:108).
- The `--ph` flag is parsed at [line 316](/root/.gemini/config/plugins/chemistry/skills/cheminformatics_core/scripts/standardize_physiological_ionization.py:316), but never used. A pH of 2 and 10 produce the same molecule.
- Multiple acid groups are all deprotonated, rather than selecting the dominant microstate or modeling pKa.

### The mechanism is already banned in this repo

`src/adduct_physics.py` already contains acid/base/phenol/sulfonic/phosphate SMARTS and query-adduct interactions at [adduct_physics.py](/root/autodl-tmp/enveda-casmi-2026/src/adduct_physics.py:155). The historical hard-isomer evaluation measured `adduct_smarts` standalone at **MRR 0.2093 with inverted sign**, and the project explicitly banned `adduct_smarts_total_compat_z` at [postmortem](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-postmortem-and-9day-master-plan-20261205-1115.md:33).

On my NP250 probe, even a fresh, polarity-conditioned acid/base rule peaked at only **+0.000195 MRR**. It added two Top-25 hits but net MRR remained effectively flat.

### Formate/chloride false-penalty risk is severe

The plugin’s dominant microstate is not a valid requirement for adduct formation:

- Of **20,923** training structures observed with formate adducts, **93.2%** had no carboxyl/sulfonic/phosphonic/phenol group.
- Of **1,573** formate-positive, negative-only structures, **91.8%** had no such group.
- Of **7,148** structures observed with chloride, **88.1%** had no such group.
- Visible test has **17/400 molecules** with formate and **1/400** with chloride.

A rule that down-ranks nonacidic candidates in negative mode would therefore be wrong for most formate/chloride examples. A soft interaction is the only defensible use, and that mechanism already failed.

**Rating: KILL.** Round 2 should only revisit it if H4s has an unused slot and the feature is a soft same-formula acid/base contrast that explicitly excludes formate/chloride hard gating—not the plugin’s full ionization-state transformation.

---

## Lever D — 49-adduct exact-mass audit

### The electron-mass claim is false

Both requested chem files are byte-identical. In [chem.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/chem.py:34):

- Electron mass is `0.00054857990`.
- `_ad` subtracts the electron for every acquired charge: `atom_delta - sign*z*electron` at [line 43](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/chem.py:43).
- `neutral_mass` performs the correct `(mz*z-d)/n` inversion at [line 118](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/chem.py:118).

Read-only probe results:

- Visible test: **1,213/1,213 finite**, zero unknown adducts.
- Against the independent plugin table: max neutral-mass difference **1.94×10⁻⁷ Da**.
- Max relative difference: **0.000511 ppm**, from the slightly different potassium atomic mass.
- Precursor-mass round trip: max error **5.68×10⁻¹⁴ Da**.

So there is no 0.55 mDa double-electron bug and no pool-window contamination from this code.

There is a compatibility caveat: the 49-adduct plugin does **not natively accept** the visible test spelling `[M+CH2O2-H]-`; 31 test spectra use it. The repo’s 59-entry table does accept it. Replacing the repo routine with the plugin would create a regression unless an explicit alias is added.

There is a real but immaterial training gap:

- Train has 121 distinct adduct spellings.
- 78 are absent from `chem.ADDUCTS`.
- This produces **339 NaN neutral masses**, precisely **0.01335%** of train.
- The S17 smoke log independently prints `nm nan: 339`.

Visible test has none, and the documented hidden set uses the supported ten. This is a cache-completeness issue, not the cause of the LB gap.

**Rating: KILL as a performance lever.** Keep this as a zero-cost Round-2 pre-submit assertion: all actual test adducts in table, finite masses, and reverse round trip below `1e-12`.

---

## Lever E — score-climb techniques

### 1. Subcenter ArcFace K=3: LOW-ROI DEFER

The source evidence is real but not transferable by default. Herbarium gained about **+0.017** from subcenter-ArcFace and hotel-ID used **K=3**, but those are large image classification problems where acquisition modality creates many examples per class.

H1 is a spectrum-candidate contrastive retriever, not an ArcFace classifier: [model.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/model.py:4), and it trains with hard-negative cross-entropy at [train.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/train.py:115). DreamsNX is also an InfoNCE retrieval adapter at [train_dreams_nx.py](/root/autodl-tmp/enveda-casmi-2026/scripts/train_dreams_nx.py:729), not an ArcFace model.

The current pipeline already conditions on adduct, mode, precursor, and CE, and merges spectra by polarity. K=3 would add a larger hypothesis space without a demonstrated missing modality. With same-formula hard negatives, unused subcenters can easily absorb decoy clusters rather than genuine acquisition modes. It also turns a current 8–14-hour scaling experiment into a new architecture experiment.

The first test should be K=1 versus K=2, same folds, seeds, sampling, and checkpoint budget. K=3 only follows if K=2 demonstrates material gain in same-formula MRR. Requiring K=3 immediately is premature.

### 2. Rank matching: KILL as global fusion

[nx_rerank.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/nx/nx_rerank.py:117) replaces the base score with `-idx`, standardizes it, then blends it with NX. That discards the original continuous margins and treats rank 1→2 exactly like rank 20→21, while making a large rank-1 confidence gap indistinguishable from a tiny one. The previously observed RealPop collapse of **−0.0982** is exactly the expected failure mode.

Rank matching is safe only when:

- all channels are genuinely ordinal and their absolute scale is meaningless;
- the candidate universe is identical;
- no calibrated leader/gate decision uses the margin;
- it is confined to tail ordering, not Rank-1.

It is lethal when the base margin separates a decisive leader from a challenger. Use continuous, per-family calibrated margins for leader decisions. Rank matching can be an ablation arm, never the default fusion.

### 3. Expected-MRR@25: exact opportunity

For candidate posterior truth probabilities \(p_i\), absence probability \(p_0\), and a proposed list with rank \(r_i\):

\[
E[\mathrm{RR@25}]=\sum_{i:\ r_i\le25}\frac{p_i}{r_i}.
\]

This follows directly from the official metric’s first-hit reciprocal rank.

Consequences:

- Sorting candidates by calibrated \(p_i\) descending is already optimal. There is **no extra MRR ordering trick** beyond obtaining the correct posteriors.
- Do not calibrate with a global monotone transform and expect a ranking gain. A monotone transform preserves the list.
- Calibration matters for cross-family fusion and gating because it puts different score families on comparable evidence scales and lets us compute expected harm.
- If candidate \(c\) at rank \(r\) is swapped with the current leader, with other positions moved accordingly:

\[
\Delta E[\mathrm{RR@25}] =
\left(1-\frac1r\right)(p_c-p_1).
\]

- When evicting rank 25 for an outsider, compute the full expected-change sum, including the evicted candidate and absence probability.

So the correct “Expected-MRR” work is a **cross-fitted same-formula posterior model plus exact gain/harm accounting**, not another post-hoc rank transformation.

### 4. S16a postmortem: mandatory lesson

S16a moved **0.521→0.510**, a **−0.011** loss, or **−4.4 total reciprocal-rank points across 400 molecules**. That is not a small measurement wobble.

The available receipt shows why this was structurally risky:

- All **12/12** active visible molecules changed.
- **3** Rank-1 choices changed.
- **11/12** had a top-four change: [S16a receipt](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s16a_v1/000-wave9-vt-receipt.json).

The offline basis was also too weak:

- Real-CE subset N=25: `+0.0493`, but CI **[-0.0209,+0.1196]**, one Rank-1 gain and one loss.
- The 325-molecule no-CE stratum was `−0.0041`, with 27 wins and 73 losses.
- Frozen and cold-decoy FIORA had prior score correlation around **0.9513**.
- `0.35*z_frozen + 0.35*z_timsTOF` therefore added two highly correlated channels, while Frozen FIORA was already present later in the stack. The S16 sign-off itself flagged double Frozen exposure at [line 116](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-s16-signoff-20261206.md:116).

The exact lesson is:

> **Implementation correctness is not transfer evidence. A clean, hash-stable, zero-weight-no-op experiment can still be scientifically wrong if it uses a weak subset proxy, correlated channels, and changes Rank 1 without calibrated promotion precision.**

For Waves 11–13:

- No stacked correlated spectrum model may alter Rank 1 without a cross-fitted challenger and observed promotion precision.
- Residual channels must be continuous and diverse; `ρ≈0.95` is not enough diversity for aggressive leader changes.
- The final-position S17 replay is mandatory. In-source subset gains do not count.
- A negative LB veto is stronger than a positive result on a selected 25-molecule subset.

### BH-FDR, LB noise, and submission guard

These are controls, not alpha sources:

- `oof_report.py` correctly implements paired bootstrap and BH-FDR, but its supported metrics stop before MRR at [line 133](/root/.codex/skills/kaggle-score-climb/scripts/oof_report.py:133). CASMI needs per-molecule RR differences or a custom metric wrapper.
- `lb_noise.py` supports AUC, accuracy, F1, RMSE, MAE, log loss, and correlation, but not MRR at [line 24](/root/.codex/skills/kaggle-score-climb/scripts/lb_noise.py:24). Do not approximate MRR as accuracy. Use molecule/scaffold-paired RR bootstrap.
- `submission_guard.py` verifies columns, IDs, row count, and generic values at [line 80](/root/.codex/skills/kaggle-score-climb/scripts/submission_guard.py:80). With semicolon SMILES it either issues a numeric warning or, with `--skip-numeric`, leaves CASMI-specific risks unchecked. It cannot replace a domain guard for: 25 semicolon entries, no duplicate metric IK14s, valid pinned-RDKit SMILES, candidate-set preservation, maximum displacement, Rank-1 protection, and receipt/zero-weight hashes.

**Round-2 probe for E:**

1. Build the H4s conditional-logit/posterior challenger on S17 Top-25 with molecule/identity/scaffold folds and source-blind features.
2. Compare four arms: continuous base margin; rank-only fusion; continuous base + residual; calibrated posterior gating.
3. Accept a promotion only when its exact expected-RR change is positive and challenger \(p_c>p_1\).
4. Use paired per-molecule RR bootstrap and BH-FDR across every predeclared variant.
5. Require at least `+0.004` OOF MRR, positive lower bound, gains on two panels, Rank-1 harm `<=0.005`, and no NP250/P_HARD regression.
6. Only after H1 base scaling has passed should a K=1 versus K=2 subcenter ablation be considered.

## Immediate operational caveat

I did not contact Kaggle or submit anything. The latest downloaded S17-v10-v3 smoke snapshot in this workspace is **not a pass**: it shows a D2 import fallback and then `Missing Wave-10 assets ... emb=False` in [kernel_v3.log](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v3_smoke/kernel_v3.log). If the current T4 run is a newer repair, wait for a fresh receipt before treating S17 as validated. The new receipt must show applied DreamSNX/D2 scoring, embeddings present, no missing-asset fallback, and a zero-weight ranking no-op.