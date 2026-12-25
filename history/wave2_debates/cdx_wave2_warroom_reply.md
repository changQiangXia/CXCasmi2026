## Bottom line

Use **RTX 4080 Option D**: freeze and integrate `DreamsFP-D2`, verify exact parity with `0.532`, and spend the remaining time on the three scoring slots. Do **not** start a new two-hour model unless it is completely isolated from the submission path. A new model cannot finish training, be validated on untouched chemistry, pass end-to-end policy tests, and survive a one-hour commit with enough time left to act on its result.

The strongest evidence is not the cumulative `+0.015` estimate. It is narrower:

1. `DreamsFP-D2` supplies an unusually orthogonal ranker with a large gain on the small doubly-zero-leak slate.
2. A **true mass-invalid rescue** is physically compelling when the candidate’s adduct and residual are reconstructed correctly.
3. Requiring ICEBERG and GLACIER to support the challenger is much safer than relaxing them.
4. Almost everything else—`MASS-TOP8`, `lm>=0.80` R2–25, and the cumulative caps—has small estimated effects, substantial analyst-selection exposure, and a high chance of transferring weakly.

The central estimate should be closer to `0.535–0.545`, with a credible upside into the high `0.54`s. Reaching `0.560+` requires both aggressive assumptions to transfer and substantially more gain than the locked evidence supports.

## Trap audit

### The common problem: these are fitted policies, not independent confirmations

The thresholds, model combinations, caps, and rescue categories were all selected after observing the same `CLEAN_F0` and timsTOF results. Murcko folds do not cure this when the decision rule was developed using all folds. Likewise, permutation or bootstrap `P=1.000` means the selected rule is clearly better on those records; it is not a posterior probability of live transfer.

Every reported rule needs an **end-to-end counterfactual**, not just reranking metrics:

- Start from the exact live `0.532` object immediately before the relevant decision.
- Assert that the upstream Rank-1 object is the exact object later selected.
- Recompute the rule as a pure function of upstream state.
- Replay the unmodified branch and require byte-identical output on the 42/42 pure cases.
- Report touched count, correct rescues, false rescues, cap-bound cases, and abstentions separately by `lm>=0.80`, `lm<0.80`, base-25, novel-12, timsTOF, positive, and negative.
- Fail closed on missing arrays, NaN scores, absent adduct definitions, duplicate structures, or an unverified candidate index.

The most dangerous artifact would be a correct score produced by comparing the wrong candidate IDs.

### (a) `L1`: `ig_drop < 0.60` is too permissive

On hard isomers, relative difference is a much better quantity than absolute `ig0`. That part is sound. The threshold is not.

Use **`ig_drop < 0.0`**—meaning ICEBERG and GLACIER must actively prefer the challenger, not merely fail to prefer Rank 1. Treat a near-zero difference as an abstention rather than a pass. If a numerical margin is used, it should reject tiny sign flips; calibrated z-scores make a small safety margin more defensible than accepting `0.59`.

Recommended hierarchy:

- `0.60`: exploratory only. It allows ICE/GL to oppose an override by a meaningful amount.
- `0.30–0.50`: only if live Sub 2 gives clear, material evidence that opening the brake helps.
- `0.00`: safest live default.
- Strictly positive challenger preference plus minimum margin: preferred guard when confidence calibration is trusted.

Absence of ICE/GL on novel candidates must mean **no override**, not automatic passage. Keep the original `ig0 < 1.20` logic untouched on paths where its semantics are preserved.

A live upstream brake cannot simply be assumed calibrated because it was calibrated on another model. But `CLEAN_F0` already demonstrates why absolute vetoes fail: the score level alone does not distinguish a strong wrong Rank 1 from a strong true isomer. Requiring relative support remains justified. Allowing substantial opposition does not.

### `L2`: RAM-only Parliament is promising, but it is not independent evidence

`V11` and `V7CP` being already resident is operationally attractive. The problem is double counting and correlated errors.

- Average within model families before voting across families. Do not sum three correlated scores against two correlated scores.
- Rank-normalize scores within each slate; raw scores from different networks are not comparable.
- Require a margin, not just thresholds.
- Treat missing family output as opposition/abstention.
- Keep exact library matches outside this lane unless the mass assignment itself is invalid.

L2 is best used as a **verifier attached to a specific candidate**, not as another vote that can manufacture a rescue on its own.

### (b) `L3`: split mass-invalid rescue from same-mass C1 override

These are materially different problems and should not share one action rule.

#### True mass-invalid library match

This is the safest part of L3 **if** the residual is computed from authoritative runtime data:

- Precursor m/z from the apex object used by `0.532`.
- Candidate neutral molecular mass.
- The exact ion/adduct assignment used to place that candidate in the library.
- Polarity, charge, isotope, and neutral-loss interpretation.
- The same mass transform used upstream.

Do not reconstruct mass from a copied `p0`, `lib_max`, or a generic hydrogen/adduct formula. A `-65,786 ppm` value can coexist with a genuinely false library match while still being an artifact of candidate/adduct reconstruction. The forensic result establishes that `r=1` was false; it does not by itself establish that the ppm number was physically meaningful.

Only apply out-of-band rescue when the upstream candidate has an unambiguous chemical identity. If multiple adducts or neutral losses are plausible, if the adduct assignment is missing, or if the residual depends on an undocumented dictionary, preserve Rank 1.

Use a wide, instrument-aware tolerance. The visible timsTOF offsets of `-2.31` and `-1.69 ppm` do not justify a global `-1.5 ppm` center for every polarity or acquisition mode. Estimate the residual distribution per polarity/mode from high-confidence matches on that test batch, shrink sparse estimates toward a broad prior, and allow an uncertainty band. Promote only when the positive mass evidence is strong; demote only when the same adduct is known.

#### Same-mass false library match

The eight inspected cases are convincing evidence of a real failure mode: high spectral similarity does not establish the correct positional isomer. Every case had ICEBERG and GLACIER strongly favoring the challenger.

But the rule is being defined after seeing exactly those cases. On hidden data, some C1 spectral hits will be correct and some competitors may be near-copy structures. Therefore:

- Require all five paradigms, including D2 when available, to favor the challenger with a real margin.
- Require authoritative mass compatibility; genuine mass invalidity can use the safer lane above.
- Preserve structurally identical duplicates and ambiguities that MS/MS cannot resolve, such as stereoisomers.
- Protect strong library hits whose identity is unique and whose putative library spectrum is not contradicted by the independent paradigms.
- Do not optimize the guard so tightly around the eight observed cases that it collapses to a brittle “cosine > 0.99” exception.

Five paradigms agreeing is stronger than any single model. It is still not proof of structure. Give this lane a modest cap and keep it out of the conservative D2-only slot.

### (c) `DreamsFP-D2` is the best new model; `dreamsfp_d3_full` should not be submitted

D2 deserves the RTX time. It is public, older, licensed, auditable, and strongly orthogonal. Before submission, record the exact artifact hash, license notices, training-data manifest, model code commit, fingerprint bit ordering, and permitted external-resource status under the competition rules. Those checks matter more than the lack of an `lm` overlap with `0.532`.

Also verify leakage at a chemical-family level. Exact molecule exclusion is insufficient if the same InChIKey first block, Murcko family, tautomer/salt, or tight analog set appears in both training and evaluation. Verify that fingerprint bit mapping matches the BioNP database exactly.

Reject `dreamsfp_d3_full` for scoring:

- December 12 is too close to the cutoff to absorb an audit failure.
- No README means no verifiable training procedure, data manifest, or exclusion policy.
- “Continued on full train” makes independent leakage validation impossible without its training provenance.
- CC-BY establishes copyright permissions, not competition eligibility or absence of benchmark-label adaptation.

It can be a retrospective diagnostic. It should not influence tonight’s thresholds or appear in a submitted notebook.

### Why D2 lost one top-1 swap while winning ranking

There are only ten swaps in that `N=107` test. Accuracy fell from `0.8778` to `0.8676` and timsTOF TP fell from `2/2` to `1/2`. That is approximately one costly top-1 trade, not evidence that the ranker is weaker.

MRR improves when D2 moves a true compound from rank 5 to rank 2, or moves a wrong compound away from rank 1 even when the true compound remains below rank 1. Top-1 override accuracy only improves when a candidate crosses the decision boundary. Those are different objectives:

- MRR measures expected rank quality.
- A hard rescue measures expected utilities at the override boundary.
- A single wrong override can outweigh several useful rank movements if those movements never reach top 1.

That is exactly why D2 should first be judged as a **slate ranker and candidate generator**, then admitted into R1 decisions only through a consensus/confidence policy. Do not infer from its MRR that it should automatically veto the existing 3P decision.

Two more issues need paired evaluation:

- Replacing two models with one changes ensemble weight and removes possible positive/negative or scaffold-specific coverage.
- Appending D2 changes the number of votes. If each model gets one rank point, the larger family can dominate without evidence.

Compare equal-family-weighted versions on identical slates: baseline; D2 replacing the `S38+S39` family; D2 added as a fourth family; and D2 replacing one existing family.

### (d) `MASS-TOP8` and `lm>=0.80` R2–25 are secondary levers

`MASS-TOP8` is a clean concept with a tiny timsTOF estimate, `+0.0010`. Its danger is not the calibration offset alone; it is missing or ambiguous adduct chemistry.

A candidate must never be placed behind another because the code failed to recognize `[M-H2O+H]+`, `[M+FA-H]-`, its own polarity, or another precursor interpretation. The safest version:

- Reorders only Ranks 2–8, never Rank 1.
- Uses complete adduct-resolved residuals for every moved candidate.
- Applies only where all compared candidates are mass-compatible or definitively mass-incompatible under the same assignment.
- Leaves ambiguous candidates in their existing relative position.
- Is robust across the observed `-1.5` to `-2.3 ppm` range rather than using a sharp seven-ppm cutoff.

A batch-calibrated uncertainty model is preferable to a hard center. Even with that protection, this is worth `1e-3`, not a dedicated scoring slot.

The `lm>=0.80` R2–25 gain is also tiny on timsTOF, `+0.0008`. It is distinct from `0.532` NEON17, so it is legitimate to test, but high library similarity does not guarantee correctness. Preserve a strong margin gap and apply reranking mainly to near-ties. A large confident C1 gap is not “unshielded”; it is an intentional prior. Do not let a noisy auxiliary score reverse it.

I would not put R2–25 reranking in the same headline slot as R1 rescues unless both independently pass. It is a useful third-axis experiment, not a major expected gain.

### A major omission: verify the candidate universe before refining decisions

Before adding another ranker, confirm where rank errors originate:

- Wrong compound is absent from the candidate universe.
- Right compound is present but retrieval fails for BioNP.
- Right compound is present but R1 ranker selects another.
- Right compound ranks strongly but the brake blocks it.
- Right compound reaches Rank 1 only under an invalid adduct interpretation.

D2 fingerprint retrieval should enter as a **union**, not a replacement: preserve the existing BioNP top-12 path and add chemically valid D2 candidates. Evaluate recall@K and end-to-end top-1 together. A larger K can improve recall while lowering top-1 precision, so retrieval recall alone is not success.

Use continuous predicted fingerprint probabilities rather than hard-thresholding uncertain bits. Verify the 10,226-bit mapping against the database. Apply formula/adduct filters before similarity. Count D2 twice cautiously when it both generates and reranks candidates; calibrate the joint path as one system.

Similarly, the read-only NEON17 export should initially be a **brake**, not another additive vote. Eight correlated architectures can overwhelm the models whose errors they are supposed to detect. Admit NEON17 to R2–25 continuous scoring only after matched ablation and scale calibration.

## RTX 4080 verdict: Option D

Do not start a new training run. Use the GPU for D2 inference, fingerprint retrieval, exhaustive shadow scoring, and end-to-end replay.

The ROI calculation is unfavorable:

- Training a fold model takes about one to two hours, even before validating thresholds and end-to-end decisions.
- A subsequent full training run has no leakage-free validation for the molecules it newly includes.
- Integration, notebook parity checks, artifact packaging, and commit time consume another one to two hours.
- A training result arriving with roughly two hours left cannot safely affect more than one knobs-limited slot.

Option A has value as a future experiment if a frozen manifest and proper nested validation already exist. It is not tonight’s bottleneck. Option B changes architecture, training distribution, weighting, and conditioning simultaneously; any gain will be impossible to attribute in the available time. Option C covers only positive-mode chemistry, which is especially unattractive given the timsTOF errors are central to this plan.

“Idle GPU” is not evidence that training is the marginal-value action. The scarce resources now are validation time, trustworthy decisions, and commit slots.

## Exact Wave 2 portfolio

Build all three branches now, but do not spend a scoring slot until Sub 1 and Sub 2 are visible or the no-information cutoff is reached.

Let:

- `Δ1 = Sub1 − 0.532`
- `Δ2 = Sub2 − 0.532`
- `Δ21 = Sub2 − Sub1`

A positive `Δ21` is stronger evidence that opening the relative brake helps, but Sub 2 differs in `tau_lib`, base margin, and cap as well as the brake. It cannot identify which one caused the gain. Do not fit a multiplier from two points.

### Branch 1: Sub 2 materially beats both Sub 1 and the base

Use this branch when `Δ2` and `Δ21` are both positive by a material LB margin, roughly at least `+0.003`.

- **Slot 3 — D2 ranker only.** Exact `0.532` behavior except the D2 family is integrated into low-confidence ranking. Equal family weights, C1 protected, existing brake retained, no L1–L3 relief, no retrieval expansion, no R2–25 postprocessing.
- **Slot 4 — D2 plus conservative decision policy.** Add relative ICE/GL support at the `ig_drop < 0.0` boundary, L2 family voting with margins, and a modest cap no greater than the Sub 2 cap. Do not use `0.60`, and do not include same-mass C1 overrides.
- **Slot 5 — Integrated ceiling branch.** Slot 4 plus authoritative mass-invalid rescue, five-paradigm same-mass C1 override with strong C1 guards, and the D2 BioNP union path. Keep the original top-12 candidates. Use no R2–25/MASS expansion unless those passed separately.

This gives a clear escalation from ranker to policy to broader integration.

### Branch 2: Sub 2 is flat or worse than Sub 1

Treat `Δ21` near zero or negative as evidence against broad brake relaxation.

- **Slot 3 — D2 ranker only.** Unchanged.
- **Slot 4 — Physics and unanimous consensus.** Exact base plus D2, with authoritative mass-invalid rescue and a strict all-family challenger rule. Require ICE/GL and D2 to favor the challenger with real margins. Keep `lm>=0.80` R2–25 out.
- **Slot 5 — Candidate-generation branch.** Slot 4 without same-mass C1 overrides, plus D2 fingerprint retrieval as a union and gated mass-based R2–25/TOP8 postprocessing. Preserve every existing candidate and Rank 1.

This avoids repeatedly paying for an `ig` relaxation that the live experiment has told us is not useful.

### Branch 3: Sub 1 clearly beats Sub 2 and the base

The purified brake appears valuable.

- **Slot 3:** D2 ranker only, with the current strong brake untouched.
- **Slot 4:** D2 plus mass-invalid rescue only. No relative `ig` relief.
- **Slot 5:** D2 retrieval union plus tightly gated mass/ranking postprocessing, while preserving the current purified decision policy.

### If neither score is visible before the cutoff

Take Branch 2. Missing evidence is not permission to assume the relaxed threshold generalizes.

## What not to spend a slot on

- `dreamsfp_d3_full`.
- `ig_drop < 0.60`, or any rule that allows ICE/GL to oppose an override.
- A standalone `MASS-TOP8` slot.
- A standalone `lm>=0.80` R2–25 slot.
- Pure RRF without family weighting.
- Continuous `s0 + w*z_D2` substitution solely because it is conceptually elegant. It requires a real live representation of `s0`, comparable calibration, and end-to-end evidence. The safe first use of D2 is rank-level.
- Replacing the existing BioNP top-12 with D2 retrieval.
- A new training run.

The winning plan is not the largest cumulative stack from `CLEAN_F0`. It is three clean, frozen instantiations of the exact `0.532` system: one that establishes D2’s transfer, one that safely converts D2’s ranking strength into decisions, and one that expands the candidate universe while making every aggressive action physically or unanimously justified.