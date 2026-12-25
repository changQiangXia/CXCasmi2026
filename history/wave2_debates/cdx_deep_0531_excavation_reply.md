Skill note: this request squarely matches `kaggle-score-climb` (evidence-graded, falsifiable score-climb planning), but your explicit no-tool instruction blocks reading its `SKILL.md`, so I'm applying that discipline directly to your embedded evidence. No shell/file/web calls, no sub-agents — pure analysis below.

---

# Verdict up front

Your 4× `0.531` freeze is **not** a ceiling — it's the signature of a broken decision loop: your local P0 ruler has `0.0975` of R2–25 mass in `weak`, while the hidden LB has `~0.001`. Every submission whose P0 gain is >30% driven by `weak` rank-swaps is *a priori* a dud, and that is exactly what `S34b/S35a/S35b/S37a` were. Raw `S38a` is a trap, not an asset: it would ship for a real `+0.006–0.010` at best. Hold it.

Realistic path: **`0.531 → ~0.56` by Dec 12–13 with the assets you already staged, `~0.57–0.59` only if 3+ levers land AND the E180/Zenodo overlap lottery pays.** `0.591` likely requires everything plus a DreaMS-class backbone or better hidden-set coverage than we can prove locally.

---

## 1. Gap decomposition: where `#1 = 0.591` and `#10 = 0.558` are getting it

| Lever | Central LB gain | Tail | Confidence | Dominant mechanism |
|---|---:|---:|---:|---|
| L1: 500k open-library overlay + adduct fix | **+0.012–0.028** | +0.05 | High | miss→R1 rescues; zero-downside injection |
| L2: S38 non-weak fusion, weak-locked | **+0.008–0.015** | +0.020 | Med-High | R2→R1 in non-weak (the `~0.050` mass) |
| L3: whole-DB S38 backfill of weak R2–15 | **+0.004–0.018** | +0.025 | Med (gate-dependent) | miss→R1/R2 via COCONUT+ChEBI |
| L4: ISDB-NP CFM-ID (neg-first) | **+0.003–0.010** | +0.012 | Med | first real neg-mode forward signal |
| L5: S38-v2 retrain on +open spectra | **+0.003–0.012** | +0.015 | Low-Med | generalization; risk of regress |
| L6: DreaMS backbone | 0–+0.020 | +0.025 | Low | lottery, high integration risk |

Stacked central ≈ **+0.030–0.055 → 0.561–0.586**. I'd attribute `#10`'s `+0.027` mostly to L1 (+adduct fix) alone; `#1`'s `+0.060` to L1+L2+L3 plus a better embedding and/or the E180-overlap luck. **These are hypotheses with stated ranges, not measurements** — every lever below has a falsifiable local gate so you never ship a phantom again.

### Lever 1 — library overlay (biggest certain chunk, do it first)

The single most important asymmetry you have not fully exploited: **on `miss` molecules, a wrong injection to R1 costs literally nothing** (MRR contribution is 0 before and 0 after). All FP risk is therefore concentrated in *displacing an existing true R1*. That dictates the design: inject aggressively on misses, displace conservatively.

- **E180-not-in-train + Zenodo-Top128**: include, provenance-tagged, at an ultra-strict tier (`cos≥0.95`, `Δm≤3 ppm`, `K≥6`, same-instrument preference). This is the highest-variance item in the entire plan (0 to +0.035) because it may literally contain hidden-test molecules. **Do NOT NP-filter it** via `natural_products.parquet` — E180X's NP split is about scorer *bias*, not identity *evidence*; a spectrum match stands on its own regardless of the molecule's NP-ness. NP-filtering applies only to S38-scored candidate injections, never to direct experimental matches.
- **Adduct fix**: compute each library structure's neutral monoisotopic mass **from the InChI/formula, never from metadata adduct strings**, then match query-side multi-hypothesis neutral masses (H+/Na+/K+/H2O-loss pos; H−/formate/Cl− neg). `[M+H−H2O]+` of compound A is indistinguishable from `[M+H]+` of compound B (M−18): the only defense is formula-consistency gating plus confidence tiering (`<3 ppm` strong, `3–10 ppm` weak). Cross-adduct enables a structure matched as `[M+Na]+` to support the query's `[M+H]+` via recomputed precursor.
- **FP rate on Enveda timsTOF NPs**: stereoisomers are the real killer (identical MS2). If CCS is present in either source, add a CCS gate (`ΔCCS < 1.5%`) — cheap, decisive. In-source fragments are mitigated by the formula-consistency rule above.
- **MSnLib/GNPS-CC0/MassBank**: coverage of Enveda's *novel* NPs is structurally low (maybe 1–4% of test), so central `+0.006–0.014` — real, but not a miracle.

**Gate G1**: on Fold-0, count queries whose true structure exists in the union library under an adduct-consistent hypothesis; measure promotion at your chosen thresholds; require **≤0.2% demotion of true R1** at those thresholds before shipping.

### Lever 2 — S38 fusion, weak-locked

Realize `S38b`'s local `neg +0.040` with a 0.5–0.6 haircut for fold-overfit and hidden re-weighting: **real `+0.008–0.015`**. Rules:

- **`weak` (pos_only): total rank-swap lockdown.** No R1 movement, ever. The `~0.001` R2–25 mass means swapping has no upside and only `−1/N` downside.
- **`non-weak`: 100% of Z-fusion effort here.** R2→R1 is where the `~0.050` mass lives. Replace the absurd `S5_LOCKED` unanimous-6-GNN gate (2/400 = 0.5% coverage!) with a margin-weighted majority (4/6) **or better, a tiny pairwise R1-vs-R2 re-ranker** trained on Fold-0 (features: S38 score, per-GNN scores, ICE/GL cos, library cos, ppm, K, rank gaps). A GBM on R1/R2 pairs trains in minutes and is worth more than any single score-fusion weight.
- **Guards**: Tier-A veto map applied *before* Cell-41 fusion (your staged `S38a/S38b` currently resurrect sunk E180 synthetics — that's a real −tail risk); UNIQ collision check re-verified *after* promotion, adduct-aware (see T4).

**Gate G2**: Fold-0 non-weak neg MRR@1 up, **0 changes in weak**, ≤1% demotion of true-R1 on `lib_hit`.

### Lever 3 — whole-DB weak backfill

Correct reasoning, one correction to your framing: since weak R2–25 is worth `~0.001`, backfilling R2–15 is *harmless* but only pays if the injected candidate is the **true answer at R1** (or the rare R2). So the metric to optimize is **rescue@1 of currently-missed weak queries**, not "fill diversity." Gain ≈ `weak_share × weak_miss × DB_coverage × retrieval@1`. Your 0.4264 whole-DB MRR@1 is against 436k decoys *without* mass filtering; with `±10 ppm` mass gates the candidate set collapses to hundreds/thousands and retrieval@1 should rise.

**Gate G3 (your local-validation question)**: on Fold-0 `enveda-np-examples` + NP queries where `V66AG` misses Top-25, measure (a) fraction of true structures present in COCONUT+ChEBI (coverage), (b) S38 whole-DB **rescue@1 ≥ 8% and rescue@5 ≥ 15%**. Ship only if both pass; if coverage <10%, the true answers aren't in the DBs and Lever 3 is dead — abandon, don't force it. Watch the distribution mismatch: hidden is NP-heavier than Fold-0, so hidden `weak` share is likely *larger* than P0's 37% — Lever 3 may be worth more on hidden than locally measured.

### Lever 4 — ISDB-NP CFM-ID

Value is real but modest and **neg-mode-prioritized** — that's where you have zero forward model, so even noisy physics beats nothing. Positive mode is already saturated by 6 correlated GNNs + ICE/GL + S38, so CFM-ID adds little there. Engineering: precompute CFM-ID vectors (float16), filter candidates by LOTUS formula vs query neutral mass first, then cosine on the filtered set only — seconds per query, no T4 risk. **Use it as a Z-fusion vote, not S38 training data** (different physics, label noise, and you'd contaminate your only orthogonal scorer).

**Gate G4**: Fold-0 `neg_only` rank-swap accuracy with CFM-ID added vs GNN-only baseline.

### Lever 5 — S38-v2 retrain / DreaMS

Retrain **in the background tonight** — don't let it gate Waves 1–2. Curate ~60–80k clean experimental spectra (MassBank/MSnLib/CC0-GNPS; **exclude synthetic MULTIPLEX and E180 synthetics** from the extra pool to avoid inflating Tier-A scores) + train.parquet + NP4×. Swap only if Fold-0 bridge Spearman ≥ old **and** neg MRR ≥ old **and** no weak demotion. DreaMS is a last-resort lottery for Wave 3 with ≥24h remaining; its entire case is decorrelation (your 6 GNNs are 0.78–0.92 redundant), so if you try it, judge it by *orthogonality + marginal ensemble gain*, not standalone MRR.

---

## 2. What you missed — the order-of-operations kill list

Your "YES!! CHECK ORDER OF OPERATIONS!!" instinct is correct; here is the full pipeline spec and every trap I can see:

**Required pipeline order:** `cell_18` (extended extlib2 + adduct fix, writing into `submission_pre_uniq.csv`) → `cell_22` UNIQ → `cell_25` E180X **as a veto map, not a sink** → `cell_34` VT → `cell_37` P1 overlay → `cell_38` `_weak_group` **recomputed from the new extlib hits** → `cell_39` STRAT (now correctly sees reclassified molecules) → `cell_41` guarded fusion → weak backfill.

**T1 — STRAT reclassification**: If Lever 1 runs inside `cell_18` and populates the `lib_max`/extlib-R1 columns that `_weak_group` reads, newly matched weak molecules move out of `weak` *automatically* and escape the STRAT wipe. If `_weak_group` only reads the original two libraries, **patch cell_38 or the wipe silently eats your best gains.** Verify this column dependency explicitly — it is the difference between +0.015 and +0.003.

**T2 — The P0 weak ruler**: any candidate whose P0 delta is >30% attributable to weak R2–25 swaps is **rejected by policy**. This single rule would have saved all four frozen submissions.

**T3 — Tier-A resurrection**: Cell 41 runs after E180X/UNIQ and scores all 25 rows. Veto map, re-checked post-promotion, non-negotiable.

**T4 — UNIQ global collision**: if two hidden-test molecules are different adducts/spectra of the *same compound*, a global "no duplicate R1" rule demotes a correct second R1 (`−(1−1/25)`). Check train for duplicated structures across spectra; make UNIQ **per-precursor/adduct key**, and in Cell 41 only resolve collisions by confidence margin, never blind demotion.

**T5 — Adduct/formula misassignment**: already covered — multi-hypothesis neutral mass, structure-derived library masses, ppm tiering, formula consistency. Add **cross-polarity reconciliation**: `[M+H]+` and `[M+CH2O2−H]−` of the same compound differ by ~46.0 Da; if both polarities of one compound appear in test, let the two hypotheses vote for each other. Add CCS gates if available.

**T6 — Dead-slot waste**: sinking Tier-A synthetics to Ranks 15–25 clogs slots with structures that can never score. **Replace dead slots with diverse retrieved candidates (Lever 3 backfill), don't just sink.** Dedupe tautomers/duplicate salts on connectivity; preserve distinct stereoisomers but rank them adjacently so stereo-variant coverage isn't wasted.

**T7 — E180X leak check**: `tier_a = enveda180_ik14 − natural_products_ik14` assumes identical InChIKey layers on both sides. Verify full-vs-stripped stereo normalization; a layer mismatch leaks synthetics through the subtraction. Also confirm `natural_products` (153,964) is a *superset-consistent* NP key set, not a noisy intersection.

**T8 — Runtime**: the 47-min smoke is mostly fixed overhead, so don't assume linear scaling. All 500k/574k scoring must be pre-indexed (neutral-mass bins + float16 embedding matrices, GPU matmul per batch). Smoke ≤60 min; hidden extrapolation with a **3× margin** under 8.5h.

**T9 — Don't NP-filter direct matches** (identity evidence vs scorer bias — already covered, but this is the most likely place for someone to silently sabotage the pipeline).

**T10 — Quota discipline**: 19 slots is a lot, but your decision loop has been slot-wasteful. Every submission changes exactly **one lever** vs the previous (A/B), each is falsifiable against LB, and a rollback chain is maintained.

---

## 3. 60-hour battle plan

### Wave 1 — today, Dec 11 (use ≤2 of 4 slots, keep reserve)

**Hold raw `S38a`.** Ship instead:

- **Submission #1 — "C1-OVERLAY" (Lever 1 only, plus mandatory guards):** extended extlib2, adduct fix, E180-not-in-train/Zenodo ultra-strict tier, weak reclassification, STRAT order patch, Tier-A veto + adduct-aware UNIQ. *No S38 fusion.* Expected **0.541–0.551**. If it prints >0.555, the E180/Zenodo lottery paid — re-analyze immediately before anything else.
- **Submission #2 — "C2-FUSION" (adds Lever 2):** S38a-v2 Z-fusion on non-weak only, weak totally locked, pairwise R1/R2 re-ranker instead of `S5_LOCKED`. Expected cumulative **0.547–0.558**.
- Gates G1/G2 must pass first; keep 2 slots for contingencies.

### Wave 2 — tonight through Dec 12 (5+5 slots)

- Start S38-v2 retrain tonight on the 4080 (background; never block smoke tests — T11).
- **Submission #3** adds Lever 3 weak backfill **only if G3 passes** (rescue@1 ≥8%, rescue@5 ≥15%, coverage ≥10%).
- **Submission #4** adds Lever 4 ISDB neg-mode **only if G4 passes**.
- **Submission #5** swaps S38-v2 in **only if all three fold gates beat NP4**.
- Each is a one-lever A/B. Expected cumulative **0.555–0.575** if ≥2 levers land.

### Wave 3 — Dec 13–14 (final ensemble/polish, ~10 slots)

- Combine confirmed levers; add cross-adduct reconciliation, ppm tiering, CCS/stereo handling, dead-slot replacement, tautomer dedupe.
- DreaMS attempt **only** if S38-v2 disappointed and ≥24h remain.
- Freeze all risky changes at T−12h; ship the best stable stack once; reserve 2 slots for rollback/emergency.

**What separates Top-10 from Top-5**: correct adduct handling over a genuinely multi-source library (T1+T5), candidate-pool expansion into novel NPs (T6+G3), and one truly orthogonal scorer applied with weak/non-weak discipline (T2+L2). **Top-1** additionally has E180-adjacent coverage or a DreaMS-class embedding we can only partially replicate.

The go/no-go is simple: **no submission whose P0 gain leans on weak rank-swaps, and no lever shipped without its gate.** Fix the ruler and the order of operations first, and the freeze breaks.