## 0. What changes after the four corrections

Your Round-1 picture was materially wrong in four ways, and they all point in the same direction: **the remaining gap is smaller in "new data" terms than we thought, but larger in "ranking/pipeline hygiene" terms than we thought.**

- `pluskal_ms2` (527k), `gnps` (220k), `massbank` (101k), `mona` (92k), `riken` (347k) are already searched by `sanpier 0.531` via Engine 1's `train.parquet` cache. External-library work is now a **small residual-coverage** lever, not a 500k-spectra lever.
- `e180-not-in-train` is a synthetic-library weird-adduct artifact, not a hidden-test lottery. Kill it.
- Public LB granularity (`~120` molecules, `1 mol ≈ 0.0083`) means most of our `0.531 → 0.531` micro-knob results are **inside the measurement noise**, and every public-LB-tuned knob is at private-LB generalization risk.
- ChEBI/LMSD is *partially* already in `FROZEN_0465` (Engine 2 BIO pool), so "add ChEBI/LMSD" is only a partial lever, and the Engine 1 / PubChem / neural path is the one still stuck on synthetic-biased models.

---

## 1. Corrected gap math

`0.531 → 0.578` is `+0.047 ≈ 5.7 net Rank-1 molecules` on public LB, or `≈ 19 molecules` across the full ~400 (uniform-weight approximation).

`ishankarnick`'s "Rank-2 holds ~10% (~0.050) outside weak" is `≈ 6 public molecules ≈ 20 hidden molecules`. That is essentially the entire visible upside of the *ranking* family of fixes — and it is **not capturable at 100%**, because every wrong swap costs a molecule.

So the honest question is not "which lever gets +0.047" — it's "can we capture 2–4 of those ~6 Rank-2 molecules plus rescue 1–3 currently-missing candidates, without losing molecules to false swaps, in 64 hours." That lands at **~0.545–0.565** with real work, and only a clean architectural jump plausibly reaches 0.570+.

---

## 2. Skeptical re-calibration table

All gains are **public LB points**; `1 molecule ≈ 0.0083`, `Rank-2→1 ≈ 0.0042`. Ranges are honest 80%-ish intervals, medians are planning numbers, not promises.

| Lever | Round-1 read | Corrected reality | Honest ΔLB (median; range) | Verdict |
|---|---|---|---|---|
| **L1** external spectra | `+0.012–+0.028` | 527k MSnLib + 220k GNPS + 101k MB already in train cache; Zenodo leaves only 3,782 truly-novel keys; hidden test is bio extracts | **+0.004**; `+0.000–+0.008` | Keep as cheap append only; D1 decides. Not a headline lever. |
| **L2** whole-DB recall rescue (COCONUT 476k + ChEBI/LMSD 98k) | implied large | Engine 2 already has some BIO pool, but Engine 1 + PubChem + neural Top-25 still synthetic-biased | **+0.008**; `+0.004–+0.015` | Highest-potential non-architectural lever, **unproven**; D3 gates it. |
| **L3** non-weak Rank-1 unlock under multi-paradigm consensus | `+0.010–+0.025` | Real pool ≈ 6 public mols; only capturable at high precision | **+0.012**; `+0.008–+0.017` | Precision dominates: FP/TP must be ≤ 0.1; D2 gates it. Weak stays locked. |
| **L4** ISDB-NP / CFM-ID 4 neg | moderate | Orthogonality on timsTOF `[M-H]-` unknown; QqQ-trained cosine may be noise | **+0.002**; `+0.000–+0.005` | D4 gates; likely veto-vote only, never a standalone swap. |
| **L5** VT / Analog / Class 3 | unclear | Blaise Yonga: rule-based analogs recover few C3; scorers (`v2/x1full/v80`) broken | **+0.001**; `+0.000–+0.004` | **Trap** for new work. Only free re-score of existing VT candidates. |
| **Formula/adduct fixes** | not counted | Bryce one-electron offset, `MASS_CENTER=-1.5ppm`, `[M+H]+` vs `[M-H2O+H]+`, dual-polarity | **+0.004**; `+0.002–+0.008` | **Cheapest, lowest-risk; do first.** |
| **DreaMS fine-tune** | — | 24h+ compute risk, feeds L2/L6 | **+0.004**; `+0.000–+0.012` | Defer; only if L2/L3 underdeliver. |
| **L6** clean retrieval/rerank architecture | — | High variance, ~35–50% completion risk in 64h | attempt value `+0.005–+0.025` | Stage it; do not lead with it. |

**Non-additive stack:** central case ≈ `+0.020–+0.030` → **0.551–0.561**; good run ≈ **0.561–0.566**; floor ≈ **0.540**; tail only with a clean architectural jump ≈ **0.570–0.578**. Reaching `0.591` in 64h is very unlikely without retraining-scale changes.

---

## 3. Cause-by-cause verdicts

**Cause 1 (Rank-1 locking, non-weak): ALIVE, but smaller than feared.**
The `FUSE_KEEP1=True` lock on `ICE-covered` and the 4-GNN unanimity + `cap=15` on `ICE-blind` are the real bottleneck for the ~6-molecule Rank-2 pool. But the fix is **not** "unlock everything" — it's a strict adjudicator with the `E180X` veto, `UNIQ`, same-formula constraint, and a **hard precision gate**. Current `S38a` is buggy in the wrong direction (`wb_wk=0.70` aggressive on `weak`, no veto, no `UNIQ`). Fix that regardless of any measurement.

**Cause 2 (Top-25 recall ceiling, weak): ALIVE and possibly the biggest lever.**
`V66AG` misses are invisible to every re-ranking fix, because re-ranking can only move what's already in Top-25. The whole-DB retrieval rescue (COCONUT + ChEBI/LMSD via the already-trained `S38-SpecBiEnc-NP4`) is the one mechanism that can add molecules rather than just swap ranks. D3 is the single most decision-relevant diagnostic on this list.

**Cause 3 (novel external spectra): DEMOTED to residual.**
The mechanism that still survives is "a spectrum for a structure that was previously structure-only," plus newer MSnLib partitions / adducts `pluskal_ms2` may have missed. That is measured, not guessed. D1's output maps directly to an L1 go/no-go.

**Cause 4 (ISDB-NP CFM-ID 4 neg): UNPROVEN, likely marginal.**
Cosine on timsTOF negative spectra from a collision-energy model is a lottery. Use it only as a low-weight tie-breaker/veto on `neg_only` lists, and only if D4 shows incremental hits with acceptable precision.

**Cause 5 (VT / Class 3): TRAP for new development.**
Do not spend 64h on Class 3 generation. The only defensible move is re-scoring existing VT candidates with `S38 + V12/V14` — an hour of free upside at most.

**Cause 6 (cleaner architecture): PLAUSIBLE explanation of leaders, not an action plan for us.**
The `#1–#4` gap is best explained by whole-DB retrieval + diverse rerankers + better formula/adduct hygiene rather than any single magic dataset. We can steal the cheapest 50% (hygiene + retrieval), not the whole build.

**Explicit kill list:**
- `e180-not-in-train` lottery — dead (synthetic weird adducts).
- "Add GNPS/MassBank/MoNA/MSnLib to the cache" — dead as a *novel* lever (already in `train.parquet`).
- "ChEBI/LMSD is entirely missing" — false for Engine 2; only true for Engine 1/PubChem/neural.
- `wb_wk=0.70` weak aggressiveness — dead; lock `weak` at 100%.
- Over-reacting to the single `ishankarnick` weak `~0.001` probe — dead; N too small to tune on.

---

## 4. The four fast diagnostics (≤ ~45 min total)

Verify the three path constants at the top of each script against your actual cache layout before running. Run D1 first (it's ~5 min and unblocks the others), then D2–D4 with the one GPU.

### Diagnostic 1 — Novel ik14 / NP overlap audit (~5–8 min, mostly download)

```python
import pandas as pd
TRAIN   = "input/train.parquet"
SAMARTALWAR = "<path to samartalwar cache/parquet>"     # VERIFY
NP_IK14 = set(pd.read_parquet(".../natural_products.parquet",
                              columns=["ik14"])["ik14"])  # or COCONUT ik14 set

T = set(pd.read_parquet(TRAIN, columns=["ik14"])["ik14"])
S = set(pd.read_parquet(SAMARTALWAR, columns=["ik14"])["ik14"])

LIBS = {
  "gnps-community-cc0":    "<path>",
  "casmi-open-msms-spectra":"<path>",
  "develuse-extclean":     "<path>",
  "zenodo-top128-novel":   "<novel.audit.json / parquet>",
}
rows = []
for name, p in LIBS.items():
    rows_ = load_rows(p)
    ik = {row_to_ik14(r) for r in rows_}
    nov = ik - T
    rows.append(dict(
        lib=name, spectra=len(rows_), ik14=len(ik),
        in_train=len(ik & T),
        novel_vs_train=len(nov),
        novel_vs_train_and_samartalwar=len(nov - S),
        novel_np=len(nov & NP_IK14)))
print(pd.DataFrame(rows).to_markdown())
```

**Thresholds.** Total `novel_np` across libs `< 2,000` → L1 expected `+0.000–+0.004`, append-only. `2k–10k` → `+0.004–+0.008`, add but don't re-tune. `> 10k` → re-examine whether those ik14 have spectra in the mass range of C2 lists, then reconsider.

### Diagnostic 2 — `S38a-v2` non-weak swap breakdown (~12–18 min)

On Fold-0 P0 **and** the 250 `enveda-np-examples`, reconstruct each list's Top-25 from the frozen prediction cache; tag `weak/non-weak`, `ICE-blind/ICE-covered`, `pos/neg`. For each list record `rank_t` (true answer position). Then simulate swap policies:

```text
policy_a: P0 only
policy_b: P0 + P1(V10/V9/V7cp/V11) unanimity
policy_c: policy_b + V12/V14
policy_d: policy_c + ICE/GL agreement
policy_e: policy_d + P2(S38-SpecBiEnc-NP4)        # E180X veto + UNIQ + same-formula ON
policy_f: policy_e + ISDB-NP neg (neg lists only) # veto-vote weight
```

Report per policy: `swaps`, `TP` (true moved to R1), `FP` (true R1 displaced), `net = TP - FP`, and projected `ΔLB = net * 0.0083 * (public_class2_share ≈ 0.45)`.

**Thresholds.** `net` projected ≥ `+0.008` **and** `FP/TP ≤ 0.10` → L3 GO with that policy. `0.05 < FP/TP ≤ 0.20` → tighten (add E180X veto, `UNIQ`, cap 8–10). `FP/TP > 0.20` or `net < +0.004` → keep lock. Separately: on `weak`, if the public pool has `< 15` molecules, declare it unmeasurable and **default to 100% lock, zero swaps** — do not tune `wb_wk` at all.

### Diagnostic 3 — Whole-DB retrieval rescue rate (~12–15 min, cached embeddings)

Take Fold-0 NP molecules where `V66AG` Top-25 **misses** the true structure (`rank_t > 25` or absent). Build the candidate set from COCONUT 2.0 (476k) + ChEBI/LMSD (98k) filtered to `±10 ppm` of the precursor (run `±15 ppm` as a sensitivity check). Score with the pretrained `S38-SpecBiEnc-NP4`:

```text
metrics: Recall@1, Recall@5, Recall@25 on the miss set
        rescue_rate = fraction where true lands in 2..10
        external_overlap = fraction of rescued trues present in D1's novel libs
```

**Thresholds.** `Recall@25 ≥ 0.25` on the miss set → L2 GO: append rescued candidates at **R2–5**, promote to R1 only under `S38 + ICE/GL + V12/V14` unanimity. `0.10–0.25` → run one careful variant only. `< 0.10` → **kill L2**, spend the hours on L3 and formula hygiene.

### Diagnostic 4 — ISDB-NP CFM-ID 4 negative-mode signal check (~6–8 min)

Sample 200–500 `[M-H]-` spectra from Fold-0 `neg_only` NPs + `enveda-np-examples`. For each, take the same-formula Top-25 candidates and compute CFM-ID 4 cosine:

```text
metrics: P@1, MRR, incremental_R1 = fraction where CFM rank1 == true
         AND all GNN rank1 != true
         precision of CFM-first when used as a swap trigger
```

**Thresholds.** `incremental_R1 ≥ 0.03` with swap-trigger precision comparable to policy `f` in D2 → use as a **low-weight veto/support vote** on `neg_only` only. Otherwise kill L4. Expect mediocre cosine from timsTOF intensities; treat it as orthogonal only where the GNNs are already uncertain.

---

## 5. Private-LB generalization guardrails

- Treat the public 120-mol set as **one noisy draw**, not ground truth. `ishankarnick`'s `weak ~0.001` is a single probe of an even smaller weak subpool — it must not move any threshold by itself.
- Only ship a public-tuned knob if it has (a) a mechanism, not just a number, (b) agreement on Fold-0 **and** `enveda-np-examples`, and (c) public gain ≥ ~`+0.004` (≥ half a molecule; below that it's indistinguishable from rounding/noise).
- Expect per-molecule deltas to **shrink on the 280-mol private set** (≈ 2.3× more molecules), so a `+0.008` public result is not a promise of `+0.008` private — and an overfit public knob can go *negative* privately.
- Never loosen `cap`, `STRAT`, `NB12`, `VT strat='notrestpos'`, or `weak` thresholds on public-only evidence. These stay frozen at known-good values unless a mechanism change requires it.

**Safe anchor submission (today, submission 1):** fix `S38a` semantics only — `E180X` Tier-A veto, `UNIQ` check, `weak` locked 100%, `non-weak` swaps only under the D2-approved consensus policy with `cap ≤ 15` and same-formula — plus any D2/D4-verified formula/adduct corrections. Expected `+0.004–+0.012` public; lowest private downside.

**Bold upside submission (today, submission 2):** anchor **plus exactly one** of the two D-gated levers — either D3-gated rescued candidates into R2–5, or D2-approved non-weak unlocking at a slightly looser cap. Do not stack both, and do not ship it until the anchor confirms no regression.

---

## 6. Revised go/no-go decision tree

1. **Run D1–D4 now** (~45 min, one GPU). Kill `e180`, kill L4/L5 unless D4/D2 say otherwise.
2. **D2 passes (`net ≥ +0.008`, `FP/TP ≤ 0.10`)** → non-weak R1 unlocking is today's primary L3 lever. Weak stays locked.
3. **D3 passes (`Recall@25 ≥ 0.25` on miss set)** → whole-DB rescue becomes today's primary L2 lever; rescued candidates enter at R2–5, never directly at R1.
4. **D1 shows `novel_np < 2k`** → L1 demoted to append-only; do not spend a submission on it.
5. **Cheap formula/adduct audit always runs first** (one-electron offsets, `MASS_CENTER`, `[M+H]+`/`[M-H2O+H]+`, dual-polarity): it's the only lever with near-zero downside.
6. **Submission 1 = anchor; submission 2 = anchor + one GO lever.** No untested stacking.
7. **Only if both D2 and D3 underdeliver** → spend tomorrow on the staged architectural jump (clean whole-DB retrieval + diverse rerankers), with DreaMS fine-tuning as a component, not a plan by itself.

**Honest ceiling:** with discipline and both D2/D3 passing, **0.550–0.565** is a realistic 64-hour outcome from this base; the 0.570+ tier requires a cleaner retrieval/rerank architecture than patching `V66AG`, and 0.591 is very unlikely without retraining-scale investment. Plan for 0.545–0.555 as the defensible anchor path and treat anything above 0.560 as upside, not the base case.