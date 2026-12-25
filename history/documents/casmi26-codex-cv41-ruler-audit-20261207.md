**Verdict: REJECTED as the official CV4.1 ruler in its current form.** The identity and arm-isolation work is strong, but three headline panels compare the wrong operator or the wrong baseline. The ruler is salvageable, but its current Panel 3/4/5 verdicts are not.

I read all 2,056 lines of the builder and evaluator and performed read-only checks. All 13 hashes listed in the build receipt match their artifacts. No training, submission, or file edit was performed.

## What genuinely passed

- The official identity join is correct:
  - `250/250` panel molecules map through `normalized_smiles -> chem.score_key()`.
  - All `1,184` Enveda spectra are accounted for.
  - Stored and scorer keys are one-to-one over this cohort.
  - Exactly `16`, not 15, stored keys differ from scorer keys.
- The corrected PubChem table is exact:
  - `246` molecules, `24,544` rows, `230` truth-bearing molecules.
  - All `23,876` unique candidate SMILES were independently rerun through the official RDKit canonicalizer: zero scorer-key mismatches.
  - Four legitimate truncated windows contain `66`, `87`, `93`, and `98` unique structures; the “full Top-100” wording is slightly overstated but not a scoring bug.
- D2 training has zero exact scorer-key overlap with the panel.
- No ruler code or imported scoring dependency reads stale `dreams_fp_D`.
- V11 arm isolation passes:
  - All six V11 files contain exactly `6,150` rows, `246 × 25`.
  - Every V11 candidate set exactly matches its declared arm.
  - V10/V9/V7-CrossPhys use one common candidate-independent superset. Their source confirms no candidate-to-candidate attention.
- The D2/DNX neural paths are genuinely FP32 with no autocast, and the first 25 reversed-order replays are bit-exact.

## Fatal defect 1: CV4.1 does not implement live 0.527 KEEP1

Your suspicion is correct. Live kozykappa removes slot 1 before reranking at [cell36_decoded.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py:817):

```python
_rest = _top25[1:]
_order = rerank_multi(_rest, ..., _fms[1:], ...)
```

The live helper also uses sample standard deviation, `ddof=1`, at [gl_fuse.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/ahmedberatozer-casmi26-glacier/gl_fuse.py:60).

CV4.1 instead normalizes the full 25-candidate formula group and only locks slot 0 afterward at [cv41_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv41_eval_ruler.py:212) and [cv41_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv41_eval_ruler.py:645). That changes the z-score surface for every same-formula group containing rank 1. It is a different operator.

| Panel | Live 0.527 | CV4.1 | Error |
|---|---:|---:|---:|
| `cb` base 6P | `0.93169` | `0.92985` | `-0.00184` |
| `hard` base 6P | `0.77617` | `0.77725` | `+0.00108` |
| `np1500` base 6P | `0.87313` | `0.87420` | `+0.00107` |
| NP246 exact 6P base | `0.42716` | `0.43780` | `+0.01064` |

The imported `rerank_multi_exact` is not an exact replica either: it uses population standard deviation at [bench_jnliang6p_plus_xphys2x384.py](/root/autodl-tmp/enveda-casmi-2026/scripts/bench_jnliang6p_plus_xphys2x384.py:490). CV4.1 also never calls it; it reimplements the wrong full-group transform.

At live parity, the F1 result is much weaker:

| Panel | Base | F1 w=0.25 | Δ vs base | Δ vs Shrink6P |
|---|---:|---:|---:|---:|
| `cb` | `0.93169` | `0.93330` | `+0.00161 [0.00000,+0.00470]` | `+0.00016 [0.00000,+0.00044]` |
| `hard` | `0.77617` | `0.77616` | `-0.00001 [-0.00074,+0.00070]` | `+0.00025 [-0.00059,+0.00113]` |
| `np1500` | `0.87313` | `0.87300` | `-0.00013 [-0.00048,+0.00018]` | `+0.00056 [-0.00012,+0.00128]` |

F1 does not survive globally. The earlier apparent `hard +0.00059` was produced by the wrong normalization surface. The only defensible statement is a tiny `cb`-conditional effect, not significantly better than the Shrink6P control.

## Fatal defect 2: Panel 3’s `Base_V66AG` is not V66AG

`main_candidates.parquet` is the main-channel list **before PubChem merge**. Its `structure_removed_from_pool` MRR `0.36053` is exactly the dataset’s documented “main list only / no PubChem insertion” value at [TECHNICAL_NOTES.md](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark/TECHNICAL_NOTES.md:116).

Live V66AG does not use all PubChem tail candidates. It interleaves five PubChem proposals at slots `2,4,6,8,10` or `4,8,12,16,20`, and optionally promotes one proposal, at [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:2372). `REL_TH=600` chooses aggressive versus gentle slots; it does not admit or reject the channel. The `lib_max >= 0.9` gate is the no-insertion condition.

The dataset’s own Class-3 replay gives:

- Main list only: `0.36053`
- Fixed five-slot merge: `0.51912`
- `FPNet_Top25_only` raw-main tail: `0.39100`, `R@25=196`
- Live five-slot base plus the same FPNet tail: `0.51965`, `R@25=241→243`
- Live base plus D2+0.5DNX tail: `0.51975`, `R@25=243`
- Live base plus shuffled-DNX tail: `0.51989`, `R@25=244`

Therefore:

- The `+97` is real relative to the **pre-merge** list.
- It is approximately `+0.00052`, only two net R@25 rescues, relative to the live merge.
- Its paired live-base interval crosses zero: `[-0.00048,+0.00159]`.
- The shuffled control is slightly better on the live base. There is no credible D2+DNX incremental signal there.

Panel 3 also sorts PubChem candidates by raw `fpnet_score`, while live `probe_one` ranks them by `z(fpnet)+0.25·popularity`, plus later priors. Its `FPNet_Top25_only` name is also inaccurate: it preserves the raw main Top-12 and injects only a PubChem-derived tail.

### Why `Ctrl_ShufDNX` behaves differently

In Panel 1, shuffling DNX z-scores reorders a **fixed candidate set** and directly destroys the evidence used to rank within that set. The `-0.14733` collapse is expected.

In Panel 3, the shuffled score is used to select up to 13 members from a truth-rich PubChem Top-100. Even that arm has truth in its Top-25 for `195/246` molecules, versus only `99/250` hits in the raw main list. The result is candidate admission, not evidence that shuffled DNX can rank candidates.

### Why the `lib_max < 0.70` guard helps one loss and destroys many rescues

Exactly:

- The sole Class-2 displacement is `FBWWXAGANVJTLU`, base rank 23, `lib_max=0.78279`. The guard leaves that list untouched and removes the loss.
- For D2+0.5DNX Class-3a, `36` rescues have `lib_max >= 0.70`, so `+110` becomes `+74`.
- For FPNet-only, `29` rescues are lost, so `+97` becomes `+68`.

The guard is therefore a blunt trade: avoid one rank-23 loss at the cost of dozens of rescued truths. It is not validated as a general safety gate.

### 6P after injection was never tested

Panel 3 only changes candidate membership and order; it never invokes `_eval_6p_same_formula_arm`. An exact post-injection 6P test cannot be reconstructed from the checked-in artifacts because the raw main Top-12 contains 497 generated `pool_row=-1` candidates with no retained SMILES. Those candidates have no checked-in 4P/V11 score vectors.

A truth-constrained 6P test would require a fresh end-to-end export of the actual live list with every generated SMILES, followed by arm-specific V11 scoring. Until that exists, any claim about “6P after injection” is unevidenced.

## Fatal defect 3: Panel 1 is not a clean, molecule-independent lockbox

The report’s `N=377` is 377 SID×polarity groups, not 377 molecules:

- `258` selected split rows
- `240` unique scorer keys
- `13` keys occur in two D2 domains

Paired bootstrap at [cv41_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv41_eval_ruler.py:43) resamples these rows independently. Clustering multiple groups by scorer key changes the G1 result:

| Contrast | Reported row bootstrap | Structure-clustered |
|---|---|---|
| Fusion − D2 | `+0.01508 [+0.00099,+0.02961]` | `+0.01244 [-0.00171,+0.02682]` |
| Fusion − Ctrl_D2 | `+0.01182 [-0.00150,+0.02550]` | `+0.01119 [-0.00349,+0.02641]` |

The pre-registered G1 criterion, “lower 95% CI > 0,” therefore **fails**.

Panel 1 also constructs every candidate window from the hidden truth’s pool mass, `pmass[pid]`, at [cv41_build_and_score_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv41_build_and_score_ruler.py:1153), rather than from the query spectra’s measured neutral mass. `spec_meta.parquet` already contains the measured `nm`; the code omits it when loading metadata. This is label-informed candidate admission, not an end-to-end production replay.

## Precise correctness of the main claims

- `250/250` mapping: **PASS**
- `246/230` corrected PubChem table: **PASS**
- Stale `dreams_fp_D`: **PASS**
- V11 cross-arm leaks: **none found**
- Full-ruler Pure FP32 determinism: **not proven**
  - `torch.use_deterministic_algorithms(..., warn_only=True)` at [cv41_build_and_score_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv41_build_and_score_ruler.py:98) permits warnings.
  - D2/DNX repeat tests cover only 25 molecules.
  - V10/V9/V7CP/V11 and sealed20 have no full repeat digest.
  - The batch-1 versus batch-32 difference is recorded, not asserted.
  - 4P checkpoint, F0, NX, script, environment, and enriched-table hashes are absent from the receipt.
- Live 0.527 KEEP1 parity: **FAIL**
- Panel 1 leakage/statistics: **FAIL**
- Panel 3 baseline semantics: **FAIL**
- Panel 4 F1 interpretation: **FAIL**
- Panel 5 gates: **FAIL because they inherit the above**
  - G1 fails under clustering.
  - G2 uses the wrong Panel 3 baseline.
  - G3/G4 can pass by doing nothing.
  - G6 checks only partial repeat receipts and trivial KEEP1 conditions.

## What survives, brutally

- Identity correction, top-100 reconstruction, stale-column removal, and V11 arm isolation survive.
- On the corrected NP246 ranker panel, D2 and DNX are individually useful:
  - Exact-live base: `0.42716`
  - D2: `0.43429`
  - DNX: `0.43798`
  - D2+0.5DNX: `0.43742`
- The blend is not better than DNX or D2. Its improvement over D2 has CI `[-0.00068,+0.00752]`.
- Using the blend only to select the F7a tail and then ranking with stock 6P reaches `0.43927` versus `0.42716`, with `R@25 197→214` and CI `[+0.00635,+0.01873]`. That is a candidate-set effect, not additive D2/DNX reranking.
- That candidate-set gain does not drop into live V66AG: after its merged Top-12, the gain is only about `+0.0006`.
- Sealed20 does not establish a DNX residual over D2 after structure clustering.
- F1 does not survive globally.
- Panel 3’s `+97` does not survive comparison with live V66AG.

## Required repair before CV4.1 can be official

1. Replace full-group KEEP1 normalization in Panel 2 and Panel 4 with the actual live sliced call on `smis[1:]/fms[1:]`, using `ddof=1`.
2. Rebuild Panel 3 from the live fixed-slot or promoted V66AG list, use the real PubChem `S=z(fpnet)+0.25·popularity` ordering, and add `PC-alone` and `live-merge` controls.
3. Rebuild Panel 1 candidate windows from query-derived neutral mass and cluster bootstrap by scorer key.
4. Export generated-candidate SMILES and score the exact post-injection candidate lists before any 6P-after-injection claim.
5. Add full repeat hashes for V10/V9/V7CP/V11 and sealed20, use `warn_only=False`, and hash every script, checkpoint, environment, and enriched table.

## Single strategic recommendation

Freeze `0.527`. Do not spend the next seven days on F1 weights, more DNX seeds, or post-merge tail tweaks: every live-parity effect measured here is below `0.001`, while Gold requires roughly `+0.013`.

Spend the seven days on one end-to-end **admit-then-rank** experiment: build a truth-blind, formula/adduct-calibrated union that includes one genuinely new candidate source, then listwise-rank the full union with stock 6P as the anchor. Evaluate against the live V66AG final list, with structure-disjoint routing and clustered confidence intervals. The panel’s PubChem-only Class-3 score of `0.95133` shows the size of the admission opportunity, but it is a development upper bound and must not be treated as transferable. Require at least `+0.005` full-pipeline MRR, no Class-1 harm, at most one Class-2 loss, and at least five new Class-3 R@25 truths before replacing the frozen baseline. This is the only route with enough measured headroom to make `0.540+` credible; further reranking of the same 25 candidates is no longer a serious Gold plan.