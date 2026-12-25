## Decision: submit **B25 R2** to Slot 5

B25 R2 is the stronger expected-value choice. P3 SafePlus is the more conservative minimax hedge, but its regret advantage applies mainly to a severe, frequent L3B backfire. The evidence instead indicates that Novel-12 is the more dangerous asymmetry on hidden `timsTOF`, and B25 is the only enhanced Wave-2 submission that removes it.

### The case for P3 SafePlus

It is genuinely strong:

- It creates a strong, hardened submission with **L3B completely disabled**.
- The visible selftest fired L3B on 1/12 molecules. That is meaningful warning that L3B is active on live data, even though the sample is tiny.
- L3B is applied even where the target P0 data provide little evidence that it helps.
- If L3B causes a severe regression, P3 preserves the strongest no-L3B alternative, whereas Slot 3 and Slot 4 both carry the old, unhardened L3B implementation.
- It wins 5 of the 8 stress regimes and has the better minimax profile.

There is an important qualification: the portfolio does **not** contain zero Wave-2 submissions without L3B. Sub 1 and Sub 2 are both L3B-off. They are substantially weaker, but they are fallback options if public scores expose an L3B regression.

### The case for B25 R2

The decisive points favor B25:

1. **The target evidence explicitly favors it.** On `CLEAN_F0 timsTOF`, B25 beats P3 by **+0.0069**, mostly through `T_C2` (+0.0160). P3’s large `ALL` advantage comes from public BioNP C3 molecules that are not being recalled on `timsTOF`: 0/56 for `timsTOF` C3 versus 99/183 for non-tims C3. That C3 advantage is largely irrelevant to the hidden target.

2. **The direct comparison isolates the right tradeoff.** P3 and B25 share every hardening and R2-Swap change. Their difference is almost entirely:

   \[
   \text{B25 advantage} = \text{avoiding Novel-12 harm} - \text{retaining L3B harm}.
   \]

   B25 still wins on target strata. Thus, on the observed `timsTOF` data, the net cost of allowing Novel-12 to bypass `ICE+GL` is larger than the net cost of hardened L3B.

3. **Novel-12 has the more dangerous failure mode.** Novel-12 can override the `ICE+GL` protection because `b_ig[nov]=NaN`. If BioNP decoys poison ordinary C1/C2 candidates, that can affect many molecules, not just the rare C3 opportunity. L3B is restricted to same-mass/high-likelihood overrides and its hardened version is noncompensatory by design.

4. **The coverage is asymmetric across the portfolio.** If Novel-12 causes a hidden regression, every locked Wave-2 submission—Sub 1, Sub 2, P4 Full, P2 TightFull, and P3—is exposed. B25 would be the **only** enhanced no-Novel submission. By contrast, Sub 1 and Sub 2 already offer no-L3B coverage, albeit at a lower performance level.

5. **B25 is also the safer incremental modification of P4.** On `timsTOF`, B25 and P4 Full differ on only 2/288 molecules, with B25 winning both and scoring **+0.0012**. P3 differs from P4 on 6/288 and loses net **−0.0058**. B25’s extra hardening and R2 changes are mostly no-ops on target rather than destabilizing changes.

The per-molecule evidence is small enough that it should not be overinterpreted. The 1/12 visible L3B firing also means L3B risk is real; this is not a case where L3B can simply be dismissed. But the target-specific expected performance and the unique no-Novel complement still favor B25.

## Probability-weighted regret

Using the supplied stress matrix and target-specific weights: 75% ordinary low-C3 `timsTOF`, 5% meaningful BioNP-C3 opportunity, 10% L3B backfire, 9% Novel-12 poison, and 1% both hurting:

| Scenario | Weight | P3 gain over Base4 | B25 gain over Base4 |
|---|---:|---:|---:|
| Ordinary low-C3 target | 75% | +0.0012 | +0.0046 |
| BioNP C3 opportunity | 5% | +0.0009 | 0 |
| L3B backfire | 10% | +0.0050 | 0 |
| Novel-12 poison | 9% | +0.0011 | +0.0062 |
| Both hurt | 1% | +0.0051 | +0.0042 |
| **Expected incremental gain** | | **+0.00160** | **+0.00405** |

Resulting expected regret:

- **Choosing B25:** approximately **0.00055**, occurring when L3B or C3-recall scenarios dominate.
- **Choosing P3:** approximately **0.00301**, mainly from the ordinary low-C3 target and Novel-12-poison scenarios.

So the probability-weighted regret is roughly **five times smaller with B25**. B25’s expected advantage is about **+0.00245**.

Sensitivity matters:

- If L3B harm is an ordinary ~0.005 regression, it must occur in roughly **39% or more** of hidden outcomes to make P3 preferable.
- If L3B harm is a severe 0.020 regression, the break-even can fall closer to **20%**.
- The visible trigger rate is 8.3%, with an extremely wide confidence interval. That is enough to respect the tail risk, but not enough to overturn B25’s ordinary-target advantage and Novel coverage.

P3 has the better worst-case guarantee. B25 has the clearly better probability-weighted result. I would accept that modest tail-risk exposure and submit **B25 R2**.

## Exact Private-LB pair after all scores arrive

Assume Slot 5 ID is **S5 = B25 R2**. I would select:

| Observed outcome tomorrow | Exact two private submissions |
|---|---|
| **Expected/modal outcome:** B25 scores at or near the top; P4/P2 healthy; no L3B disaster | **S5 B25 R2 + Slot 3 P4 Full** (`59871114`). Replace Slot 3 with Slot 4 P2 (`59871117`) if Slot 4 beats Slot 3 in public LB, since P2 can diversify the threshold regime. |
| **Novel-12 poison manifests:** B25 stays strong while all Novel-12 submissions fall | **S5 B25 R2 + highest-scoring Novel-12 submission among P4, P2, and Sub 2.** Do not select the 0.532 anchor merely to avoid Novel-12; the best penalized Wave submission will remain far above it. |
| **L3B backfire manifests:** P4, P2, and B25 all fall relative to Sub 1/Sub 2 | **Sub 1 + Sub 2** (`59862645` + `59864509`), the two no-L3B submissions. |
| **Both hazards manifest moderately** | **S5 B25 R2 + highest-scoring of Sub 1/Sub 2.** This pairs a no-Novel model with a no-L3B model. |
| **B25 unexpectedly fails while Novel-12 works:** B25 scores well below P4/P2 | Top two public scorers among **P4, P2, and Sub 2**; normally **P4 + P2**. |
| **Catastrophic collapse:** fewer than two Wave submissions beat the 0.532 anchor | **0.532 anchor + highest-scoring Wave submission.** |

For the ordinary expected outcome, my firm modal choice is:

**Slot 5 — B25 R2, plus Slot 3 — P4 Full (`59871114`).**