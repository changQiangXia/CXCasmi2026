**Final verdict: `P3 SafePlus`.**

The corrected 2×2 changes the decision because it shows the two effects are essentially independent:

- With cdx/R2 fixed, `L3B=ON` is worth **+0.0032 ALL** and **+0.0069 timsTOF**.
- With cdx/R2 fixed, `Novel-12=ON` is worth **+0.0231 ALL** and **0.0000 timsTOF**.
- Their interaction is approximately **−0.0001 ALL / 0.0000 timsTOF**.

Therefore:

\[
P3-B25 = +0.0199\ \text{ALL},\quad -0.0069\ \text{timsTOF}.
\]

This is the whole decision. `B25` is not getting a gain from suppressing Novel-12; it is trading a large, broad Novel gain for a smaller timsTOF-specific L3B gain. `cdx-fixes + R2-Swap` is shared by both finalists and cancels from the comparison.

The `S2 Low-C3` result also no longer supports the old attribution. Its `+0.0046` for B25 over P4Full decomposes approximately into:

- `+0.0034` from cdx-fixes + R2-Swap;
- `+0.0012` from Base-25/MAD-z changes.

Removing Novel-12 was not responsible for the `+0.0046`. Moreover, Low-C3 deliberately de-emphasizes the C3 region where Novel contributes its major gain; outside that favorable conditioning, B25 loses 31 TP there.

Under a simple transferable-effect sensitivity model, let \(q\) be the target score weight assigned to timsTOF. The observed effects imply:

\[
P3-B25 \approx 0.0273-0.0342q,
\]

with break-even at roughly **\(q=0.80\)**. The validation mix has \(q=288/1331=0.216\), where P3 wins by 0.0199. Across those two endpoints, P3’s worst regret is only about 0.0069 if the target is entirely timsTOF; B25’s worst regret is about 0.0273 if the target is non-timsTOF dominated. That is, P3 also looks better under expected regret unless you specifically believe the hidden metric is overwhelmingly timsTOF-like.

The genuine case for B25 is portfolio insurance: it would give one of five submissions Novel-12 off. That concern is real, but B25 does not remove correlated risk—it exchanges it:

- P3 leaves Novel implied in 5/5 slots.
- B25 reduces that to 4/5, but increases L3B exposure from 2/5 to 3/5 using a hardened variant that has **never received a live hidden score**.
- Novel-12 has zero harmful diffs on 288 visible timsTOF molecules and has survived the T2B live test without blowing up. Its live `+0.006` should be treated as compatibility evidence, not a clean causal estimate, but it makes a catastrophic Novel failure less credible than an L3B ExtLib-parity failure.
- For Novel harm alone to erase P3’s observed 0.0199 advantage at the validation mixture, it would need to cost roughly 0.092 score on the timsTOF subset—a very large reversal.

B25 is defensible only under a hard portfolio constraint such as “at least one submission must be Novel-off.” It is not the expected-score or expected-regret choice under the evidence you supplied. Among the two candidates, **`P3 SafePlus` wins**.

Incidentally, `CF_Both` dominates both candidates on the observed table: `0.6916 ALL / 0.7364 timsTOF`. If it is legally available for the slot, it should beat this forced choice outright.

The execution sandbox would not start, so I could not reopen the local artifacts; these calculations use the exact factorial figures you supplied.