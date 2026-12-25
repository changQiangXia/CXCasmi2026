## Verdict

`APPROVED_FOR_SUBMISSION_1`

No candidate-specific blocker was found. The supplied evidence supports a controlled submission: the parent passed 11/11 sign-off, the candidate changes only Cell 33, Gate-G4 restores the prior `TOP_NEIGHBOURS=8` state, and the T4 smoke completes far below the runtime ceiling.

Approval covers Submission #1 only. It is not a performance guarantee.

## Risk Audit

| Area | Risk | Assessment |
|---|---|---|
| 8.5-hour timeout | Low | The T4 commit completed in 45.1 minutes, about 8.8% of 510 minutes, leaving roughly 11.3× headroom. Candidate generation took 418s versus the unchanged 900s timeout, with zero deadline skips. The residual uncertainty is run-to-run variation, not a credible timeout concern. |
| Zero-NIST and eligibility | Low | Internet remains disabled, the kernel is private/GPU-enabled, and the exact same 22 datasets as the approved parent are used. No dependency or data-source change accompanies the Cell-33 edit. Final prize adjudication remains host-side, but no new technical eligibility risk is visible. |
| Top-12 dilution | Medium-low | Expanded neighbors can introduce decoys and displace a correct candidate under noisy scoring. However, the smoke reports increased real analog coverage (`290 → 308` molecules), preserved candidate/rank invariants, and negligible runtime cost. Public 8→12 precedents support the change but do not prove hidden-test non-regression. This remains the principal score risk, which the live anchor is intended to measure. |
| Strategy/order | Sound | S20a isolates the Top-12 upstream base before S21 adds the two Fwd384 models. This produces a useful attribution anchor. S21 is nevertheless dependent on S20a, so a failed S20a result must gate S21 rather than being treated as independent. |

## Submission and Rollback Gate

Submit S20a as `1/2`, preserving the recorded metadata and artifact.

After its Public score is available, compare at the displayed score precision:

- **If `S20a < 0.526`:** Roll back S20a from incumbent status and retain `S12b` (`59377946`, `0.526`) as the selected best. Do not submit unchanged S21 v2 as `2/2`, because it embeds the failed Top-12 base and `KEEP1=True` may preserve that regression. Use the second slot only for an already-validated fallback or an S21 rebuilt/revalidated on `TOP_NEIGHBOURS=8`; otherwise stop at `1/2`.
- **If `S20a >= 0.526`:** Promote it as the new valid anchor and proceed with S21 v2 as Submission #2. Equality is not a rollback under the stated trigger.
- **After S21:** Of the newly scored candidates, select S21 if it exceeds S20a. If it underperforms S20a, retain S20a provided it is at least `0.526`; if neither clears the incumbent threshold, select `S12b` `59377946`.

This gate preserves the 0.526 fallback while using both authorized submissions only when the first result supports the dependent second candidate.