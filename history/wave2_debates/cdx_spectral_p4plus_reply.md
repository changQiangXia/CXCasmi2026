**Bottom line:** Drop M5b and M6. Restricting `argmax` to Base-25 is a defensible bug fix; the `lm >= 0.80` override on top of it is not clean enough to call validated. P4+ is three changes bundled into one artifact—argmax repair, high-`lm` override, and post-hoc `jn4/ig` gates—so it should not be promoted as one rule.

**Point 1 — M5b: drop**

- On timsTOF non-mirror data, M5b has AP `0.3396` and zero `TP@70/80/90`; M4 and M6 actually find high-confidence tims hits.
- The apparent `16/0` shrinks after conditioning on P4 to `4/0`, with only one timsTOF hit. That is a residual selected from the same CLEAN_F0 results used to tune P4, not independent confirmation.
- `ik14`/`query_lib` masking does not remove structurally identical entries under alternate identifiers, stereochemical duplicates, derivatives sharing the same fragments, or mismatched library annotations.
- The 2.9 GB scan adds runtime, memory, shard-order, and library-version parity risks for a tiny conditional gain.
- Verdict: **do not ship**. Its overlap with P4 is not strong enough to justify a new production path.

**Point 2 — M6: drop**

- Six incremental rows became four after inspecting an apparent `0.80` threshold. “4/4 above 0.80” is post-selection, not a held-out precision estimate.
- Neutral-mass modified cosine is intrinsically permissive: common neutral losses and scaffold fragments can align unrelated natural products. High scores require an explicit, chemically compatible adduct pair; “any cross-adduct” is not identification evidence.
- The test adduct census makes the broader problem worse: `[M+H]+`, `[M-H]-`, formate, Na, NH4, K, and Cl require seven-plus transition hypotheses, most of which have essentially no independent validation here.
- Verdict: **not tonight**. A worthwhile future version would implement only predeclared adduct transitions, require strong direct spectral agreement plus adduct consistency, and validate on held-out source/library families.

**Point 3 — Base-25 argmax versus P4+**

These should be separated.

`argmax(:nb)` is the defensible change. If deployed logic is intended to rank members of Base-25, taking `nanargmax` over a concatenated 37-candidate vector lets Novel-12 entries change which Base-25 candidate wins. That is a candidate-universe bug. Freeze candidate IDs before restricting, use masked sentinels instead of raw `nanargmax`, define deterministic tie-breaking, and preserve the same universe for candidate choice and `b_ig` comparisons.

But it still has a policy consequence: if Novel-12 can legitimately win, always choosing a Base-25 member shadows that decision. P4+ cannot simultaneously depend on Novel-12 elsewhere and exclude it from the decisive argmax. Pick one deployed universe.

`P4+` as a whole is **not genuinely clean**:

- `lm >= 0.80` says the query has a plausible library match. It does not establish which of several isomers, stereoisomers, adducts, or related scaffolds is the candidate. The `lm=1.000` NEU is the decisive counterexample.
- PCY and YDN show why high M1/M2 scores still coexist with a wrong Base-R1: multiple candidates can inherit high similarity through the same library spectrum, shared fragments, related analogues, adduct ambiguity, or stereochemical blindness. Base-R1 can be right for reasons cosine does not capture—candidate prior, integrated evidence, mode/class behavior. Replacing it with an internal spectral ranking discards that evidence.
- Six of the nine TP flips have `M5b_eqR1=True`, including PCY, VMDU, and YDN. The independent multi-CE spectral method still favors the old rank-one decision in those cases. CLEAN_F0 labels favor the flips, but that is precisely where label-selected model gains deserve suspicion.
- `jn4 >= 0.50` and `ig_d < -0.25` were chosen after conditioning on P4 residuals and examining the same 12 flips. The 15-point sensitivity sweep is correlated repetition on the same evaluation set, not independent validation. The relaxed `ig_d < +0.30` producing the same headline gain also shows the gate lacks a robust mechanistic boundary.
- `ig0` must be audited for label leakage: confirm it is fit strictly outside each molecule fold, does not use candidate class labels to construct training statistics, and is recalculated without using the current molecule’s query spectrum or library entry.
- Nine validation TP flips with zero observed FP do not provide tight protection. Even with independent flips, zero failures in nine gives a one-sided 95% upper bound around 28% for the hidden failure rate; shifted timsTOF/library coverage can be much worse.
- Murcko folds establish structural novelty, not acquisition novelty. They do not protect against selecting rules from one instrument, one library family, one acquisition campaign, or one adduct-conditioned score regime.

The two-step rule should be preregistered outside CLEAN_F0 with an absolute score margin over the old rank-one candidate and over the second-best candidate. “New candidate beats old rank-one by 0.25” is insufficient when both are close to other candidates in a denser hidden slate.

**ExtLib is a major parity concern.** Yes, it could behave differently. A `0.524` versus deployed `0.532` base difference proves these are not interchangeable pipelines. ExtLib can change candidate membership, ordering, score gaps, tie behavior, library annotations, adduct records, and which rows pass `lm >= 0.80`. It can also change the meaning of `nb`, `b_ig[0]`, and `j`. Thresholds learned on `p0_top25_slates` cannot be transplanted to Cell 40 logic. Recompute every flip on one frozen artifact exported from the deployed pipeline and verify candidate IDs and score vectors, not just headline metrics.

**Round 2 recommendation**

1. **C — `P3 SafePlus` + a newly frozen `P4-B25fix`.** Take B25 Full, apply the Base-25 argmax correction with stable NaN/tie handling, and omit the `lm >= 0.80` `L1_ig0` override. This preserves the empirically useful P4 structure while isolating the only conceptually justified correction.
2. **B — `P3 SafePlus` + `B25 Full`.** Use this if the corrected B25 artifact cannot be parity-checked before the window. It avoids adding a new high-confidence override.
3. **A — `P3 SafePlus` + full `P4+`.** Lowest-priority option. It bundles a valid implementation fix with an unvalidated override selected from residuals. Only consider it if deployed-artifact parity passes and public P4/P2 results independently point toward the override regime.

P4+ should be treated as an exploratory hypothesis artifact, not the clean control.