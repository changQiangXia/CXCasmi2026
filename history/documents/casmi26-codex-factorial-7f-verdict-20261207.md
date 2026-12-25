**Final verdict: CONDITIONAL-GO for two constrained submissions; KILL the undifferentiated 7-factor launch.** The factorial execution is substantially complete, but only configured `F5` clears a strong global gate. `F2-DNX`, `F6`, and `F7a` are context-specific. `F2-D2` is diversity-only; `F1` and `F4` must not be used outside the measured `cb` guard; `F7b` remains quarantined.

Decision rule: GO requires positive, anti-leak-clean evidence, a confidence interval excluding zero, Holm-supported significance where available, positive coalition evidence, and no high-lib/R1 harm. Conditional means clean support exists but misses a strict gate or applies only to a named panel/arm. Seen-only evidence cannot establish leakage-safe efficacy.

### Factor scorecard

| Factor | Verdict | Exact audit basis |
|---|---|---|
| **F1** | **KILL globally** | `cb` effects are tiny and miss strict significance (`+0.00104`, p=.0521; `+0.00130`, p=.0589); `hard_weakrel` misses too (p=.0639); `np1500_locked` is negative (p=.0338); clean45 and blind-subset evidence is null. `enp231` is non-estimable because F1 is contaminated. Its only admissible role is inside the measured `cb` safety bundle. |
| **F2-D2** | **CONDITIONAL-GO: diversity arm only** | Strong in `cb`, `hard_weakrel`, and `np1500_weakrel`, but those panels are 98.3%, 99.2%, and 97.0% seen. Clean45 gives only `+0.00296` with CI `[0.00000,+0.00889]`; `enp231` Shapley is negative (`-0.00214`, p=.2737). It adds `+4.76` recall points but is decisively weaker than NX. Use only as Arm A diversity, never primary. |
| **F2-DNX** | **CONDITIONAL-GO** | Seen-panel caveat remains, but clean45 is positive (`+0.00454`, p=.0071); clean NP coalition gives `+0.04111 [+0.00963,+0.08259]`; `enp231` Shapley `+0.00551` misses strict p=.0883, while the guarded coalition delivers `+0.06547`, 15W/0L. Do not run it alone on `hard`; pair it with F5/F7a in the validated contexts. |
| **F3** | **CONDITIONAL-GO: context-specific only** | On `cb` it is positive and significant (`+0.00213`, p=.0025 D2; `+0.00187`, p=.0016 DNX) with no shown high-lib or R1 losses. It does not replicate: hard/np coefficients turn negative and clean45 misses significance. Its claimed F3×F5 antagonism is not Holm-significant in the supplied `enp` evidence. |
| **F4** | **CONDITIONAL-GO on `cb`; KILL elsewhere** | `cb` is strongly positive (p=.0017/.0007), but hard is negative (`-0.00059`, p=.0063 locked D2; `-0.00105`, p=.0126 weakrel D2) and NP is negative (p=.0030/.0250). F2×F4 is a major clean-panel antagonism. Retain only where its interaction is explicitly controlled; never port it globally. |
| **F5** | **GO, but only in Base-Preserving form** | Raw F5 is negative on `cb` (`-0.00742`, p=.0025) and must be rejected unconditionally. The BPR configuration changes `cb` to a safe, approximately neutral `+0.00026`, 0W/0L, while producing significant gains on hard, NP, clean45, and `enp231`. This is the only factor with broad, decision-grade positive evidence. |
| **F6** | **CONDITIONAL-GO** | Independent effects are small and often nonsignificant. It earns inclusion through the `F2+F5+F6` coalition: `+0.01668` versus `+0.01512` without it on NP weakrel, and additional net wins on multiple panels. Use only for `q_m < 0.50`; do not claim an established standalone effect. |
| **F7a** | **CONDITIONAL-GO: DNX weak-tail only** | `enp231` is positive (`+0.00220`, p=.0431 D2; `+0.00758`, p=.0013 DNX; aggressive `+0.00980`, p=.0010), with zero high-lib/R1 harm. NX-specific F2×F7a is significant (`+0.01407`, Holm p=.024). No evidence yet supports using it across all panels or with D2 as primary. |

`F7b` receives no GO/KILL yet: downloading `pc_ik14.npy` is not validation, and its 94,275,722-row universe is not interchangeable with the 105,875,489-row V66AG space. It remains outside the ranking factorial.

### Why DNX beat D2

- On `enp231`, D2 reaches `196/231` (84.85%) while DNX reaches `205/231` (88.74%): twenty additional plant NPs over baseline and nine over D2.
- The guarded DNX result is `+0.06547` with 15W/0L at safe betas and `+0.09742` with 26W/0L at aggressive betas.
- On clean45, D2's F2+F5 coalition is `+0.02852`, CI crossing zero, 29W/7L. DNX is `+0.04111`, CI entirely positive, 38W/5L.
- DNX is not merely a noisier copy: D2/DNX concordance fails on `enp231` (`rho=0.8951`). DNX supplies a distinct complement of tail hits that survives the clean and blind checks.
- The interaction evidence explains the advantage: DNX F2×F5 reaches `+0.02888`, Holm p=.006 in aggressive `enp`, and F2×F7a is significant. D2's corresponding interactions are null or adverse.
- This does **not** prove seed-level causal superiority: no direct paired DNX-minus-D2 test is supplied. It is nevertheless sufficient to make DNX the operational primary and D2 a diversity arm. `max_F2_OFF_diff=0.0` proves implementation integrity, not F2 efficacy.

### Interaction verdicts

- **F2×F5:** real and architecture-defining for DNX, especially clean NP (`+0.00827`, Holm p=.000) and aggressive `enp` (`+0.02888`, Holm p=.006). Do not generalize it to safe D2 `enp`.
- **F2×F7a:** real for DNX (`+0.01407`, Holm p=.024); absent for D2. This is the principal DNX-specific rescue mechanism.
- **F5×F6:** operationally favorable through the F2+F5+F6 coalition, but the supplied pairwise NP estimate is `+0.00113`, Holm p=.286. The digest does not establish a significant isolated F5×F6 synergy; retain F6 on coalition and `q_m` evidence.
- **F1×F4:** statistically real in NP weakrel (`+0.00137`, Holm p=.021 D2; `+0.00213`, Holm p=.000 DNX), but both factors fail portability. Treat it as a local guard, not permission to deploy either globally.
- **F2×F4:** strong antagonism (`-0.00235` and `-0.00355`, Holm p=.000). Never place F4 in the global F2 path.
- **F2×F3 and F3×F5:** adverse signs exist, particularly on clean/new distributions, but most Holm values in the digest do not establish significance. Enforce separation as an engineering rule.
- **F1×F2 in ranks 2–25:** avoid joint weak-tail activation; the observed tail conflict is enough to veto stacking even without a clean global effect.

### Tomorrow's two shots

**Shot 1 — Ultra-Safe Core, submit first**

- Preserve the current `0.527` score as the base and retain the pre-registered fitted F2 weights.
- `cb`: use the measured `F1+F2-DNX+F4+F5_BPR` guard bundle, which produced approximately `+0.00026`, 0W/0L. F1 and F4 are present solely as guards and receive no standalone interpretation.
- `hard_weakrel`: use `F2-DNX+F5_BPR`, not F2 alone.
- `np1500`: use `F2-DNX+F5_BPR`; keep F4 off.
- `enp231`: use `F2-DNX+F5_BPR`, with F1 forced off/NA.
- F5 configuration: high-or-missing keeps rank 1; normalize on the exact `0.527` score; apply standardized changes to ranks 2–25; mid `beta=1.00`, weak `beta=0.75`.
- Freeze rank 1, preserve every unchanged control path bit-for-bit, and re-check all eight F2-off panels for `max_F2_OFF_diff=0`.
- Expected effect is the safe DNX tier, approximately `+0.06547` on blind `enp`; F6/F7a remain disabled.

**Shot 2 — Gold-Ceiling Graft, submit second**

- `cb`: retain Shot 1's guarded bundle and BPR-F5; do not apply aggressive betas. Add F6 only under `q_m < 0.50`.
- `hard` and `np1500`: retain safe F5 betas; add F6 for `q_m < 0.50`, then F7a only to DNX weak-tail ranks 13–25 where `lib_max < 0.825`.
- `enp231`: enable the panel-specific aggressive arm `F2+F3+F4+F5+F6+F7a`, F1 off, with F5 betas `(0.50,0.25)`. This is the measured gold arm; F3/F4 are interaction members here only, never global additions.
- Rank-1 guard: keep rank 1 fixed whenever the upstream evidence is high-confidence. Veto any demotion where the `neural_cos` rank1-to-rank2 lead is at least `0.080`, covering the two known `cb` failure signatures at `0.085` and `0.106`.
- Require the guarded `cb` replay to remain 0W/0L before upload; reject the shot if any R1 inversion or V66AG conflict occurs.
- Add no D2-primary path and no F7b scores.

No submission today. Tomorrow, validate the generated files, submit Shot 1 first, and use Shot 2 only after the `cb` and F2-off replay checks pass.

### RTX 4080 investment

**Rank 1: `DreamsNX-v2` with additional identical-recipe seeds, then full-training only after preserving held-out score vectors.** NX is the only branch with superior anti-leak evidence on both `enp231` and clean45, and every high-value interaction belongs to NX. Add seeds without changing targets or audit definitions; use the final ten minutes to replay the locked F2/F5/F7a tables.

OOF Meta-Gate for F5 is rank 2: it could sharpen `cb` safety, but n=120 plus n=45/231 creates substantial threshold-overfitting risk. `S23-Fwd384-TimsNP` is rank 3: it addresses the earlier starvation problem, but a new model cannot clear the contamination and full-factor audit before tomorrow's submissions.