# CASMI 2026 Codex Round-4 Adversarial Audit (2026-12-06)

## Round-4 verdict



No slot for FIORA-v2 alone. No slot for proxy adducts. Do **not** submit `S17a` today; wait for `S16c2` and rerun FLARE under the exact production aggregation first. The Gold gap is not another generic fine-tune—it is candidate survival plus selective Rank-1 correction.



All quoted `p_gt0` values below are directional bootstrap probabilities `P(Δ>0)`, not conventional p-values.



## 1. Bet A `FIORA-timsTOF-v2`: do not spend a slot



The headline gains are against **Frozen FIORA-OS**, but the deployment-relevant comparator is **v1 Cold-Decoy Seed-42**. Against v1, the improvement disappears.



From [fold1_soup_selection.json](/root/autodl-tmp/enveda-casmi-2026/experiments/fiora-timstof-v2/fold1_soup_selection.json) and [oneshot_gate_report_s2_ep3_raw.json](/root/autodl-tmp/enveda-casmi-2026/experiments/fiora-timstof-v2/oneshot_gate_report_s2_ep3_raw.json):



- `S2_ep3_raw` vs v1: combined Fold-1 `-0.00052`, CI `[-0.01035,+0.00923]`, `P(Δ>0)=0.4685`.

- Untouched combined Fold-0: `-0.00212`, CI `[-0.00957,+0.00523]`, `P(Δ>0)=0.2944`.

- NP250 RealPop: `-0.00038`.

- NP250 PureMS2: `-0.00135`.

- NP250 TruthPop0: `+0.00050`, `P(Δ>0)=0.9906`, but only `+0.0001` for the v1+v2 ensemble.

- VT0: ALL `+0.00028`, True Class-3 `+0.00051`, Class-2 `-0.00002`, valid-CE `-0.00319`.

- NP250 v1/v2 row correlation is `0.9934`.

- v2 improves entropy/KL and stepped timsTOF calibration, but not the ranking objective that determines LB.



There is also a selection-hygiene issue: the same Fold-1 table gives v1 `M_fold1=0.79471`, composite `0.81824`; `S2_ep3_raw` has `0.79419` and `0.81672`. The “winner” was therefore not selected by the primary aggregate MRR/composite. Its rationale is calibration/KL improvement, not demonstrated ranking lift. There is one seed only; no independent second seed exists.



Direct answer on saturation: **the current FIORA fine-tuning line is locally capacity-saturated for timsTOF ranking.** The architecture is not globally proven incapable, but another epoch, soup, or same-architecture seed has negligible expected LB value. Breaking that plateau requires a different objective/data source, such as a negative-mode specialist or genuinely independent channel—not this checkpoint.



Verdict: **REJECT v1→v2 for submission.** Keep v2 as a standalone challenger artifact.



## 2. MAGMa, NL-SMARTS, Transductive Net, and proxy adducts: keep all off



The kill-gate evidence is unambiguous:



| Check | Best Result | Verdict |

|---|---:|---|

| MAGMa d3 P+H, Full 7-family | `+0.000595` MRR, 2 wins/0 losses, `P(Δ>0)=0.87` | Below any useful gate |

| MAGMa d3 P+H, Base 5-family | `-0.005` | Fails |

| MAGMa d2 P+H | `-0.000091` | Fails |

| NL-SMARTS Full 7-family | `-0.000231` | Fails |

| Transductive Net, `tau=.55` | `-0.00125` on P_2K_f1 | Fails |

| Transductive Net, `tau=.65` | `-0.00250` on P_2K_f1 | Fails |



Sources: [magma_nl_fold1_bench.json](/root/autodl-tmp/enveda-casmi-2026/experiments/magma_nl_fold1_bench.json) and [transductive_net_fold1_bench.json](/root/autodl-tmp/enveda-casmi-2026/experiments/transductive_net_fold1_bench.json).



The proxy-adduct mechanism genuinely rescues FIORA coverage and standalone scores, but the final ensemble rejects it:



- `tier2_0to1_only`, P_2K affected subset: FIORA standalone `+0.19478`, but equal-z ensemble `-0.02585`, 0 wins/2 losses.

- `tier2_dual`, P_2K: FIORA `+0.21739`, ensemble `-0.02585`.

- `tier2_dual_nh4`, P_2K: FIORA `+0.22260`, ensemble `-0.02535`.

- Full-panel ensemble effects: `-0.00181`, `-0.00181`, and `-0.00177`.

- P_HARD: NH4 addition produced ensemble `-0.00065` on the five affected molecules.



See [proxy_adducts_fold1_bench.json](/root/autodl-tmp/enveda-casmi-2026/experiments/proxy_adducts_fold1_bench.json). High proxy synthetic-spectrum AUC does not guarantee calibrated candidate-level value. Per-molecule z-normalization amplifies this new signal even when its absolute scale and error structure differ from FIORA-OS.



Verdict: **proxy adducts OFF for current submissions.** A defensible offline-only S16b variant would preserve native FIORA scores for ranks 1–25 and allow proxy rescue only when moving a rank 26–100 candidate into the tail of the top 25 under strong Dual-FIORA agreement. Even then, require positive full-ensemble MRR and R@25, not standalone FIORA gain.



## 3. `S17a`: strong FLARE signal, but not submission-ready



### Leakage and benchmarking audit



The strict OOF logic is sound at the query-identity level:



- `wave5_165m + wave6_extra_real` has `282,951` unique scorer keys and zero conflicting scaffold-fold assignments.

- VT0: all `281` truths present in Top-100 map to a held-out fold; no fallback fold-0 assignments occurred.

- NP250: all `216` truths map similarly.

- Each query is scored only by the checkpoint excluding its complete Murcko-scaffold fold.



But there are material caveats:



- VT0 has only `281/350` truths in Top-100; `69/350 = 19.7%` remain zero MRR regardless of reranking.

- Only `25/350` VT0 molecules have valid CE. FLARE still scores the other 325 with `ce_valid=0`, so S17a would expand beyond the CE-conditioned S16a behavior. Strict no-CE result remains positive, but this stratum-boundary change must be intentional.

- Candidate overlap with FLARE training is `2.49%` of VT0 decoy rows (`1.335%` unique) and `3.16%` of NP250 rows. Within-molecule FLARE-v2 percentile for seen decoys was `0.5625` versus `0.4704` unseen on VT0. This confirms decoy-seen optimism.

- It is not fatal: at `w_fl=0.35`, strict VT0 improvements were `+0.01601` on molecules without seen decoys and `+0.00885` on molecules with seen decoys. Both positive, so there is genuine signal, but the pooled `+0.01243` cannot be assumed unbiased.

- The checkpoint has no stored `max_peaks_enc`. Training instantiated FLARE-v2 with 80 peaks in [train_rawpeak_flare_v2.py](/root/autodl-tmp/enveda-casmi-2026/src/train_rawpeak_flare_v2.py:238), while the benchmark reconstructs it with 120 in [bench_flare_oof_np250_vt0.py](/root/autodl-tmp/enveda-casmi-2026/scripts/bench_flare_oof_np250_vt0.py:189). This may generalize, but “v2(120p)” is an inference choice, not a checkpoint property. It needs A/B testing before promotion.



### Exact strict-OOF effect



At the balanced `w_fl=0.35`, using the exact S16a formula:



| Slice | N | MRR Δ | 95% CI | Wins/Losses | R@1 change |

|---|---:|---:|---|---:|---:|

| ALL_350 | 350 | `+0.01243` | `[+0.00363,+0.02212]` | 62/47 | 6 gain, 1 loss |

| TRUE_CLASS3 | 200 | `+0.00879` | `[-0.00354,+0.02287]` | 39/39 | 4 gain, 1 loss |

| CLASS2 | 150 | `+0.01729` | `[+0.00621,+0.03133]` | 23/8 | 2 gain, 0 loss |

| Valid-CE-25 | 25 | `+0.01790` | crosses zero | 2/3 | 1 gain |

| No-CE-325 | 325 | `+0.01201` | — | 60/44 | 5 gain, 1 loss |



The gain is real, but the protected/private-critical True Class-3 confidence interval crosses zero. At `w_fl=0.70`, True Class-3 gain collapses to `+0.00163`; the tempting ALL_350 `+0.0153` at `w=0.70` is not robust. Use `0.35` if this is tested at all.



### Production-aggregation mismatch



S12b/S15c production does not use the query’s single OOF checkpoint. It averages all five FLARE fold models through [wave6_runtime.py](/root/autodl-tmp/enveda-casmi-2026/src/wave6_runtime.py:145). A read-only production-function replay on VT0, which is diagnostic rather than leakage-free, attenuated the gain sharply:



- ALL_350: `+0.00374`

- True Class-3: `+0.00105`

- Class2: `+0.00733`

- Valid-CE-25: `+0.00181`



That is only 30–42% of the strict-OOF point estimates on the two important slices. The direction survives, but the magnitude does not transfer cleanly.



### `VT_RULE` interaction



S16a correctly updates `d2["sn"]` while preserving the raw `d2["s"]` multiset in [wave9_vt_dual_fiora.py](/root/autodl-tmp/enveda-casmi-2026/src/wave9_vt_dual_fiora.py:275). `vt_core.merge` reads `d["s"]` for its insertion thresholds, while candidate field order determines challenger priority. FLARE must be added to `base_rank_sc` **before** the aligned-field reorder, while `s` remains untouched. Applying FLARE before `_vt_agree`, or rebuilding the merge from the wrong record, would invalid compact the calibrated `c1=1.5`, `fill=[3,8]` behavior.



### Required pre-submit gates for a future S17a



1. **Dependency gate:** wait for `S16c2`. If `S16c2 < 0.526`, do not build S17a on it. If positive, preserve its exact submission and receipt hashes as the control.

2. **No-op gate:** `w_fl=0` must reproduce the S16c2 `submission.csv`, `vt_lists.json`, and per-molecule state bit-for-bit.

3. **Invariant gate:** only VT-active molecules may change; candidate sets and `d["s"]` multisets remain identical; `n_errors=0`; no `skipped_time_budget`.

4. **Exact replay gate:** run the actual S17a wrapper from the exact S16c2 state, not a simplified benchmark. Replay both query-specific strict OOF and production five-fold aggregation.

5. **Architecture gate:** compare 80-peak and 120-peak inference. Promote only if 120 is non-inferior across ALL, True Class-3, Class2, and no-CE.

6. **Statistical gate:** use scaffold-fold bootstrap and leave-one-fold-out. Require positive ALL and True-Class3 point estimates in every fold, positive bootstrap lower bound on ALL, and net positive Rank-1 events. The present True-Class3 CI does not pass a strict lower-bound gate.

7. **Distribution gate:** report CE-covered/no-CE and seen-decoy/no-seen-decoy separately. Current results are positive in all four, but pooled gain overstates the transfer magnitude.

8. **Weight gate:** predeclare `w_fl=0.35`; reject weight optimization on VT0 after the result has already been observed. Do not use `0.70`.

9. **Runtime gate:** full hook comfortably inside T4 budget and fail-closed with original hash. The local five-fold replay took `46.4s` on an RTX 4080; the entire requested benchmark artifact took `71.9s`, not 35 seconds.



There is currently **no S17a notebook, script, staging receipt, or remote output** in the workspace. It is a proposal, not a shippable artifact.



Verdict: **WAIT for S15c/S16a/S16b/S16c2 LB scores, especially S16c2.** Do not spend one of two remaining slots on an unproven production-protocol variant whose protected Class-3 CI crosses zero.



## 4. Where the real Gold gap lives



### What the current baseline actually contains



The premise “the entire pipeline still uses only one frozen public FPNet” is false.



The 0.517 reproduction uses:



- Main engine: `fpnet_full1.pt`, a 10,226-bit, d=512, 8-layer, 49.69M-parameter FPNet, scored as `fingerprint · predicted-logit` in [fpnet.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v3-models/code/casmi/fpnet.py:75).

- PubChem channel: A+B+fold-safe FPNet ensemble, with `fold0` weighted as `0.5` of one A/B model in [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:610).

- Distinct A, B, fold-safe, and full1 SHA-256 hashes; A is duplicated under the v3/v4b paths, but B, fold0, and full1 are different checkpoints.

- Two additional 6,930-bit self-trained FPNet checkpoints in `casmi26-simulated-ranker-rows`: per-spectrum and merged-spectrum views.

- Main neural scorer: `0.5*z(public sanpier v1) + 0.5*z(primary v80)`.

- VT channel additionally uses `casmi26-scorer-v2-model`, `x1full`, and the primary v80 scorer with distinct weights.



The public v1/v80 models are 2,048-bit Morgan predictors with contrastive retrieval plus a BCE auxiliary loss; see [model.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/sanpier-casmi-spectrum-model-v1/casmi_spectrum_model_v1/model.py:4) and [train.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/sanpier-casmi-spectrum-model-v1/casmi_spectrum_model_v1/train.py:16). Their 0.484/0.660 diagnostics use random molecular holdout, not scaffold OOF.



Important scientific correction: FPNet is not documented as a BCE model. Its evidence is **explicit 10,226-bit targets plus mass-window contrastive ranking against hard negatives**. The `f.z` score is a “Bayesian LLR up to a constant” only under calibrated log-odds; these weights are not Platt-calibrated. The main reason FPNet dominates is more likely hard-negative candidate discrimination in an explicit high-dimensional fingerprint space, not BCE alone.



### Why FPNet crushes FIORA and FLARE on NP250



On [np250_pubchem_top100_scores.parquet](/root/autodl-tmp/enveda-casmi-2026/experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet):



| Model | MRR@25 | R@1 | R@4 |

|---|---:|---:|---:|

| FPNet | `0.41478` | `0.2684` | `0.5714` |

| FIORA-timsTOF stepped | `0.20426` | `0.1039` | `0.2727` |

| FLARE-v2 | `0.07547` | `0.0087` | `0.0779` |



On the 219 zero-overlap FIORA/FLARE molecules, FPNet remains `0.40951`. On P_HARD_f1, FPNet is `0.7932` versus FIORA `0.6896` and FLARE-v2 `0.7271` in [magma_nl_fold1_bench.json](/root/autodl-tmp/enveda-casmi-2026/experiments/magma_nl_fold1_bench.json).



The panel documentation also warns that its absolute values are optimistic because these molecules are in the training file, while a never-seen fingerprint model reached only 42% Top-1 versus 89% when trained on the panel; see [results_fingerprint_seen_unseen.json](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark/results_fingerprint_seen_unseen.json). The fold-safe A+B result is much more credible than `full1`, but still not a hidden-test estimate.



### The actual Gold arithmetic



At Gold `0.547` from `0.526`, the gap is `0.021`. With about 400 scored molecules, that is approximately:



- `8.4` missing→Rank-1 rescues, or

- `16.8` Rank-2→Rank-1 flips, or a net blend.



NP250 has roughly 93.5% truth coverage in Top-100 but only `39.6%` R@25 after the full pipeline. The principal gap is therefore **isomer ordering**, not Top-100 retrieval. VT0 adds a separate `19.7%` Top-100 coverage hole. S17a’s strict `+0.01243` over the whole VT0 panel is promising, but it is below the full Gold gap and will be diluted by the hidden VT-active fraction.



### Ranked 72-hour bets



| Rank | Bet | Expected net LB contribution | Decision logic |

|---:|---|---:|---|

| **1** | **B4: candidate-survival audit + existing FPNet model-bank residual + one cross-fitted Rank-1 challenger** | `+0.004–0.010` | Largest metric headroom, cheapest GPU, directly targets 35% missing and wrong R1. Test whether A/B/fold0/full1 plus the two 6,930-bit self-trained models add anything not already in the ranker. |

| **2** | **B1: multi-backbone multi-FP predictor, but only as a one-fold complementarity pilot first** | `+0.003–0.008 if integrated` | Can help, but the pipeline already has six FPNet checkpoints and three self-trained scorer families. A fifth 10k-bit retrain is not automatically novel. |

| **3** | **B3-Socket4: weak-stratum `AN2 ∪ VT` pre-truncation candidate union** | `+0.001–0.005` | Addresses genuine coverage, but no implementation/benchmark exists in the workspace. It only counts if it adds new metric-IK14 candidates and clears insertion precision. |

| **4** | **B3-MIST and B2-HardIso FLARE** | `≈0 to +0.002` | Both are already effectively falsified as major Gold bets. |



**B1 details.** A 5-fold 49M-parameter model over 2.54M spectra is not a safe blind 72-hour run. First use the existing full PubChem windows in NP250 as a fixed candidate universe. Train one fold or a compact multi-head model and require:



- at least `+1.5 pp` R@100 or R@25 from genuinely new candidates,

- at least `+0.005` incremental MRR after reranking,

- Pearson/Spearman correlation below roughly `0.95` with existing FPNet scores,

- positive same-formula hard-isomer and negative-mode results,

- bit-space compatibility: either predict the existing 10,226-bit target or build new fingerprints for every candidate universe before claiming retrieval rescue.



Use listwise hard-negative contrastive loss plus BCE. BCE alone is likely to calibrate average bit prevalence without solving the same-mass discrimination problem.



**B2 is already done.** [eval_v3_frozen_cross_5fold.json](/root/autodl-tmp/enveda-casmi-2026/experiments/hardiso-timstof500-v2/eval_v3_frozen_cross_5fold.json) shows HardIso `0.68560→0.68975` versus v2-120, only `+0.00414`, CI crossing zero. Four of five fine-tunes selected the unchanged epoch-0 baseline. Safe-residual marginal gain over v2-120 was `+0.000295`. On real Cohort B, v3 fell from `0.67682` to `0.66149`, a `-0.01533` regression. Another hard-isomer round is low EV.



**B3-MIST is orthogonal but weak.** On [phard_mist_preds.parquet](/root/autodl-tmp/enveda-casmi-2026/experiments/pretrained-wheels-bench/phard_mist_preds.parquet), it covers only 86.8% of molecules, supports positive `[M+H]+/[M+Na]+` only, and has zero negative-only coverage. Full P_HARD standalone is around `0.219`; Fold-1 is `0.233`. Its low correlation to GL/FIORA (`0.291/0.228`) justifies using it only as a low-weight positive-mode confirmation at ranks 2–5. Also, the current local artifact is pinned to Zenodo record `11580401`, not the cited `23303289`; a new-record claim requires fresh hash, source, and inference evidence.



**Socket 4** remains speculative. It must demonstrate at least six net positive insertions per 200 weak molecules, insertion precision above 25%, agreement from both FIORA seeds, and preservation of Rank 1. If it merely reorders candidates already in the current lists, it does not address the coverage bottleneck.



The most overlooked issue in `S12b..S16c2` is therefore not missing model capacity. It is the continued use of hard-coded displacement/gating rules instead of a cross-fitted challenger operating on source-blind margins, and the absence of a definitive molecule-level candidate-survival audit across all spectra and adducts.



No submission should be spent on FIORA-v2, proxy adducts, or `S17a` before the pending `S16c2` score arrives.
