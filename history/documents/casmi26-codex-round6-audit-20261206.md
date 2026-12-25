# CASMI 2026 Codex Round-6 Adversarial Audit & DreamsNX Co-Design (2026-12-06)


## Verdict



Train **one** DreamsNX adapter, but not as an end-to-end replacement for D2 and not with the current NX loss package unchanged.



The proven asset is **D2 + FIORA**. DreamsNX is a plausible **+0.005–0.015 domain-diversity residual**, not yet a Gold-zone edge. The existing five-domain result does not support “wins all five”: NX fusion improves `Prod+1D2` by only **+0.0059 molecule-weighted MRR**, and the effect is `np −0.0221`, `nplib +0.0084`, `syn +0.0170`, `plusk +0.0337`, `twin +0.0359`. DreamsNX must beat that existing control, not bare Prod. See [strict report](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/strict_5domain_and_long_report.json) and [NP250 report](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/np250_d2_nx_fullwindow_report.json).



Do not replace D2, D1, or V1FE immediately. Add DreamsNX as a gated continuous residual after the proven D2/D1/FIORA stack. The rank-only NX path is especially dangerous: it directly replaces the base margin with `z(-rank)` in [nx_rerank.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/nx/nx_rerank.py:117), which explains its RealPop collapse.



## 1. DreamsNX architecture and training



Use **D2 initialization, frozen first**. Starting from DreaMS SSL again is lower EV and loses the 44k-step fingerprint adaptation. D2 exposes exactly the useful 2048-d pooled representation: precursor state concatenated with peak mean in [dreams_model.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/dreams_model.py:562).



Recommended architecture:



- Spectrum branch: `LayerNorm(2048) -> Linear(1024) -> GELU -> Dropout(0.1) -> Linear(512) -> L2 normalize`.

- Molecule tower: `Linear(10226,1024) -> GELU`, then two pre-LN residual blocks over 1024, then `Linear(1024,512) -> L2 normalize`.

- Dropout `0.1`; no BatchNorm.

- Global scoring remains pure candidate-bit matrix work. **Do not add live RDKit descriptors or element-count features to the 710k pool path.** Precompute `M_pool ∈ R[710701,512]` once in FP16: about 0.73 GB. Query scoring is then a dot product. For PubChem, apply DreamsNX only to the existing Top-100/Top-1000 shortlist, never all 5,000+ rows.

- Use optional element-count or formula conditioning only in a later pairwise top-candidate reranker.



D2-init risks are real:



1. Unfreezing the backbone risks catastrophic loss of D2’s np advantage.

2. Infusing D2 f.z semantics may make DreamsNX redundant; current D2/NX within-window correlation is already around `0.72`, and above `0.90` the model adds little diversity.

3. Exact-formula hard negatives are often near-identical spectra, creating noisy labels and representation collapse.

4. Training only hard training formulas can overfit source chemistry and damage RealPop.



Mitigation: keep the original D2 checkpoint immutable and separately scored. Train a detached adapter first. Keep D1 as its own member. Do not jointly optimize D2 f.z, DreamsNX, and D1 into one entangled checkpoint.



Exact recipe:



| Setting | Value |

|---|---|

| Init | `dreamsfp_d2.pt`, EMA weights, 100 peaks |

| Stage 1 | 5,000 steps, entire D2 backbone frozen in eval mode |

| Stage 2, optional | 15,000 steps, unfreeze only top 2 transformer layers at `5e-6` |

| Batch | 128 spectra, gradient accumulation 2 if needed |

| Hard candidates | Positive + 63 negatives: target 32 exact-formula, 31 other-formula within ±10 ppm |

| In-batch negatives | All 128 entries, masking identical official scorer keys and tautomer keys |

| Curriculum | Same-formula share ramps `0.25 -> 0.50` over first 3,000 steps |

| LR | spectrum adapter `3e-4`, tower `3e-4`; cosine to `0.05`; warmup 500 |

| Optimizer | AdamW, betas `(0.9,0.98)`, tower/adapter WD `0.02`, clip `1.0` |

| Precision | BF16 autocast; cosine, NCE logits, normalization in FP32 |

| EMA | `0.999` |

| Merge augmentation | `merge_p=0.5`, maximum 8 spectra per polarity group |

| Sampling | Structure-balanced; 50/50 positive/negative polarity; cap any one source at 50% |

| Loss | `1.0 * hard_InfoNCE + 0.25 * in_batch_InfoNCE + 0.05 * element_SmoothL1` |



Do **not** carry the existing `l_rank + l_bce` into the frozen first run. The current NX trainer jointly updates FPNet f.z, bit BCE, and ranking in [nx_train.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/nx/nx_train.py:224); that is appropriate for a fresh FPNet, not for preserving D2. If Stage 2 unfreezes layers, add only `0.10 * BCE + 0.25 * rank` as anti-drift regularizers.



Negative hygiene is non-negotiable:



- Exclude every D2-holdout key from positives, negatives, augmentation sources, and candidate decoys.

- One representative per official scorer key/tautomer key.

- Exclude dimer/multimer adducts from contrastive training.

- If a formula lacks 32 clean negatives, skip it rather than substituting held-out or duplicate structures.

- Use a 10 ppm window with a deterministic fallback cap, not source metadata.



## 2. Higher-EV second GPU model



The second model should be a **same-formula pairwise/conditional-logit reranker**, not a full cross-attention transformer trained immediately.



Feed it the existing continuous evidence for Top-25/Top-100 candidates:



`base margin, base rank, popularity, D2, DreamsNX cosine, NX_f0, Long, Dual-FIORA, FLARE, ICEBERG, GLACIER, mass ppm, formula-match flag, channel coverage`.



Use group-conditioned ranking or pairwise loss within official same-formula groups, with folds split by molecule/scorer key. This directly learns how to combine the channels while retaining base margin and popularity. A LightGBM ranker or low-capacity conditional logit is likely higher EV per hour than another neural architecture.



A cross-attention set model over spectrum tokens and Top-25 candidates is a valid third experiment, but only after the pairwise model demonstrates at least `+0.008` strict unseen MRR with two-seed confirmation. Multi-seed DreamsNX and final full-data retraining come after the architecture and weights are frozen; do not full-data train before establishing clean OOF gates.



## 3. Three-channel integration



### PubChem channel



Use a **union** at retrieval time:



`exact formula candidates ∪ neutral-mass ±10 ppm candidates`



Do not make exact formula a hard early gate. Treat it as a soft feature together with mass error, base f.z, D2, DreamsNX, Dual-FIORA, and popularity. Produce the Top-100 with the existing linear fingerprint path, then apply DreamsNX only to that shortlist.



Preserve the existing promotion gate exactly:



`(S > 6 and pop >= 5) or candidate_rel > 150`



DreamsNX must not change the number of promotions initially. Use it only to reorder ranks 2–25. In high-population cases, set its weight to zero or `0.05`; allow `0.15–0.25` only when `top_pop < 5` or base margin is weak. This directly addresses the observed RealPop regression.



Never use `z(-rank)` for the final PubChem order. Preserve `z(base_fz)`, candidate margin, and popularity. The exact promotion evidence path is in [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:2354).



### Main Engine V1FE



**Do not swap a model inside V1FE without retraining `ranker_v4b.pkl`.**



`V1FE` supplies feature families to a fixed LightGBM ensemble; `rank_score` silently selects the saved feature names in [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:851). A DreamsNX f.z-like output may have the correct shape but a different calibration, correlation, and tail distribution. That causes tree split shift even before considering the new nonlinear score.



Safe sequence:



1. Keep the existing V1FE feature generation and ranker frozen.

2. Add a post-ranker residual within each same-formula group.

3. Separately retrain the ranker with new D2/DreamsNX/NX/Long features, using fold-safe candidate-level OOF rows.

4. Replay the whole Engine on the strict unseen set before allowing that ranker into a submission.



### Final rank-1 challenger



Apply a new residual after S16c2, not before it. Candidate set and formula groups remain unchanged. Preserve the current continuous base score, including ranker margin and popularity:



```text

F_i = B_i

    + 0.20 z(D2_i)

    + 0.20 z(DreamsNX_i)

    + 0.05 z(NX_f0_i)

    + 0.15 z(Long_i)

    + existing FLARE/FIORA/ICE/GL terms

```



Start from those weights, not as final tuned values. They must be fitted by nested OOF; `B_i` is the existing continuous fusion score, not a reconstructed rank. Normalize every channel within the same-formula group and set missing scores to zero with a coverage flag.



A rank-1 change requires all of:



- Same official formula group.

- Incumbent and challenger both have at least two independent finite evidence families.

- `ΔF >= 0.30`.

- `library_max < 0.90`.

- No large adverse base-margin reversal.

- Maximum displacement of 2 positions, only inside the current Top-10.



For positions 2–25, use a lower `ΔF >= 0.20` threshold. Never use rank-only fusion, never discard popularity, and never insert an outsider through this challenger. The existing continuous-RRF plus same-formula GLACIER path is visible in [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:2443).



## 4. Hard kill gates



These are acceptance gates, not tuning targets. Use the strict set once after model selection; keep a sealed hash-defined subset if possible.



### Strict unseen 5-domain



Control:



`C0 = z(Prod + 1.0*D2) + 0.5*z(NX_f0)`



| Domain | C0 MRR | Minimum for global DreamsNX weight |

|---|---:|---:|

| np | 0.6235 | **0.6400** |

| nplib | 0.7670 | **0.7720** |

| syn | 0.8487 | **0.8540** |

| plusk | 0.8616 | **0.8680** |

| twin | 0.6524 | **0.6600** |

| weighted all | 0.7512 | **≥ 0.7590** |

| macro mean | 0.7506 | **≥ 0.7590** |



Also require paired bootstrap `P(Δ weighted > 0) >= 0.95`, two seeds, seed spread `<= 0.005`, and no polarity subgroup below `−0.005`. Failure on np means **no global weight**; the hidden test cannot safely expose a domain-specific switch.



### Full-window NP250



| Regime | Existing parent | Deploy threshold |

|---|---:|---:|

| PureMS2 | 0.5642 | **≥ 0.5740** |

| TruthPop0 | 0.2294 | **≥ 0.2380** |

| v10/RealPop | 0.9648 | **≥ 0.9648**, no regression |

| Exact S16c2 lib | 0.9343 | **≥ 0.9343** |

| Exact S16c2 nospec | 0.9282 | **≥ 0.9282** |

| Exact S16c2 v10 dbdrop | 0.6924 | **≥ 0.6925**, bootstrap `P≥0.95` |

| Exact S16c2 TruthPop0 dbdrop | 0.3661 | **≥ 0.3680**, bootstrap `P≥0.95` |



### NP250 Top-100 with FIORA



| Regime | Existing parent | Deploy threshold |

|---|---:|---:|

| PureMS2 | 0.4740 | **≥ 0.4820** |

| TruthPop0 | 0.2704 | **≥ 0.2800** |

| RealPop | 0.6616 | **≥ 0.6700** |



If DreamsNX fails RealPop but helps TruthPop0, keep it behind the low-population gate and do not give it unrestricted final weight.



The practical priority is therefore: capture the proven D2+FIORA gain, preserve D1/NX/Long as independent evidence, train the frozen-D2 DreamsNX adapter as one bounded experiment, and only then consider the pairwise reranker. Starting D2 from scratch inside a joint NX objective is the worst of both worlds.



This audit was read-only; no workspace files were modified.

tokens used

308,771

