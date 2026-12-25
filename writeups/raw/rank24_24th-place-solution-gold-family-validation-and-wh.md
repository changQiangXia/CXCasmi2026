<!-- rank: 24 | team: CHU1PC | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/24th-place-solution-gold-family-validation-and-wh -->
# 24th Place Solution (Gold): Family Validation & Why Best Unselected Hit 0.444

> **Summary:** Team **CHU1PC** finished **24th out of 7,275 teams** (**Gold**, top 0.33%).
> - **Selected #1 (`K8`):** `0.543` Public / `0.433` Private
> - **Best Unselected (`v12.1`):** `0.524` Public / **`0.444` Private** (top-15 territory)
> - **Core lesson:** We built genuine out-of-catalog signal, then let a 125-molecule Public leaderboard talk us out of trusting it.

I'm Christoffer (`lowasitgoes`), writing on behalf of Chu and myself. Below is what worked, what nearly failed, and the submission evidence behind that conclusion.

---

## 1. Validation: Hold Out Chemical Families, Then Test Isomer Discrimination

For every learned channel, we excluded training structures with either:
- Morgan radius-2 Tanimoto similarity **≥ 0.7** to any validation molecule.
- The same **Murcko scaffold** as any validation molecule.

Leaky versus family-excluded fingerprint validation differed by **0.031**. Holding out a source library was insufficient: related chemistry could remain in training through another source.

We used approximately **three spectra per molecule**, mirroring the hidden test, and evaluated **same-formula isomer panels**. Those panels gave a cleaner signal than overall MRR because they directly tested the discrimination needed after broad retrieval.

Synthetic training required another exclusion boundary. A spectrum reader was evaluated only on structures held out from **both the reader and the forward simulator** that generated its synthetic training spectra.

Metric and data hygiene mattered just as much:
- Match official **RDKit 2026.03.3** behavior: strip stereochemistry before tautomer canonicalization, deduplicate by `canon_ik14`, and always return **25 distinct keys**.
- Use exact proton adduct masses, not hydrogen-atom masses.
- When constructing hidden-test mirrors, drop spectra with base peak intensity below **1,000** and remove peaks above **precursor + 2 Da**.
- Recheck GNPS/MassBank formate `[M+CH2O2-H]-` labels against precursor mass.
- Use `collision_energy_ev`: the original negative-mode energy column carries negative signs.

These checks made validation substantially more credible. They did not make Public leaderboard selection reliable.

---

## 2. Retrieval: Calibrate Scores Before Blending

The inference pipeline fit within **nine hours on two T4 GPUs, with internet disabled**.

Initial retrieval combined library spectral cosine matching with prediction of **10,226 fingerprint bits** across ECFP4, ECFP6, FCFP4, RDK6, AtomPair, Torsion, and MACCS. Candidate pools combined natural products with PubChem/reference libraries.

One particularly transferable finding was a logit-scale mismatch. Our existing fingerprint bank produced logits with standard deviation **15.1 to 15.6**, mean approximately **-20.0**. A complementary BCE-plus-cosine spectrum reader produced standard deviation **2.63**, mean approximately **-6.86**.

Naive additive blending therefore underweighted the new reader by approximately **6x**. We matched its per-molecule mean and variance to the bank:

```text
calibrated = (x - mean(x)) / std(x) * std(bank) + mean(bank)
```

On strict out-of-sample retrieval with **143 molecules** and zero leakage under our exclusions:

| Retrieval configuration | Score |
|---|---:|
| Existing fingerprint bank | 0.6743 |
| Calibrated blend on 1,464 shared ECFP4 bits | 0.7230 |
| Full 10,226-bit cross-architecture blend | **0.7406** |

The shared-bit calibration gained **0.0487**. Extending to all bits, with blend weights **0.35 to 0.50**, gained **0.0663** over baseline and beat both individual families.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F36083038%2F60a1aefaffe1b4a5db244c76128689a2%2Ffig2_logit_calibration_and_audit.png?generation=1797503111618597&alt=media)

Before deciding that a complementary predictor adds little, inspect what its numerical scale allows it to contribute.

---

## 3. Reranking: Combine Complementary Views of the Candidate

We used three main families of structure-aware evidence:

- **Peak-and-graph readers:** Paired a pre-norm peak transformer with a **six-layer atom graph transformer**, distance and bond attention biases, and peak-atom alignment. Training sampled structures uniformly rather than spectra, preventing molecules with many spectra from dominating. Real/public/synthetic batch ratios were fixed at **0.453 / 0.214 / 0.333**. Listwise cross-entropy used fingerprint-near, same-formula isomers as hard negatives, with EMA weights. Readers scaled from **8.2M** to **25.5M** and **48.3M** parameters, including cleavage-aware variants and multiple seeds.
- **Forward fragmentation predictors:** Scored predicted-versus-measured spectral agreement, including a **15.1M-parameter Graphormer-style predictor** and complementary simulator ensembles.
- **Isomer cross-attention rerankers:** Supplied another dedicated same-formula discrimination channel. We ran these in **FP32** on T4 GPUs to avoid numerical drift.

Stage-2 rank/score fusion combined retrieval, readers, forward prediction, and cross-attention, with clean calibration and polarity-specific weighting. Our selected `K8` used four graph readers; `v12.1` used seven, six forward simulators, and two FP32 isomer rerankers.

Candidate coverage was another important difference. We explored natural-product analogs and homologs, BRICS fragment recombination, expanded retrieval, evolutionary search, and neural de novo proposals. `v12.1` included natural-product and union Class-3 proposals with Rank-1 protection.

This was a broader ensemble and proposal package, so its **+0.011 Private** advantage over `K8` cannot be assigned entirely to one component. The targeted probes below nevertheless show that out-of-catalog signal was real.

---

## 4. Two Checks That Saved Us From Shipping Regressions

An early **10,000-step** audit caught an instrument-metadata shortcut in a new forward predictor. Training used approximately **62% synthetic spectra**, heavily associated with timsTOF, without contrastive decoy loss.

The timsTOF-versus-QTOF prediction cosine was **0.714**. More revealingly, switching to the *wrong* QTOF tag improved performance by **0.022** on unseen `[M-H]-` molecules and **0.0069** on unseen timsTOF `[M+H]+` molecules.

The instrument embedding was exploiting synthetic-data associations rather than learning the intended instrument behavior. We stopped that run.

Runtime correctness also needed explicit checks:
- **FP32 inference** for the complementary fingerprint reader and isomer reranker preserved reference parity at `mean_prob_cos = 0.999985`.
- **`NUMPY_MADVISE_HUGEPAGE=0`** during training prevented Linux hugepage throttling.
- **`mp.get_context("spawn")`** recursively re-executed a flat Kaggle script lacking an `if __name__ == "__main__":` guard. Switching to `fork` on Linux resolved a **74-minute hang**.

---

## 5. Post-Mortem: Public and Private Disagreed on Consequential Choices

The hidden test contained **400 unseen molecules**: **125 Public (31.25%)** and **275 Private (68.75%)**, scored with `MRR@25`.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F36083038%2Fcd6b6006ddb385a56fd9609615bd4a66%2Ffig1_public_vs_private_shakeup.png?generation=1797503158679666&alt=media)

Here are our measured submissions. Deltas refer to the comparison named in each row:

| Submission or change | Public | Private | Interpretation |
|---|---:|---:|---|
| `K8`, selected #1, Gold | **0.543** | **0.433** | Final primary pick |
| `Slot #5 v1`, selected #2 | 0.530 | 0.427 | Final second pick |
| `K8`, change `FUSE6_ALPHA=0.4` | 0.535 | 0.430 | -0.008 / -0.003 versus `K8` |
| Above, plus `POST_ICE=0.25`, `POST_GL=0.50` | 0.523 | **0.436** | **-0.012 / +0.006** versus preceding row |
| `v12.1`, broader ensemble plus Class-3 | 0.524 | **0.444** | Best unselected; +0.011 Private versus `K8` |
| `v238`, cleaner unselected submission | 0.533 | 0.442 | Another stronger Private result |
| `v15.6`, post-deadline: `v12.1` + `FUSE6_ALPHA=0.8` + stricter `B3` guard | **0.543** | 0.439 | **+0.019 / -0.005** versus `v12.1` |

The forward double-rerank ablation is especially clear: downweighting Stage-C forward scores **lost 0.012 Public but gained 0.006 Private**.

The post-deadline guard check was similarly revealing. Its combined change gained **0.019 Public** and lost **0.005 Private**. Since `FUSE6_ALPHA=0.8` independently added **0.003 Private twice**, we estimate that the stricter guard cost roughly **0.008 Private** by blocking Class-3 proposals on low-library-match molecules. That attribution is an inference from the separate checks, not an isolated guard-only measurement.

Four pre-deadline probes tell the same story:

| Probe | Public result | Private result |
|---|---:|---:|
| Method B': 89.8M expanded retrieval | 0.000 | **0.018** |
| Graph-GA: Class-3 evolutionary top-4 | 0.000 | **0.012** |
| Neural de novo Rank-1 proposals | 0.000 | **0.008** |
| FOAM: delta versus matched baseline | **+0.000**, 0.531 → 0.531 | **+0.009**, 0.425 → 0.434 |

*(The first three are standalone probe scores; FOAM is an incremental comparison.)*

---

## 6. Why Our Kill-Rule Had Insufficient Statistical Power

On **125 Public molecules**, moving one molecule from rank 2 to rank 1 changes MRR by:

```text
(1 - 0.5) / 125 = 0.004
```

Under a simple independent rank-1-hit approximation, a true gain of **0.008 to 0.018** has a **10.3% to 36.6%** probability of producing zero hits on 125 molecules, even without distribution shift. Three-decimal reporting adds further coarseness. This is a sampling illustration, not a general confidence interval for arbitrary MRR changes.

We nevertheless let Public zeros veto useful proposals and selected **0.543 Public** over **0.524 Public**.

For context, heavily copied public notebooks around **0.531 to 0.532 Public** fell to approximately **0.364 to 0.370 Private**. Family validation helped us withstand that shakeup, but our final selection still gave Public too much authority.

---

## Key Takeaways

1. **Validate by chemical family and calibrate before blending.** Test the isomer decisions that retrieval actually leaves unresolved.
2. **Perturb metadata during training audits.** A wrong instrument label outperforming the correct one is actionable evidence of a shortcut.
3. **Size kill-rules and final-slot decisions to statistical power.** A 125-molecule leaderboard can easily miss sparse, useful gains.

Thank you to Enveda, the Kaggle hosts, and everyone contributing to the rich discussions. And thank you, Chu, for sharing the work and the finish.