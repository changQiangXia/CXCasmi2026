<!-- rank: 2 | team: Ignis in Specu | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model -->
## Acknowledgements

Thank you to Enveda and Kaggle for hosting CASMI 2026. The data are unusual and valuable: timsTOF spectra of natural products, many of whose structures had never been described. The hosts also answered a long stream of questions on external data and reproducibility, patiently and in public. Thank you to my teammate [Beaachcities](https://www.kaggle.com/beaachcities). Our many discussions made this result possible, and I learned a lot from him.

He also gave the team its name: **Ignis in Specu**, Latin for "fire in the cave". It sounds close to *spectra* / *spectrum*, and it fits the task well: the structure of a molecule is brought out of its spectrum, like shapes made visible by firelight in a cave. 🔥

## A different kind of competition for me

This was my first Kaggle competition in a long time, and it was very different from before: **I did not write a single line of source code myself.** AI coding agents (Claude Code and Codex) wrote all of it. My work was deciding what to try, what to trust, what to stop doing, and checking the results.

The field was also very different. More than **7,400 teams** made more than **262,000 submissions**. My guess is that AI tools made it much easier to take part, and that some entries may have been run largely by agents. I am not sure about either.

One side effect was frustrating. In the final weeks we often waited a long time for Kaggle GPUs and could not get a submission scored, presumably because so many people were competing.

## A note from Beaachcities
While the leaderboard scores kept climbing higher and higher, I focused on building my own models and experimenting with different ideas. Along the way, I reached out to a few other participants about forming a team, and eventually teamed up with Johnny Lee, as we shared the same direction. From that point on, we constantly spotted blind spots for each other—a truly refreshing experience for me. Even with limited Kaggle experience, I gained so many valuable insights through this competition.

## How we chose our two final submissions

We built our own end-to-end (e2e) route, described below. We also fused it with the strongest public notebook stack (public LB 0.531). That fusion gave our **best public score, 0.569**.

Three days before the deadline we ran a compliance check of everything we would submit, and we dropped that fusion for two reasons:

1. **Reproducibility.** Several components of the public stack (pretrained rankers, feature tables and some intermediate assets) had no training or generation code that we could find, and one external library contained NIST-derived rows. The hosts require training code and permitted data for every artifact, including intermediate ones.
2. **Overfitting to the public LB.** The public leaderboard is computed on about **125 molecules**, and 7,400+ teams had made 262,000+ submissions against it. One molecule moved at rank 1 changes the public score by about 0.008, so a stack built by accepting many small public-score gains is very likely fitted to those 125 molecules.

Our two final picks:

| Submission | What it is | Public | Private |
|---|---|---|---|
| **Pick 1** | e2e + a rank term from our compliance-cleaned, reproducible rebuild of the public retrieval stack (own datasets, no stage-level time cut-offs) | 0.551 | **0.486** |
| **Pick 2** | e2e alone | 0.551 | 0.483 |
| *(not picked)* | best public fusion (e2e + public notebook stack) | **0.569** | 0.427 |
| *(not picked)* | best private run overall (an earlier e2e-alone run) | 0.544 | 0.489 |

![public vs private](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2006644%2F074c570a51be48be0d092ca53582eae2%2Ffig_public_private.png?generation=1797317016305449&alt=media)

*Public vs private MRR@25 of our last 50 submissions (December 4–14 UTC). Four runs without a valid score and one retrieval-only run are not shown. Fusions with the public-notebook stack (orange) reached the highest public scores but scored 0.06–0.17 lower on the private LB, most of them 0.12–0.14 lower. Our own e2e runs (blue) dropped by only 0.03–0.07, and so did the compliance-cleaned fusions (green), except an early one that dropped by 0.10.*

Among these submissions, every fusion with the original public stack scored 0.36–0.45 on the private LB, whatever its public score. All of the e2e-alone runs scored 0.46–0.49. If we had picked by public score, we would have finished with 0.427.

When we made this choice, we could not see the private scores. It felt risky, and it hurt a little, but we gave up our best public score of 0.569. The private leaderboard showed that it was the right choice.

## Our own route: an end-to-end spectrum-to-SMILES model

![training](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2006644%2F286fc484b2f5f6ca5466b41ec9f8e100%2Ffig_training.png?generation=1797317042677308&alt=media)

*Training: GLACIER is fine-tuned on real spectra and simulates the training data for FPNet and the four spectrum-to-SMILES models.*

### 1. Retraining GLACIER on real spectra

We started from the public MassSpecGym GLACIER checkpoint, which the hosts permitted, and fine-tuned it on real spectra in several stages:

- **Labels.** The training spectra were annotated with MAGMA fragment trees, first to depth 3 and later to depth 4. The first stage used about 0.78M timsTOF spectra from the competition data; later stages added the other libraries in the competition training file, more adducts and water losses. The largest pool had about 1.4M spectra, and we drew about 2.5M training rows from it.
- **Merged collision energies.** A set-based input mode handles spectra recorded at several collision energies and merged.
- **Production step.** A final short fine-tune up-weighted the small set of natural-product example spectra.

We followed the stages before the production step by cosine similarity on held-out molecules. The production step trains on all natural-product examples, so it has no clean local score.

### 2. Generating simulated spectra with the new GLACIER

With the retrained GLACIER we simulated more than **29 million spectra for more than 6 million structures**.

- **Structures:** PubChem compounds similar to the natural-product examples (in Tanimoto tiers), filtered COCONUT and its PubChem neighbours, NP-like PubChem, and LOTUS.
- **Acquisition plan:** an "acquisition plan" picks, for each structure, the adducts and collision energies that timsTOF data of similar molecules actually show. For example, acids get [M−H]−, and collision energies of 20/40/60 eV or stepped energies are used.
- **Exclusion:** for the development models used in local evaluation, we removed the held-out molecules and, from late November, also every structure that was simulated only because a held-out molecule had been a seed. The production models use all of the data.

### 3. Retraining FPNet on real + simulated spectra

FPNet is a spectrum encoder trained from random initialisation. It predicts a 10k-bit fingerprint and embeds the spectrum next to candidate structures.

- **Data:** 31.5M spectra, 93% of them simulated.
- **Base training:**
  - a contrastive loss against structures in a ±10 ppm mass window;
  - a per-bit fingerprint loss;
  - an element-count loss.
- **Ranking fine-tune:** a listwise loss over candidates with the same formula, with hard negatives mined from PubChem.
- **Two versions:**
  - a **development** version that never saw the held-out groups, used for every local decision;
  - a **production** version retrained on everything, used in the submissions.

### 4. Training spectrum encoders + Qwen3.5-0.8B (spectrum in, SMILES out)

The core of the solution is a generative model. A spectrum encoder turns the peaks into tokens, and **Qwen3.5-0.8B** writes the molecule. We trained several encoder variants:

- **DreaMS encoder:** the public pretrained DreaMS transformer, with a projection into the language model.
- **Our own peak encoder:** each peak becomes one token, built from sinusoidal features of its m/z and of its neutral loss to the precursor (32 frequencies from 0.002 to 2000 Da) and its intensity.

The **prompt** gives:
- the neutral mass and the ion mode;
- the molecular formula, half of the time;
- up to four spectra, each with its adduct and collision energy (or list of energies for merged spectra);
- an instrument line.

The **answer** is the formula first and then the SMILES. SMILES are written canonically half of the time and as random SMILES the other half.

We reduced the vocabulary to the 871 tokens that the data actually use. The weights were kept in fp32 with bf16 autocast, because pure bf16 weights hardly moved during fine-tuning. Training ran in rounds of about one epoch each, mostly over millions of rows: a mix of resampled real spectra and the simulated spectra from step 2.

**Why we think this route suits "class 3" molecules** (structures that exist in no database):

- **It generates structures; it does not look them up.** A correct answer does not have to be in PubChem or COCONUT.
- **Most training targets are structures that are not in any spectral library.** The model has seen millions of simulated natural-product-like molecules, not only the structures that have library spectra.
- **Formula-first decoding** splits the problem into "which formula" and "which structure for this formula". We score candidates by the joint probability of formula and SMILES, so candidates under the second or third formula are not penalised.
- **Random SMILES** discourage the model from memorising one spelling per structure.
- **We evaluated on held-out molecule groups.** Earlier local scores were too optimistic, because many simulated structures had been chosen as neighbours of held-out molecules. From late November we trained development models without those structures, and we looked separately at molecules far from the training set. In-database bonuses were kept moderate so that generated structures can still win.
- **A leaderboard check.** In the middle of the competition (late November) we tested how much the e2e model scores on class 3. We took our e2e submission at the time (v31, public LB 0.505). At the end of the pipeline, every candidate that can be found in a database was replaced in place by the dummy SMILES `C`. "Found in a database" means its first 14 InChIKey characters match PubChem, COCONUT or our candidate pool. A correct answer that exists in a database can then no longer score. So whatever score remains comes only from molecules whose correct structure is in none of these databases, and only from candidates the model generated. It scored **0.069 on the public LB and also 0.069 on the private LB**, about 14% of the full 0.505. 

### 5. The final e2e pipeline

![inference](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2006644%2F37349ecc312a8f16678c70098352b12b%2Ffig_inference.png?generation=1797317066759445&alt=media)

*Inference for one test molecule: formula votes, SMILES sampling, candidate expansion with fingerprints and FPNet, then four score branches (log P of the four models, GLACIER cosine, FPNet, sampling and database priors) combined into one key.*

The submitted pipeline uses **four of these models**:

- one main model with the DreaMS encoder;
- three models with our own encoder, trained on different data mixtures.

Per test molecule (2× T4, under 9 hours, every stage runs to completion; the only time limits are safety limits that trigger the fallback described below):

1. **Formula.** Each model draws formula votes. The weighted votes are combined with how well each formula explains the peaks and with formula priors (mainly PubChem), and the top three formulas are kept. Formulas that contradict the observed adducts are removed (for example, water-loss adducts need at least one oxygen).
2. **SMILES sampling.** The main model samples 160/64/32 SMILES for the top three formulas, or 160 for the top formula alone when its vote share is at least 50%. Two other models each add half as many samples as the main model. Sampling uses a fixed seed to keep runs reproducible.
3. **Candidate expansion.** PubChem structures with the same formula are added: the top 100 by fingerprint similarity to the best samples, together with the top 300 by FPNet score.
4. **Scoring.** Every candidate gets:

   `key = 12.5·share' + 2·[in DB] + 0.25·pop + Σ_m w_m·z(log P_m) + 1.5·z(GLACIER cosine) + 1.0·z(FPNet)`

   - `share'` is the candidate's share of the samples, flattened among database structures;
   - `log P_m` is the joint formula + SMILES log-probability under each of the four models (weights 1.5 / 0.75 / 0.75 / 1.5);
   - `z(·)` is standardised within each molecule;
   - the FPNet term is used only when the top sample's share is at most 0.3.

   In Pick 1, the fusion adds `0.5·z(1/(rank in the rebuilt retrieval list + 1))`.
5. **Library check.** Close matches in the competition library and in open libraries (with NIST rows removed) get a small bonus. Rank 1 is never locked.

If the e2e part fails or reaches the overall time limit, a fallback is submitted instead: a plain library-cosine search in Pick 2, and the rebuilt retrieval list in Pick 1. It is all-or-nothing: a partial e2e result is never submitted.

## What did not work

Local numbers are MRR@25 on held-out molecule groups of about 400 molecules each.

- **Adding the formula-vote samples to the candidate pool.** Each model already samples molecules when it votes for a formula, so we tried to reuse them as candidates. They recovered some structures that exist in no database, but the extra candidates mostly acted as distractors for the scoring terms: 0.644 → 0.620 locally.
- **Re-ranking the fused top 3 with GLACIER.** This gained about 0.03 locally but lowered the public LB from 0.504 to 0.493. Most of the local gain came from reordering candidates of the public stack. GLACIER did help as one scoring term inside our own pipeline, where we kept it.
- **Test-time training.** We simulated spectra for database neighbours of the first-round candidates and fine-tuned the model on them inside the notebook. It helped an early, weak model (public LB 0.219 → 0.256) but not a stronger one (0.275 → 0.276), so we dropped it.
- **A larger decoder.** Qwen3.5-2B in place of the 0.8B model scored lower on both held-out groups, even after a second long training run (0.662 vs 0.693 and 0.624 vs 0.665), and sampling was about twice as slow. The two models did not have the same training history, so this does not show that a larger decoder cannot work.
- **Specialist models for [M−H]−.** A GLACIER model and an e2e model trained only on negative-mode data gave no reliable gain on molecules measured only as [M−H]−. These molecules remain a weak point of our pipeline.

## Code and reproducibility

- **Code repository (MIT licence):** https://github.com/kllee0723/enveda-CASMI26-molecule-id-mass-spectra. It contains the training and data-generation code for every model, the training logs, and step-by-step reproduction documents (start from `README.md` and `entry_points.md`).
- **Pick 1 notebook (private LB 0.486):** [casmi26-fusion-midx2-ownnmr9](https://www.kaggle.com/code/wuliaokaola/casmi26-fusion-midx2-ownnmr9), version 2.
- **Pick 2 notebook (private LB 0.483):** [casmi26-e2e-r18r-r5m4pgfc-own2](https://www.kaggle.com/code/wuliaokaola/casmi26-e2e-r18r-r5m4pgfc-own2), version 3.

Both notebooks and all the datasets they use are public. The models and intermediate files on Kaggle can be rebuilt from the repository.