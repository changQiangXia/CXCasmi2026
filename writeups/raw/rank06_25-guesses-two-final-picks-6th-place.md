<!-- rank: 6 | team: Kamil Machalica | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/25-guesses-two-final-picks-6th-place -->
# 6th Place | Two Writers, Three Judges and 25 Guesses per Molecule

Author · **Kamil Machalica**

First, a huge thank-you to **my wife** for putting up with all the molecule talk. Even when I finally stopped talking about CASMI, I was usually still thinking about it.

I never loved chemistry. Then I discovered how much I enjoyed using a handful of peaks to tell two molecules with the same formula apart. Chemistry is now my perfect machine learning battleground. I’m incredibly grateful to Enveda and the CASMI organizers for this competition.

I competed solo and finished **6th out of 7,425 teams**. My selected submission, S119, scored **0.455 MRR@25** on the private leaderboard. An earlier submission, S109, scored **0.483**. I left it out of my two final picks.

## 1. I ran the same 97 molecules twice

The challenge was to turn a molecule’s tandem mass spectra into a ranked list of up to 25 structures. The [scoring function](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) gave me 1 point for a correct first guess, 0.5 for second, 0.04 for 25th and zero for a miss.

I took 97 validation molecules with little structural similarity to my reference library. I kept their spectra fixed. On the first run, I could look up the correct structure in PubChem. On the second, I excluded it from retrieval.

| Same 97 molecules | S119 MRR@25 | S109 MRR@25 |
| --- | ---: | ---: |
| Answer available in PubChem | 0.622 | **0.645** |
| Answer excluded from retrieval | **0.173** | 0.116 |

**The surprise was below rank one.** With the answer excluded, S109 got eight first guesses right to S119’s six. At ranks two through five, S119 found **27** more answers. S109 found **six**.

![On the same 97 molecules with the answer excluded from retrieval, S119 found 6 answers at rank one, 27 at ranks 2–5 and 8 at ranks 6–25. S109 found 8, 6 and 7 respectively.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F9055e8eaeef49bce9920cf16d02665d8%2F01-coverage.png?generation=1797928671971835&alt=media)

That brought S119 to **41 hits in the top 25**, compared with **21** for S109. This was a comparison of complete pipelines, so I couldn’t credit a single model. I wanted to separate two questions. Did I manage to propose the answer? If I did, how close could I get it to rank one?

[Training and inference code](https://github.com/machalx/casmi26-reproduction) · [System diagram](https://github.com/machalx/casmi26-reproduction#system-architecture) · [Worked example on CPU](https://github.com/machalx/casmi26-reproduction/blob/main/docs/worked-example.md)

## 2. A library hit could be an answer or a clue

In S119 I made two lists. On one side I searched for known structures and edited them. On the other I wrote new structures one SMILES token at a time. A close library match could lead the first list, help a writer on the second, or do both. My round-trip encoder (RTE) connected those searches.

![S119 retrieves and edits structures, uses analogs to guide WR1 and lets a generated match restore a PubChem hit. It ranks the two lists separately before combining them.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F2da636b5fe800e4dea124a7a218d06ff%2F02-search.png?generation=1797928687866762&alt=media)

[Open the search diagram at full size](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F2da636b5fe800e4dea124a7a218d06ff%2F02-search.png?generation=1797928687866762&alt=media)

### How I narrowed the search

I supplemented 2.54 million competition training spectra with external references. From each scan’s precursor m/z and adduct, I estimated the neutral mass. I looked for mass matches in the structure database, including COCONUT, and in PubChem. When I had a reference spectrum, I could compare its peaks directly with the query by cosine similarity.

**What if the catalog had a structure but no spectrum?** RTE compared the scan with a candidate’s fingerprint and formula, then checked which peaks could come from cutting one bond. The combined score helped me rank mass matches, choose structures to edit and score the products. I sent up to 1,500 PubChem proposals to a LightGBM chooser that used predicted spectra where available and initially kept up to 250.

**Which formulas should the writers try?** For each formula with eligible database hits, I took the best RTE score among them. A separate ranker combined that vote with mass error, formula counts and peak evidence. It could also consider a formula with no database hit. The writers tried up to three formulas.

There was a second use for the same encoder. From a scan alone I could get a **256-dimensional vector**. I used that vector to search for analogs and as input to S119’s writers and both submissions’ judges. The scan vector was available before the writer had produced a single atom.

The [six-step diagram](https://github.com/machalx/casmi26-reproduction#system-architecture) shows both paths. The [network](https://github.com/machalx/casmi26-reproduction/blob/main/docs/rte.md) and [training guide](https://github.com/machalx/casmi26-reproduction/blob/main/docs/rte-training.md) give the layer sizes, hard negatives and losses.

## 3. Why I kept two writers

Suppose my best neighbor has formula C₈H₁₀O₂ and I’m trying to write C₈H₁₀O₃. That extra oxygen is a useful clue. The difficult part is deciding where to put it.

Both writers read the scans and the proposed formula. Four tokens carried the predicted fingerprint and four carried the RTE scan vector. **FP4** worked from those inputs. **WR1** could also inspect up to four neighbors with measured spectra and four from a structure catalog.

![WR1 reads up to four measured and four catalog analogs. Each supplies a fingerprint, graph features, similarity, source, rank and the difference from the proposed formula.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F1a2631a0e56cef5e552cc3daab7716af%2F03-analog-writer.png?generation=1797323476174341&alt=media)

[Open the analog writer at full size](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F1a2631a0e56cef5e552cc3daab7716af%2F03-analog-writer.png?generation=1797323476174341&alt=media)

I kept two of the four catalog slots for a natural-product bank. For the other two, I rescored up to 64 current database and PubChem hits using RTE and predicted spectra. I required a mean RTE cosine of at least 0.30. The bank could fill unused slots. During training I hid the whole analog input 15% of the time and dropped individual slots with probability 0.10.

### What each writer found on its own

These are the writers’ lists before combining them with retrieval. Each cell gives **MRR@25 and the number of top-25 hits** on a timsTOF development panel. R4-50 was the single writer in S109.

| Generator | Organizer (154) | Tuning (300) |
| --- | ---: | ---: |
| R4-50 | 0.2723 · 80 | 0.2251 · 153 |
| FP4 | 0.3838 · 112 | 0.3126 · 201 |
| WR1 with analogs | **0.4316** · 118 | 0.3445 · 198 |
| FP4 + WR1 pooled by rank | 0.4306 · **124** | **0.3617 · 211** |

On the 154 molecules, WR1 found **14** answers that FP4 missed. FP4 found **eight** that WR1 missed. Pooling their lists by rank recovered six more answers than WR1 alone, with almost unchanged MRR. On the 300 molecules, pooling improved both measures.

Those were my two regular writers. I added a third specialist only when every scan came from an adduct other than `[M+H]+` or `[M−H]−`.

## 4. From a formula to a predicted spectrum

### Writing a molecule

With formula C₃H₈O and the prefix `CC`, I have one carbon and one oxygen left. Adding a carbon can lead to `CCCO`. Opening a branch can give `CC(C)O`. Adding oxygen first can give `CCOC`. The same atom counts permit two alcohols and an ether.

Each [writer](https://github.com/machalx/casmi26-reproduction/blob/main/docs/writer.md) used a four-layer peak encoder and a six-layer decoder with width 384 and six heads. I averaged token log probabilities across scans, masked illegal moves and normalized again. I kept up to 40 prefixes per formula and writer. RDKit checked the finished strings.

### Predicting what the molecule would produce

The [fragment generator](https://github.com/machalx/casmi26-reproduction/blob/main/docs/fragment-generator.md) ran in the other direction. I gave it a candidate structure, the adduct and any available instrument and collision energy settings. A graph transformer encoded the atoms. I cut one or two bonds, allowed hydrogen shifts and neutral losses, and predicted how intensity split across possible ions.

![For CCCO, the fragment generator distributes intensity over valid channels. The tallest peak in this invented scan receives almost no predicted intensity.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F6bfc1061b9b098c6246542bceccfd846%2F04-fragments.png?generation=1797928693337574&alt=media)

[Open the fragment prediction at full size](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F6bfc1061b9b098c6246542bceccfd846%2F04-fragments.png?generation=1797928693337574&alt=media)

On this **invented** scan, the tallest peak at m/z 31.0184 accounted for 74.6% of the measured intensity. A one-bond cut of `CCCO` could explain it. Yet the forward model assigned it almost nothing. Most of the match came from m/z 43.0542. That’s why I kept both the plausibility of a cut and the predicted intensity.

I assigned predicted ions to the nearest observed peak within 10 ppm or 0.002 Da, whichever was larger. For each peak I took the square root of the product of measured and predicted intensity shares. Their sum was **0.4256**. Unmatched ions spent intensity without earning any points.

I also generated **synthetic spectra** for structures without measurements and used those pairs to train the writers.

## 5. What did the peaks add?

The forward model asked whether the structure could produce the peaks. My [Judge](https://github.com/machalx/casmi26-reproduction/blob/main/docs/judge.md) asked whether seeing the peaks made the structure more likely.

I could give FP4 a **complete SMILES** from any source, including a catalog hit that no writer proposed. I derived its formula and scored every token, including the end token. I did this once per scan, then once more with peaks, fingerprint predictions and RTE inputs hidden. I subtracted the formula-only score from the mean scan score.

![FP4 scores the fixed sequence CCCO with two invented scans and with the formula alone. The difference in log score is +0.2842.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F7262c7b4c499eb369b08248253767136%2F05-judge.png?generation=1797928698796280&alt=media)

[Open the Judge calculation at full size](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2F7262c7b4c499eb369b08248253767136%2F05-judge.png?generation=1797928698796280&alt=media)

### The two alcohols again

I gave R4-50 the formula C₃H₈O and two invented scans, one protonated and one with sodium. It wrote all three structures from the previous example. I passed the two alcohols to FP4. This [CPU example](https://github.com/machalx/casmi26-reproduction/blob/main/docs/worked-example.md) checks the calculation using frozen weights. It skips retrieval and final ranking.

| Candidate | Proton scan | Sodium scan | Scan mean | Formula alone | Net support |
| --- | ---: | ---: | ---: | ---: | ---: |
| `CCCO` | −0.7305 | −0.6281 | −0.6793 | −0.9635 | **+0.2842** |
| `CC(C)O` | −0.7396 | −0.9377 | −0.8387 | −0.8359 | −0.0028 |

With only the formula, FP4 preferred the branched alcohol. The proton scan barely separated them. The sodium scan tipped the mean toward the straight chain.

### Which scans counted?

FP4 averaged the two scans equally. RTE gave the proton scan four times the weight of the sodium scan. For the forward match I averaged the general and natural-product models’ predicted spectra for the proton scan. I used the ten-adduct fallback only when no usable protonated or deprotonated scan was available.

On 373 development molecules, adding that fallback to an earlier ranker moved MRR@25 from **0.3196 to 0.3261**. On mixed scans, giving non-direct ions extra weight often hurt. That’s why I used the model to fill gaps in coverage.

## 6. Which candidates got another chance?

S109 and S119 shared most of their search machinery. The biggest difference for a new structure was **when it had to compete with the catalog**.

![S109 scores the combined pool with FP4 and the forward model before selecting up to 50. S119 ranks retrieval and generation separately and adds two judges to their union.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2Faffbfc9f03b0ef3fd8e31278e540851c%2F06-ranking.png?generation=1797928704142968&alt=media)

[Open the ranking comparison at full size](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3327342%2Faffbfc9f03b0ef3fd8e31278e540851c%2F06-ranking.png?generation=1797928704142968&alt=media)

**S109.** R4-50 read the scans and a formula. RTE helped select the formula, but R4-50 received no RTE vector or analog tokens. I considered up to 25 written proposals across formulas. Retrieved, edited and accepted written candidates entered one pool. FP4 scored the pool **before** the selector chose up to 50 distinct candidates. Four boosted-tree models and a set transformer reranked that shortlist.

**S119.** I let new structures compete with each other first. A writer could also restore a PubChem hit that had missed the initial cut. For library scores below 0.30 I explored up to 40 alternative attachment positions from the top ten eligible generated structures. Separate rankers kept up to 40 retrieval and 30 generation candidates. I merged them by connectivity key after tautomer normalization. FP4 had already contributed scores on both sides.

### Did the two extra judges help?

I fine-tuned a copy of FP4 for 3,000 steps to distinguish known answers from plausible writer mistakes. I trained another decoder across ten adducts. In S119 both scored the combined shortlist. Here is an earlier fusion experiment with tuned weights, replaying the same 4,538 development cases with equal row weights.

| Inverse judges | MRR@25 | Top-1 gains / losses | Top-25 hits |
| --- | ---: | ---: | ---: |
| FP4 alone | 0.71071 | Baseline | 3,867 |
| FP4 + discriminative judge | 0.71195 | 16 / 8 | 3,869 |
| FP4 + ten-adduct judge | 0.71205 | 12 / 5 | 3,868 |
| All three judges | **0.71221** | **19 / 8** | 3,868 |

Against FP4 alone the three-judge blend gained **0.00151 ± 0.00070 MRR@25**, with one paired standard error clustered by 1,898 molecules. It gained 11 net first places and just one net top-25 hit. The extra judges mainly changed the order of answers I’d already found.

I fitted softmax temperatures to the two LightGBM rankings and estimated the chance that only generation held the answer. Some first-place swaps required agreement between logistic regression and LightGBM. The final list held up to 25 distinct connectivity keys.

## 7. Could another spectrum predictor change the order?

I tried [GLACIER](https://arxiv.org/abs/2606.29161) (Wang, Wang and Coley) and [ICEBERG](https://github.com/coleygroup/ms-pred) in an earlier local experiment. **Neither ran in S109 or S119.**

I started with 237 difficult molecules with little structural similarity to the reference library. I ran R4-50 with a wider beam of 160 and added edited candidates. The answer was present in 65 pools. Of those, 56 molecules had a protonated scan the forward models could score.

I kept those **56 molecules and 8,392 candidates** fixed across methods. This test measures how well each method ranked an answer already in the pool. The leaderboard also counted molecules for which I never found the answer.

| Ranking method | MRR@25 | Hit@1 | Hit@5 | Hit@25 |
| --- | ---: | ---: | ---: | ---: |
| Writer score | 0.1707 | 5 | 12 | 33 |
| RTE score | 0.2947 | 10 | 25 | 48 |
| ICEBERG | 0.3127 | 10 | 28 | 47 |
| GLACIER | 0.4283 | 15 | 35 | 52 |
| My five-score blend | 0.4696 | 19 | 34 | 54 |
| Blend + GLACIER + ICEBERG | **0.5059** | **20** | **36** | **55** |

Hit columns count molecules. My five scores came from the writer, two fingerprint models, the RTE and a forward fragment predictor. I combined their ranks. This experiment was separate from the three-judge comparison.

One fingerprint model drew on [Ahmed Berat Özer’s architecture](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models) and [Dmitrii Gluzdov’s training recipe](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet). I trained my own weights for it.

### The most useful result was where they disagreed

My five-score blend put four more answers first than GLACIER alone. GLACIER had one more top-five hit. The paired MRR difference was **+0.0413 ± 0.0617**. The gap was smaller than one standard error. I was comparing an ensemble with a single model, and I couldn’t rule out training overlap for the pretrained models.

| Rank-one result | GLACIER correct | GLACIER missed | Total |
| --- | ---: | ---: | ---: |
| My blend correct | 7 | 12 | 19 |
| My blend missed | 8 | 29 | 37 |
| Total | 15 | 41 | 56 |

Only seven first-place hits overlapped. On eight molecules, GLACIER ranked the answer first when my blend missed the top spot. Those were the cases I hoped to recover.

Adding both forward models to the blend gave the highest observed MRR. It gained four first places and lost three against the original blend. Since I added two models at once, I can’t attribute that change to GLACIER alone.

## 8. The second pick I wish I’d made

I submitted S109 on December 11 and both of my final picks on December 14. S118 used two extra judges late to reconsider the retrieval leader when library evidence was weak. S119 applied them across the combined shortlist. S109 was the one-pool alternative.

| Submission | Public | Private | Final selection |
| --- | ---: | ---: | --- |
| S119 · two branches, three judges | 0.475 | 0.455 | Selected, counted |
| S118 · late retrieval check | 0.474 | 0.450 | Selected |
| S109 · one candidate pool | 0.467 | **0.483** | Unselected |

S109 trailed S118 by 0.007 publicly. Privately, it beat my best selected entry by **0.028 MRR@25**. On the [private leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard), second scored 0.486 and third scored 0.473. Holding the rest of the board fixed, 0.483 would have placed third. S109 received no official rank. I finished sixth.

### Why I’m still happy I picked S119

I grouped validation by molecular connectivity, developed on folds 0–2 and compared local versions of the pipelines on folds 3–4. The tests covered held-out reference sources, database retrieval without a matching spectrum, and cases where the structure was absent from the search space.

In a post-competition comparison across seven conditions, S119 scored **0.6632** against **0.6424** for S109. The difference was **+0.0208 ± 0.0077 MRR@25**, with one paired standard error clustered by the 445 molecules behind 874 equally weighted evaluations. About 79% of that advantage came from cases where only one list contained the answer. I didn’t know the hidden mix.

The public scores could also be misleading. My highest public score came from S80, where I added my own reranking to [Ahmed Berat Özer’s v4b model](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models). It scored **0.513 public and 0.359 private**. I only learned the size of that gap after the deadline.

### What I knew before the deadline

Both selected entries shared all 12 neural weight files. I compared S118 and S119 ranking replays with S109’s end-to-end predictions on 1,344 development cases. The last column counts distinct molecules on which the alternative got first place right and S119 didn’t.

| Partner for S119 | Same first guess as S119 | Unique first-place recoveries |
| --- | ---: | ---: |
| S118 · selected | 98.1% | 2 |
| S109 · unselected | 72.8% | **42** |

I knew about that overlap. I’d tuned extensively on those folds, and the pools differed. I couldn’t know S109 would win privately. But I’d kept FP4 alongside WR1 because each found molecules the other missed. When it came to choosing a second submission, I had the same evidence in front of me.

**For my second slot, which competitive model gets different molecules right when my first choice fails?**

## 9. Training, checks and code

I came up with the key ideas for this solution. I used **Gemini Neon** and **OpenAI GPT Astra 6.3** to write and test the code.

As I watched my submissions come in, I kept worrying that I was overfitting to the public leaderboard. Neon wasn’t convinced. On that particular question, I trusted Astra’s judgment more. Neon was especially good at spotting loopholes in my validation logic and helping me fix them in code. I’d recommend both.

### What I trained and how I checked it

I trained the models in S109 and S119 myself. Both used a structure-only prior that I trained before adding the spectral inputs. Neither entry used third-party pretrained checkpoints. I grouped validation by tautomer-normalized connectivity and applied exclusions to training examples, hard negatives and structure-only inputs. I left precursor mass error out of public-library evaluations to avoid shortcuts tied to the source.

One early retrieval check deserves a caveat. The initial peak model had seen some tautomer relatives. On 1,205 development molecules I measured the fraction of rivals ranked below the correct structure, counting ties as half and averaging by molecule. These are local pairwise comparisons, separate from MRR@25.

| Retrieval score | All rivals (1,205) | PubChem (1,145) |
| --- | ---: | ---: |
| RTE cosine alone | 79.3% | 82.7% |
| Fingerprint score + fragment rule | 82.9% | 85.3% |
| RTE cosine + learned fragment score | **84.4%** | **87.4%** |
| Full RTE + separate fingerprint score | 85.9% | 89.1% |

The full RTE beat the fingerprint-plus-rule baseline by **1.52 ± 0.58 percentage points** on the full panel, with one paired standard error. The learned one-bond term here is separate from the forward spectrum prediction in section 4.

### Reproducing the entries

My offline Kaggle notebooks used two T4 GPUs. The short previews projected about 3.1 hours for S119 and 2.9 hours for S109. I also checked both frozen pipelines on all 400 visible molecules. Each produced 25 different connectivity keys per molecule. Those checks can’t establish hidden-set accuracy.

The [public repository](https://github.com/machalx/casmi26-reproduction) includes [training recipes](https://github.com/machalx/casmi26-reproduction/blob/main/training-guide.txt), [verification results](https://github.com/machalx/casmi26-reproduction/blob/main/manifests/verification.json) and guides to the [Writer](https://github.com/machalx/casmi26-reproduction/blob/main/docs/writer.md), [fragment generator](https://github.com/machalx/casmi26-reproduction/blob/main/docs/fragment-generator.md), [Judge](https://github.com/machalx/casmi26-reproduction/blob/main/docs/judge.md) and [RTE](https://github.com/machalx/casmi26-reproduction/blob/main/docs/rte.md). The [MIT licence](https://github.com/machalx/casmi26-reproduction/blob/main/LICENSE) covers code and documentation. Competition data, external datasets and weights require separate access. The full training sequence hasn’t been independently rerun end to end.

### Data and acknowledgments

I audited external spectral sources and excluded NIST-derived and unlicensed imports, including GNPS-NIST14-MATCHES, BMDMS-NP, SUMNER and BIRMINGHAM.

I used the competition data, [COCONUT](https://doi.org/10.1093/nar/gkae1063) (Chandrasekhar et al.), [PubChem](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) and [PubChemLite](https://doi.org/10.5281/zenodo.17205446) (Schymanski et al.). Reference sources included [Enveda-180](https://zenodo.org/records/21346580) (Krettler, Kind, Healey et al.), [MSnLib](https://doi.org/10.1038/s41592-025-02813-0) (Brungs et al.), [GNPS](https://external.gnps2.org/gnpslibrary), [MoNA](https://mona.fiehnlab.ucdavis.edu/), [MassBank](https://github.com/MassBank/MassBank-data/releases/tag/2026.11), [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) (Bushuiev et al.) and predicted spectra from [LOTUS/ISDB](https://doi.org/10.5281/zenodo.14887271) (Allard, Bisson and Rutz). Thank you to the researchers and laboratories who contributed the reference spectra.