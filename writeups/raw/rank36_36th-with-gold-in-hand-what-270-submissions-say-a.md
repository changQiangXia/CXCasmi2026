<!-- rank: 36 | team: Oleksandr Parfionov | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/36th-with-gold-in-hand-what-270-submissions-say-a -->
# 36th with gold in hand: what 270 submissions say about tuning on 125 molecules

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3119554%2F65ad93a1329d0c3e334cb69589fc83e1%2Fcasmi_banner.png?generation=1797442371404493&alt=media)

Congratulations to the winners, and thank you to Enveda and Kaggle for an unusual and genuinely hard problem. Reading the top write-ups, the common thread is clear: build your own models, validate them properly, and trust that validation over the public board. I did the first two and failed at the third. This post is about both halves, with the numbers, because I think the numbers are more useful than another "trust your CV".

**Result:** 36th of 7,425, private 0.420 (silver). Gold was 0.433.

**Best private submission I had:** 0.440, which would have been 16th, is my own pipeline from October 19, and I closed it myself.

## Part 1: my own pipeline

The goal from the start was a pipeline built from my own models, with public work used as material, not as the frame. For each test molecule:

1. **Candidates.** Neutral mass from precursor m/z and adduct; structures within the mass window from COCONUT and PubChem; library spectra from the training data; an analog search for near neighbours.
2. **A retrieval model.** A contrastive spectrum-to-structure transformer (about 39M parameters). The key change: 40% of its training rows are *simulated* spectra, produced by my own forward model for about 450k COCONUT structures with no real spectra plus about 420k PubChem isomers of them. On held-out natural products this raised the retriever alone from 0.416 to 0.519 MRR, and moved the public score of the full pipeline by +0.026.
3. **A forward model as the second stage.** A graph transformer that predicts, for each candidate, the intensity of every fragment composition that fits a peak (83% of training intensity gets a composition). Its cosine with the measured spectrum re-ranks the shortlist.
4. **Priors.** COCONUT membership (a learned soft version), how documented a structure is, and a penalty on candidates that already have reference spectra elsewhere (the hidden molecules mostly don't).
5. **The final piece, which I will call S24 after my own numbering:** the same pipeline plus ICEBERG and GLACIER (the MassSpecGym checkpoints) re-ranking each final list: their entropy similarity, standardised over the 60-candidate shortlist, added at weight 0.5 each.

S24 scored **0.467 public and 0.440 private**. The same pipeline without those two simulators scored 0.478 public and 0.428 private.

### What didn't work (measured, mostly against bars written before the run)

- **Generators for molecules in no database.** Three decoders of about 25M parameters each, trained on COCONUT 2022: one conditioned on the molecular formula, one on a COCONUT relative of the query, and one on that relative plus the spectrum, through the retrieval model's embedding. The relative-conditioned one writes the correct structure for 38% of held-out orphans (15% of ringed ones), but merged into the ranked list it adds +0.043 MRR on those molecules against a bar of +0.080. Ranking what the generator writes was the larger loss, not writing it. 2nd place's write-up shows what the scaled-up version of this looks like, and I think scale of simulated data was the gap.
- **A large generated library** (Tay et al. 2023, 68M unique structures) as a candidate source: covers 0% of the clean held-out set.
- **External libraries for the hidden natural products:** of CASMI 2022's 393 structures that are new to the training data, 2 have a spectrum in any other curated open source.
- **Contrastive fine-tuning of the forward model** on the isomers my own pipeline confuses: -0.004, 9 first places won and 13 lost.
- **DreaMS as the spectrum tower, FPNet as an extra term:** better retrievers alone, absorbed by the forward stage and priors inside the full pipeline.

## Part 2: how I lost it

### The rule that closed S24

Before S24 was scored I wrote down: *0.486 or more keeps the simulators, 0.474 or less closes them.* It came back 0.467, 0.011 under the version without them, which is about 1.4 molecules of the public set. The rule closed the line, and ICEBERG/GLACIER never went back into my pipeline.

On private it was +0.012 over that version. To be fair to the rule: +0.012 on about 275 private molecules is roughly 3 molecules, and does not prove the simulators were better either. What it does show is that **a 125-molecule public board cannot resolve a difference of that size**, and I closed a line on one anyway. My local check had been null on it too (clean set 0.758 to 0.754), so no signal I had favoured it. Some of this was luck. But the rule was mine.

### Two months of public gains that bought nothing

From mid-October I blended my own pipeline with the strongest public notebook stack. The blend line took most of my submissions:

| Family (public > 0.35) | Submissions | Mean public | Mean private | Best private | Mean public-private gap |
|---|---|---|---|---|---|
| My own pipeline | 44 | 0.474 | 0.421 | 0.440 | 0.053 |
| Blends with the public stack | 159 | 0.522 | 0.407 | 0.424 | 0.116 |

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3119554%2Ff227935587915be7fcbab3700d7d0568%2Fcasmi_fig_scatter.png?generation=1797442595224310&alt=media)

Along the chain of best public blends, from 0.482 on October 14 to 0.555 on December 13, **private never left 0.397 to 0.420**. My final picks were both blends: 0.555 public, 0.420 private.

One probe says it directly. Cutting every list to its first guess gives each half's rank-1 hit rate: the blend's was **0.519 on public and 0.324 on private**.

### The sweep that should have told me

The cleanest evidence was a sweep I ran myself, of how much weight my own pipeline gets in the blend:

| Own weight | 0.8 | 1.0 | 1.1 | 1.2 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Public | 0.511 | 0.522 | 0.527 | **0.528** | 0.511 | 0.497 |
| Private | 0.393 | 0.411 | 0.415 | 0.416 | 0.419 | **0.424** |

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3119554%2Fb0bae112bbe4fea13d4fb26950d604c9%2Fcasmi_fig_card.png?generation=1797442661227995&alt=media)

Public peaked at 1.2 and I tuned to it. Private kept rising to the end of the sweep: the more of the public stack I removed, the better it got. 3rd place describes the same shape in their 32ch to 80ch weighting.

### The board as a whole

From the final boards: of the public top 50, 6 finished in gold. The private top 24 had a median public rank of about 1,000; 1st place was around 2,450th on public. Among the 3,200+ teams at public 0.50 or above, public and private correlate at r = 0.33. More submissions did not help either. A stack built by accepting many +0.003 gains on 125 molecules is fitted to those molecules by construction, and the fit doesn't transfer. I knew that in principle: my own notes from October 8 say "+0.004 is noise on this test set". I tuned on deltas that size anyway.

## What I'd do differently

1. **Decide on local validation with pre-registered gates, and use the public board only as a veto** for something being clearly broken.
2. **Never close a research line on a public delta under about 0.02.**
3. **Judge any public component by what it does on my own held-out sets**, never by its board delta.
4. **Make the two final picks structurally different, and keep one that is entirely my own.** A pick from my own pipeline alone would have been at least 0.428 (32nd).
5. **Drop features that encode how well-known a molecule is**, however well they score locally, when the test chemistry is chosen to be obscure. (3rd place's point; I used documentation priors and never measured their cost on the hidden set.)

## A personal note

I won't pretend this didn't sting. I had a gold-scoring submission in October and talked myself out of it with a rule I wrote, then spent two months on a line that moved only the number I could see. The lesson cost a medal, and I'm writing it down in the hope that it saves someone else one.

Thanks again to the hosts, and congratulations to everyone who trusted their validation.