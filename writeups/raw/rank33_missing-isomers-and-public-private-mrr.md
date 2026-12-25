<!-- rank: 33 | team: Oikantik Basu | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/missing-isomers-and-public-private-mrr -->
# Finding missing isomers and the cost of choosing by public MRR

Our best public score was **0.561**. Four notebooks tied there. Our counted private score was **0.421**. Two versions we had set aside at 0.544 and 0.542 public both scored **0.438** privately.

The experiment I would repeat first is much smaller than our final ensemble. We took the same 207 development molecules and asked how often the correct structure was missing from the list before reranking.

## Searching beyond the first 25

We built on the public retrieval pipeline from ozertuu. Our earlier version could reorder its 25 guesses. The later version used the leading molecular formula to search for more structures in the candidate pool, PubChem and upstream proposals.

1. Keep the initial list and collect up to 250 candidates for the leading formula.
2. Use forward-spectrum and natural-product evidence to shortlist up to 12 challengers.
3. Rescore the shortlist alongside the original candidates. Admit at most five newcomers. In this stage, protect the leader at a library score of 0.78 or higher. Otherwise require a newcomer to beat the best original candidate by a margin of 0.25 in the combined score.
4. For evaluation, remove stereochemistry before tautomer canonicalization in RDKit 2026.03.3, then compare the first 14 characters of the InChIKey.

The formula constraint made the search affordable. It also meant that an incorrect leading formula could send the search in the wrong direction.

## What changed on the same 207 molecules

| Version | Local MRR@25 | Correct first | In top 25 | Public | Private |
| --- | ---: | ---: | ---: | ---: | ---: |
| v12, fixed list | 0.37190 | 60 | 123 | 0.540 | 0.404 |
| v16, expanded search | 0.41030 | 67 | 140 | 0.560 | 0.414 |
| v19, isomer scoring | 0.41531 | 68 | 140 | 0.561 | 0.421 |

Between v12 and v19, **19 correct structures entered the top 25 and two dropped out**. Of the original 60 correct leaders, 58 stayed first. Six answers moved from second to first, and four went from absent to first.

We gave an absent answer zero credit and split the change in reciprocal rank into two parts. Entries and exits contributed +0.03254 MRR. Changes in ordering among shared hits contributed +0.01087. That puts about 75% of the local gain on list membership. We cannot infer that fraction for the hidden competition data.

## Scoring close isomers

Our forward model represented fragments as related pieces of a molecular graph. When several valid fragment states could explain the same observed peak, we summed their predicted probabilities before taking the log. We also used a modified-cosine nearest-neighbor score with a confidence gate.

For the isomer model, we fine-tuned a 32-state decoder with a contrastive objective alongside the spectrum loss. The sampler paired the correct structure with three alternatives, first looking in a 0.5 mDa mass bucket and then widening to 0.025 Da if necessary. In v19, the graph model received a weight of 0.75, the 32-state model 0.375 and the isomer model 0.375 within this part of the ensemble.

## What the leaderboard reversal taught us

The improvement from v16 to v19 was fragile. Removing the three largest local gains changed the MRR difference from +0.00501 to -0.00064. We had also used this panel repeatedly, so it was a development set.

The two unselected 0.438 runs rescored up to 112 primary candidates and used a second pass to bring back missing structures. Three other final-day variants scored only 0.352 to 0.358 privately. The variants differed in both scoring and execution settings. We could not establish the cause from the scores.

Next time I would reserve one selection for a different retrieval strategy that holds up on a separate evaluation set. I would also record how many queries reached each expensive stage in a full-size offline run. A valid output file alone cannot answer that question.

Thanks to Enveda, the CASMI organizers and the contributors who shared their work, including ozertuu, sanpier, taeyangg4, dmitriigluzdov, jnliang, bgunshui, ishankarnick and samartalwar. We used AI tools for coding, analysis and writing.