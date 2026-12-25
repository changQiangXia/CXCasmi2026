<!-- rank: 42 | team: istinetz | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/42nd-place-de-novo-engine -->
# [42nd place] De-novo engine

I noticed that all other writeups focused on retrieval, matching and reranking. However, we put in a lot of effort in a de-novo engine, which I think was a pretty neat idea, and also some cool visualizations came out of it :) Enjoy!

## 1. How to even begin?

Each gap between peaks in the spectrum can be considered a possible chemical formula. Some of them are very obvious — the mass of CO, H2O, etc. Some are less so. We can connect some peaks with the possible chemical interpretation of the gaps — and we get a graph, where each node is a peak, and the gaps we understand become edges in a graph. We use this graph to create a message-passing neural network, which is a thing that exists and not innovative by itself. We also combine several spectra at once. We use this message-passing network to create an *encoded state* of the combined spectra, then we use various heads, including fingerprint, chemical formula, and the de-novo formula predictor, to train the whole thing.

![2D Spectrum & Mass-Gap Arcs to 3D Multi-Spectrum Message Passing](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4607251%2Ff1ab8662d8accd70d30d036f0e150e41%2Fmpnn_3d.webp?generation=1797605548234190&alt=media)

*Real `timsTOF` spectra of a single test molecule stacked in 3D perspective: `[M+H]+ 20 eV` (front), `[M+H]+ 20–60 eV` ramp (middle), and `[M-H]- 40 eV` (back), plotted at their true m/z positions and relative intensities. Gold arcs mark direct 1-term neutral losses; blue arcs & dashed bridges connect multi-term gaps and aligned ions across adjacent slices.*

## 2. Subgraph Tokens, Not SMILES Strings

Most of the generative models papers I found try to generate SMILES or SAFE strings. The benefit of that is that you can generate them much like any string, and treat them like a language generation task, which is well understood. I have the intuition that this is inefficient—a string representation of a molecule has several downsides (see below).

![
Why SMILES Spelling Is Brittle](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4607251%2F6ed271d346f12ba70088b695abcab6c7%2Fsmiles_brittle.png?generation=1797605508636659&alt=media)

Instead, we opted to use "subgraph tokens"—small fragments of molecules that occur often across many molecules. A dictionary of 1,024 tokens was built using a BPE-like algorithm plus adding some ring tokens. Here's what some of them look like:

![Sample of 36 Subgraph Tokens](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4607251%2F1253682133584556cc7d2a6a00630870%2Fsubgraph_vocab_9x4.png?generation=1797605620218753&alt=media)

The model begins by choosing a token, then iteratively chooses the next token and bonds, given a current half-built state and the spectra, repeating until we hit the target precursor weight. We used a modified beam search to traverse the possibilities.

![.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4607251%2Fd8335d6a4451f8e658dc1d25b9580e1a%2Ftoken_assembly_single.gif?generation=1797605457547619&alt=media)

And here is how it looks like on a random sample of molecules:

![.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4607251%2Fba345fdb95c99b2c12867d259d9bbefc%2Ftoken_assembly_grid.gif?generation=1797588655147634&alt=media)

*First, watch one natural product assemble slowly with live mass-budget tracking and step-by-step commentary; then zoom out to watch 16 real held-out molecules assemble side-by-side against their ground-truth targets.*

## 3. Standalone De Novo Results

Evaluated strictly on held-out molecules with zero database lookup, zero retrieval, and zero post-hoc reranking—scoring tautomer-canonicalized connectivity (InChIKey first block) via beam search across all spectra of each molecule:

- **Unseen Spectra of Training Molecules (n = 130):** **0.411 MRR** — **66.2%** found in top-25, **33.1%** Top-1 exact match.
- **Novel Natural Products (n = 193):** **0.293 MRR** — **63.7%** found in top-25, **21.2%** Top-1 exact match.
- **Novel Molecules Found in Public Databases (n = 232):** **0.179 MRR** — **53.0%** found in top-25, **11.2%** Top-1 exact match.
- **Completely Novel Molecules Absent from Public Databases (n = 236):** **0.080 MRR** — **30.1%** found in top-25, **5.1%** Top-1 exact match.

Unfortunately, I could not measure the performance of the de-novo engine alone on the private leaderboard - we spent all submissions in the final days on tuning the combined pipeline.