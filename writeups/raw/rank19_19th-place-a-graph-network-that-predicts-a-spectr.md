<!-- rank: 19 | team: aleksandr3312 | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/19th-place-a-graph-network-that-predicts-a-spectr -->
## Acknowledgements

Thank you to Enveda and Kaggle for hosting CASMI 2026, and to the community for the open datasets and useful discussions. Structural chemistry is something I had almost completely forgotten since my uni years, so this was a good chance to look at it again through the prism of AI agents and an ML approach.

## How it works

In short, for every unknown molecule my system takes each known structure of the right mass and asks a question: if this were the answer, what would its spectrum look like? The structures whose predicted spectra fit the measured peaks go to the top of the candidates' "leaderboard".

The predicting part is done by graph networks. As an architectural choice they are "organically" close to the nature of the problem: a molecule already is a graph. Aside from that, my results showed that adding learnable activation curves inside them (Physical KAN, or PhysKAN) could slightly improve generalization.

## Setup

Every network was trained from scratch on the competition file and about 760,000 open library spectra.

![How one query is answered](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3756151%2F8a662b2c8808a216764f332f10532a6b%2Ffig1_pipeline.png?generation=1797517773043443&alt=media)

Steps 2 to 4 are the models, the core of the pipeline: all three families read the molecule as a graph of atoms and bonds. Steps 1 and 5 are the method around them.

### 1. Search by mass

Initially, every PubChem or natural-product structure within ±12 ppm of the neutral mass is a candidate: usually several thousand, mostly isomers. Fast models score them all and pass on up to 500.

### 2. Predict the spectrum

The "forward" model takes a candidate and returns its spectrum. I tried many ways to "tokenize" the structure (the molecule as SMILES text, BPE-like pieces and some others), but too often they ended in "memorizing" structures instead of generalizing. The final choice was to read the molecule as a graph: atoms are nodes, bonds are edges.

Technically it is a GNN with a graph transformer on top. Each atom starts from its chemical features: element, charge, hydrogens, ring membership, hybridization. Five message-passing layers (GINE) let it collect information from its bonded neighbours, so it learns its local surroundings. Then six attention layers let every atom see every other atom, with a learned bias for the number of bonds between them (the Graphormer idea). The adduct and the collision energy enter as one extra token.

![How the forward network reads one molecule](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3756151%2F4fe91252b576ad7093bb504e57673842%2Ffig5_model.png?generation=1797517785547412&alt=media)

- **Peaks come from fragments.** Code "cuts" the candidate's bonds and lists up to 320 fragments, each in 20 ion types, so every possible peak has an exact mass before the network runs. Then the network sets the heights: it basically describes each fragment by the atoms it keeps, the atoms it loses and the atoms at the cut, and four more attention layers let the fragments exchange information.
- **Trained to tell isomers apart.** Half of the loss fits the measured spectrum. The other half ranks the true molecule against up to 15 decoys with the same formula or almost the same mass.
- **Learnable activations (PhysKAN).** A Kolmogorov–Arnold network replaces fixed activation functions with small learned curves. I used the idea in three places where the input has a physical meaning: the activation on a message depends on the type of bond it travels along, one curve reads the cost of the cut, and seven read the fragment itself (mass, share of the molecule, atom counts). Every correction starts at zero, so training begins from the standard network.

![What the learnable curves look like after training](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3756151%2Fdfa92393cd59c18c7dbd5b6cd3d872f9%2Ffig4_curves.png?generation=1797517795060446&alt=media)

The shapes above come from a 7M test model trained with the curves from the first step. The best of three such variants scored 0.299 on my 936 validation queries against 0.289 without curves.

### 3. Compare directly

The second family keeps the graph network and skips the predicted spectrum: measured peaks and the candidate's fragments attend to each other, and the network returns one number, how well this molecule explains this spectrum.

### 4. Use related molecules

The third family is the same graph network with a "hint": the measured spectra of up to three similar library molecules, aligned with the candidate atom by atom.

### 5. Combine, and protect the first answer

By this step every candidate has a score from each model family, and every family has its own scale. So inside one query I bring the scores to a common scale and add them up, each family with its own weight. Two more things go on top. The first is spectral networking, an idea from the public notebooks: if two test spectra look alike, their molecules are probably relatives, so a candidate gets a bonus for resembling the best candidates of the "neighbour" query. The second is what the databases already know: a candidate listed in a natural-product database is a more likely answer, and, at a small weight, so is one that many databases, papers and patents mention (the popularity prior).

Tautomers count as one molecule, so I merge them. The top two swap only when at least five of six model families vote for it (sorry for the "it just works" principle).

## What validation said, and what the leaderboard said

The validation is 1,365 molecules that no model saw in training; most numbers here are on its main subpart, consisting of 936 samples. The final system scores 0.72 on the 936 and 0.41 on its hardest subsample of 232, whose answers are in none of my natural-product databases. The leaderboard gave 0.46 public and 0.44 private: the hidden test seemed to behave like my hardest slice.

| Change in MRR@25 | Kind | Validation (936) | Public | Private |
| --- | --- | ---: | ---: | ---: |
| First forward models | model | +0.106 | +0.048 | +0.069 |
| Fast models scan the whole PubChem window | method | +0.033 (hardest 232) | +0.008 | +0.013 |
| Second generation: graph forward model, direct comparison | model | +0.013 | 0.000 | −0.006 |
| Popularity prior at a small weight; also 320 fragments, related molecules, tautomer merging | method | +0.007 (prior +0.006) | +0.016 | +0.027 |

## What did not work

- **Writing the molecule.** A spectrum-to-SMILES "machine translator" scored 0.48–0.60 on held-out molecules from the same source as the training data, but only about 0.25 on the leaderboard. I never managed to get past this: strong memorization, weak generalization, the same story as with the text inputs above. So the final system only searches and cannot find a molecule that it is not "acquainted" with; I think that is most of the gap to the top.
- **Distilling the forward models into an "inverse" one.** An inverse model goes the opposite way: it reads the spectrum and scores a structure directly, without predicting any peaks. The forward networks simulated spectra for about 400k natural products that have no measured ones, and the inverse model learned from them. Alone it got better every round: its MRR among same-formula candidates on my validation went from 0.186 to 0.251. In the full system it added only 0.002, because its teacher was already in the ensemble.

## The two final picks

There was a lot of useful stuff in the public notebooks, as they were my intro into the topic, actually.

But I got a bit suspicious about their scores. The public leaderboard is only about 125 molecules, so one answer moving to first place is worth 0.008, and many of the public improvements were gains of a few thousandths measured on that same leaderboard.  Out of curiosity, I tried to follow two tracks: my own solution, and the best public notebook with my models on top.

![Public vs private MRR@25 for all 57 scored submissions](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3756151%2F9bf0504be74835ed65af300d386a8376%2Ffig2_public_private.png?generation=1797517804068904&alt=media)

## Code

Like many other teams, I used a multi-agent setup. What worked best for me: Gemini 4 Neon as a deep research assistant, and Claude Fable 5.2 as an easy-to-interpret and meticulous "foreman". My part was the general ideas, the research direction, looking for low-hanging misinterpretations and deciding what to trust.

Code is here: [github.com/algapchenko/casmi26-sysv3](https://github.com/algapchenko/casmi26-sysv3).