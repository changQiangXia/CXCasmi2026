<!-- rank: 8 | team: DrHB | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/8th-place-solution-i-became-a-kaggle-grandmaster -->
# 8th Place Solution: I Became a Kaggle Grandmaster. Thank You.

When I started on Kaggle ten years ago, I didn’t know how to code or what machine learning was. I learned by copying other people’s notebooks, running them, and trying to understand why they worked. To everyone who shared a notebook or took the time to explain an idea in the forums, thank you. And to all my former teammates: I learned so much from working with you, and this milestone means more because I get to share it with you.

Even with 10 gold medals, I wasn’t sure how I’d do on my own. Competing solo can be lonely. When an experiment fails or you have to pick a final submission, there’s no teammate to talk it through with. I have a lot of respect for anyone who’s earned a solo gold or won a competition on their own. I appreciate what that takes even more now.

CASMI was my first time going solo. I finished **8th, earned solo gold, and became a Kaggle Competition Grandmaster**. It took me ten years to get here, and this one means a lot to me. Thank you to the Kaggle community for teaching me so much along the way, and to Enveda and Kaggle for putting together such a tough competition.

I’ll keep this write-up short. The repo has the code and both frozen submission notebooks, so you can point a coding agent at either one to trace the implementation. I kept the animations in the [interactive walkthrough](https://drhb.github.io/blog/posts/casmi-2026/), where you can step through the model, and put the main ideas here.

My final submission scored **0.453 private MRR@25** in **7h 33m on one T4**. Here are the two problems I worked on.

## 1. Build a CV I could trust

I spent most of the competition figuring out how to build a CV I could trust. I saw the public scores, but I didn’t use them to decide what to keep. One molecule could move the public score by nearly **0.008**, and that single number couldn’t tell me whether a change helped library matching, catalogue retrieval, or generation. I wanted to see where it helped and what it broke.

I built seven local panels covering **4,449 queries**. Three represented the main cases: a reference spectrum exists, the structure is in a catalogue but has no reference spectrum, or the structure is uncatalogued. The other four tested drug-like compounds, timsTOF natural products, misleading library matches, and large uncatalogued natural products. I grouped molecules by Murcko scaffold and canonical tautomer connectivity before creating four folds, then tuned the rankers and gate on out-of-fold predictions.

The final gate scored **0.9288 / 0.6874 / 0.2692 MRR@25** on the three main panels, respectively. A more aggressive gate reached **0.508 public**, but local CV showed it was pushing correct catalogue matches down. I kept the **0.506 public** version instead. On private, it scored **0.453 vs. 0.441**.

## 2. Building a graph transformer to simulate MS/MS spectra

The competition asked us to work backward from a measured spectrum to a molecular structure. My plan was to use retrieval and generation to build a shortlist, then run the problem in the other direction: predict what each candidate’s spectrum should look like and check it against the measurement.

1. **Pretrain on chemistry.** Train a compact generator on **91 million structures** to reconstruct molecules from formula, exact mass, and molecular fingerprints. This stage needs no paired spectra.
2. **Connect spectra to the generator.** Use paired data to condition the pretrained generator on measured spectra so it can propose structures beyond the catalogue. In parallel, test direct alignment between spectrum and molecule embeddings as a way to score candidates.
3. **Build the shortlist.** Search spectral libraries for direct matches, use predicted formulas and fingerprints to retrieve catalogue structures, and add generated candidates for molecules the catalogue might be missing.
4. **Simulate, compare, and rank.** Predict an MS/MS spectrum for each shortlisted structure, compare the candidates jointly, and promote a generated candidate to rank one only when the catalogue evidence is weak.

**PathDAG** makes that last stage possible. A bond-aware graph transformer encodes the molecule, and a fragmentation DAG represents the different ways it can break apart. A second stack passes messages between fragment states and attends back to the original atoms, so the model can score a cleavage in its molecular context.

**PathFlow** is the Markov-style part. Start with the intact ion and propagate learned transition weights through the cleavage graph. At each step, the next transition depends on the current fragment state. If cutting bond A then B or bond B then A leads to the same fragment, the two routes contribute to the same node. PathFlow sums their contributions in log space, so the routes reinforce one fragment prediction instead of producing duplicate peaks. The same graph can be reused to predict spectra at several collision energies when the scan doesn’t specify one.

I also trained against same-formula distractors. Two isomers can share most of their peaks, so matching the overall spectrum isn’t enough if the wrong isomer still scores higher.

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F991320%2F77dcf9a3bd91208a0be9baa715d7d2ca%2Fpathdag-light.png?generation=1797545940047354&amp;alt=media" alt="PathDAG architecture, illustrated with caffeine" width="450">

*PathDAG architecture, illustrated with caffeine. The mirror plot is schematic.*

[See PathDAG simulate the spectrum of caffeine](https://drhb.github.io/blog/posts/casmi-2026/#simulate).

**SpecSet** takes those predicted spectra and compares the whole shortlist on a candidate-by-peak grid. A small axial transformer attends along both axes: across peaks for one candidate, and across candidates for the same peak. That helps it focus on peaks that split close isomers. It also sees predicted-but-unobserved peaks: if one candidate predicts a strong fragment where the measured spectrum is flat, that counts against it.

On the private leaderboard, forward simulation scored **0.365 MRR@25** versus **0.323** for embedding-based scoring. Adding **joint ranking and score blending** took it to **0.442**. The final gate, which decides when a generated structure should take rank one, brought it to **0.453**.

## After the competition

I rebuilt the two ideas for **MassSpecGym v1.5** rather than reusing the Kaggle checkpoints. **PathDAG** improved spectral fidelity under a matched MassSpecGym v1.5 protocol and outperformed other methods on selected external natural-product retrieval panels. **ARBITER-MS** improved mass-based retrieval over the reported MIST baseline, and its joint ranker improved top-1 accuracy using the same shortlists and simulated spectra. I’m sharing the papers, code, and released weights so others can build on them.

## Links

- [Interactive write-up](https://drhb.github.io/blog/posts/casmi-2026/)
- [Competition solution and code](https://github.com/DrHB/casmi26-8th-place-solution)
- Frozen submissions: [Apex notebook](https://github.com/DrHB/casmi26-8th-place-solution/blob/main/ensemble/casmi-v21-apex.ipynb) · [Fortress notebook](https://github.com/DrHB/casmi26-8th-place-solution/blob/main/ensemble/casmi-v21-fortress.ipynb)
- PathDAG: [Paper](https://github.com/DrHB/PathDAG/blob/main/paper/PathDAG.pdf) · [Code](https://github.com/DrHB/PathDAG) · [Weights](https://huggingface.co/Asimo/PathDAG)
- ARBITER-MS: [Paper](https://github.com/DrHB/ARBITER-MS/blob/main/paper/ARBITER-MS.pdf) · [Code](https://github.com/DrHB/ARBITER-MS) · [Weights](https://huggingface.co/Asimo/ARBITER-MS)