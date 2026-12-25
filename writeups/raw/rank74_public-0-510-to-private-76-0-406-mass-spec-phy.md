<!-- rank: 74 | team: Hawksartelier | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/public-0-510-to-private-76-0-406-mass-spec-phy -->
# Public 0.510 to Private #76 (0.406): Mass Spec Physics (+2,762 Shakeup)

**Companion Public Kaggle Notebook (Interactive Code & Charts):** [CASMI 2026 #76 Silver (+2,762): 0.510 Solution](https://www.kaggle.com/code/satyapb2002/casmi-2026-76-silver-2-762-0-510-solution)

![How We Identified Unknown Molecules from Mass Spectra](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2573684%2F630582c3fe1063c1d5df8429c8432e33%2Ffig1_architecture_card.png?generation=1797304614503723&alt=media)

## 1. Overview

Think of tandem mass spectrometry (`MS/MS`) like weighing a hidden Lego model, dropping it on the floor, and weighing the broken pieces. For each unknown natural product in **Enveda CASMI 2026**, the instrument gave `1` to `9` fragmentation scans (`Bruker timsTOF`), and we had to submit a ranked list of `25` candidate chemical structures (`SMILES`). Scoring used Mean Reciprocal Rank (`MRR@25`): `1.0` point for putting the right molecule at Rank 1, `0.5` for Rank 2, `1/k` for Rank `k <= 25`, and `0` if missed.

Before the deadline, over a thousand teams sat tied around a `0.532` public notebook on the `125`-molecule public leaderboard (`31%` of test). Our clean scaffold-split submission stood at **`0.510` Public (`~#2,838`)**. When the `275` hidden private molecules (`69%` of test) were revealed, the `0.532` public cluster dropped to **`0.370`** (outside medals), while our `0.510` pipeline scored **`0.406` Private** — jumping **`+2,762` places to `#76 / 7,425` (Silver Medal, top `1.0%`)**.

Early on, we noticed that trying smarter neural networks on a fixed list of `25` candidates barely moved unseen accuracy (`~0.365` Private): no model can promote the right answer if it never made the list. Shifting our effort to five plain ideas drove the climb to `#76`:

1. **Pin down true neutral weight across scans**: Combine all `1-9` scans of a molecule across `43` attached ion types (including sodium, ammonium, and two-molecule dimers) with a smooth `3 ppm` bell-curve mass score.
2. **Search four complementary candidate pools**: Pull candidates from a `435k` biological/natural-product collection, `105M` PubChem structures, close chemical neighbors of known library spectra, and `483k` predicted one-step natural derivatives.
3. **Stop wasting slots on hidden twins**: Strip 3D mirror-image tags *before* collapsing proton-shifted tautomers in `RDKit`, reclaiming over half of raw top-25 slots.
4. **Model how bonds actually break**: Combine reverse models (*spectrum &rarr; chemical fingerprint*) with forward physics models (*molecule &rarr; simulated 2-step bond breaks and ring rearrangements*), side-by-side isomer rankers, and four independent `CC0` physics scorers.
5. **Protect Rank 1**: Lock obvious library matches, re-sort Ranks `2-25` freely, and only replace Rank 1 when `14` out of `15` model families across independent codebases agree.

---

## 2. Four Things the Data Taught Us

Looking closely at the `2.54 million` training spectra (`274k` unique molecules) and `1,213` test scans (`400` molecules, median `3` scans per molecule, `24%` measured in both positive and negative charge modes) shaped every decision we made.

![Data Insights and Private Leaderboard Shakeup](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2573684%2F54b3d65aca989cf30c1b260a8d8e693d%2Ffig3_data_and_shakeup_forensics.png?generation=1797304729194425&alt=media)

- **Weight alone hits an isomer wall (`83.4%` same-formula misses)**: The instrument measures weight within `5` parts per million (`ppm`), so `0%` of our top-slot misses were large weight errors. Instead, **`83.4%`** had the *exact same atoms* wired together differently (constitutional isomers — `90%` of training molecules have at least one same-formula twin, with a median of `20`), and **`16.6%`** were different formulas that happen to weigh almost the exact same (`<= 20 ppm`).
- **Over half of raw PubChem hits are duplicates in disguise (`52.5%` wasted slots)**: The official scorer treats 3D mirror images (stereoisomers) and fast proton shifts (tautomers, like keto-enol pairs) as the **exact same molecule**. A raw mass search in PubChem wastes an average of **`13` out of `25` slots (`52.5%`)** repeating disguised versions of molecules already higher in your list.
- **Hitchhiker ions change how a molecule breaks (`13.3%` dimers and multicharged ions)**: Roughly one in seven spectra is not a simple protonated molecule, but two identical molecules stuck together (`[2M+Na]+`, `[2M+H]+`) or carrying two charges (`[M+2H]2+`). Fragile attachments like ammonium (`[M+NH4]+`) fall off immediately and break cleanly like `[M+H]+`, whereas sodium (`[M+Na]+`) holds onto the electric charge and suppresses backbone breakage.
- **Negative-charge scans are noisy (`13.6%` vs `55.3%`), and `39%` of test molecules are brand new**: Molecules measured *only* in negative mode (`[M-H]-`) produce fewer helpful fragments, dropping baseline top-1 accuracy from `55.3%` to `13.6%`. Meanwhile, only about `16%` of test molecules exist in spectral libraries; `45%` sit in biological databases or PubChem without reference spectra, and `39%` are novel natural products absent from standard catalogs.

---

## 3. Finding Better Candidates (Without Wasting Slots)

To cover known compounds, rare metabolites, and brand-new natural products at the same time, we built each molecule's candidate pool from four sources:

- **Natural & biological structures first (`435k` bio-pool)**: A fingerprint-prediction network retrieves biogenic scaffolds before touching industrial synthetic chemicals in PubChem.
- **Fast `105M`-compound exact-mass search**: A sorted monoisotopic PubChem index searches within `<= 6 ppm` in microseconds, weighted by a smooth `3.0 ppm` Gaussian bell curve so a `0.8 ppm` weight match naturally outranks an accidental `5.5 ppm` coincidence.
- **Chemical neighbors & virtual natural products (`483k` derivatives)**: Because novel natural products are usually one biochemical tweak away from a known scaffold, we take the top `12` closest library spectra and generate single-step natural modifications (adding or removing `-CH2`, `-OH`, a sugar ring, or an acetyl group).
- **Order-matters deduplication in `RDKit`**: Before ranking, we run `Chem.RemoveStereochemistry(mol)` **first** and `TautomerEnumerator(200, 200)` **second**. Doing tautomer collapse *before* removing 3D stereo tags misses chiral keto-enols and multi-keto polyketides; stripping stereo first matched the competition scorer `100%` and guaranteed all `25` submitted guesses were genuinely distinct answers.

---

## 4. Main Score Drivers: Telling Twin Isomers Apart

Once `30` candidate isomers share the exact same chemical formula, their weights are identical to infinity decimal places. The only way to tell them apart is to model which bonds snap.

![Main Score Drivers](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2573684%2Fae140df90e9a112b26332cc59cd9b39c%2Ffig2_score_drivers_waterfall.png?generation=1797304656658126&alt=media)

- **Checking both directions (Spectrum &harr; Molecule)**: Reverse neural encoders look at the experimental peaks and predict which chemical substructures must be present. Forward fragmentation models do the reverse: they take each candidate structure, predict where its bonds will break at `20/40/60 eV`, and check how much of the real spectrum's peak intensity is explained.
- **Two-step breaks and ring rearrangements (`85%` &rarr; `91%` peak coverage)**: Many natural products do not stop after one bond snaps — a broken piece fractures a second time, or a ring undergoes a hydrogen shift before splitting (such as dehydration or Retro-Diels-Alder cleavage). Teaching our forward models two-step cleavage chains and `20` common rearrangement patterns lifted explained fragment intensity on unseen molecules from `85.4%` to `91.3%`.
- **Comparing candidates side by side + independent model diversity**: Set-ranking transformers look at all candidate isomers for a molecule *together* so tiny peak differences separate close positional twins. Pruning slower older models kept our `75`-model scaffold-split ensemble within a clean `7.0-hour` single-T4 GPU budget (`100%` of test molecules scored with zero timeouts), and blending `78 / 22` with `4` independently trained open `CC0` physics models cut single-codebase blind spots.

---

## 5. Protecting Rank 1

Because `MRR@25` gives `1.00` for Rank 1 and `0.50` for Rank 2, accidentally knocking one right answer from Rank 1 down to Rank 2 costs `-0.50` — wiping out four mid-list improvements from Rank 5 to Rank 3 (`+0.13` each). Three simple guardrails kept our top slot safe:

1. **Lock obvious library twins (`>= 0.90` cosine)**: When a known library spectrum matches almost peak-for-peak (`64` test molecules), we leave Rank 1 untouched.
2. **Fair scoring for newly added candidates on Ranks `2-25`**: Newly discovered analog candidates don't have scores from every earlier model stage. Instead of filling missing scores with zeros (which unfairly pushes new candidates down), we normalize each candidate strictly across the models that actually evaluated it.
3. **Near-unanimous agreement to change Rank 1 (`14 / 15` model families)**: We only let a challenger take Rank 1 if at least `14` out of `15` distinct model families across *both* independent codebases score it above every other candidate — with an extra confidence floor on noisy negative-only `[M-H]-` scans, and a hard cap of at most `3` tail slots (`Ranks 23-25`) for long-shot rescues.

---

## 6. Why `0.510` Beat `0.532` (+ Companion Notebook)

With roughly `125` molecules on the Public Leaderboard, flipping just four Rank-1 predictions shifts the public score by `0.016`. Over a thousand submissions tuned tightly to `0.532` on that small public slice fell `-0.162` to `0.370` on the `275` hidden private molecules. Training every neural model on **Murcko-scaffold splits** (so no chemical backbone in validation ever appeared in training) and using our two final submission picks as a balanced pair — one public hedge plus our cleanest scaffold-split physics ensemble — turned `#2,838` Public into `#76` Private.

To make every piece easy to explore hands-on, our self-contained **[Companion Showcase Notebook](https://www.kaggle.com/code/satyapb2002/casmi-2026-76-silver-2-762-0-510-solution)** (`< 15s` on Kaggle CPU) walks through live `test.parquet` dual-polarity mirror spectra, executable `RDKit` stereo-first tautomer cleanup, `3 ppm` Gaussian mass scoring, and a clean Python implementation of our Rank-1 guarded fusion.