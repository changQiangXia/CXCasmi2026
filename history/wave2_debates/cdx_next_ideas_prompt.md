You are collaborating with us as a ruthless, first-principles Kaggle Grandmaster & Mass Spectrometry expert in the final ~10.3 hours of `enveda-CASMI26-molecule-id-mass-spectra` (MRR@25 on hidden `timsTOF` natural products; hard deadline 2026-12-15 07:59 CST; current time 21:38 CST).

CRITICAL: Do NOT attempt to run shell commands (bwrap sandbox is disabled). All relevant code and facts are pasted verbatim below. Be brutally realistic, concrete, and anti-overfitting. Do NOT suggest ideas we already killed below!

=== USER'S DIRECT QUESTION ===
"Beyond just applying the clean `argmax(:nb)` candidate-universe bug fix in `scripts/build_wave2_nod2_nb.py`, what OTHER high-EV, genuinely non-overfit ideas do you have?"

=== CURRENT STATUS & HARD CONSTRAINTS ===
- Deadline: `07:59 CST` (last safe Commit push cutoff ~`01:00–01:30 CST`, i.e., ~3.5h left to experiment/verify/commit!).
- Remaining Scoring quota: **3 / 5** untouched (2 currently `PENDING`: `Sub 1 (0.75/0.90)` and `Sub 2 (0.80/0.50)`).
- Currently Pre-Committing (FREE, ETA ~21:55 CST): `P4 Full` (`0.80/0.50 + w38=1.0 + L3A(9.5) + L2_V11 + L3B_All5 + NegAcid + MT8`) & `P2 TightFull` (`0.75/0.90` same stack).
- Planned Round 2 Pre-Commit (~21:55 CST, FREE): `P3 SafePlus` (no `L3B`) + `B25 Full` (or whatever strongest orthogonal candidate emerges!).
- Zero-leakage rule: NEVER use NIST, NEVER touch `guard_*` (0/3 looks preserved), NEVER overfit `CLEAN_F0 (1,331 / 288 timsTOF)` residuals.
- Local compute: 1x RTX 4080 (32 GB VRAM, currently IDLE). Zero-upload preferred (existing green dataset `casmi26-s37-v12v14-bundle` + kernel `casmi26-s55-residual-repack-producer`), though a small delta upload takes ~90s if truly high EV.

=== ASSETS ALREADY MOUNTED IN LIVE KAGGLE RAM / `/kaggle/working` AT CELL 42 ===
1. Pure `0.532` control submission.csv (42/42 cells untouched) + intermediate files in `/kaggle/working`:
   - `frozen_candidate_evidence.parquet` (contains `library_max` and Engine 1 candidate evidence columns)
   - `submission_pre_apex_extlib.csv`, `submission_before_vt.csv`, `submission_before_agree.csv`, `submission_pre_e160.csv`
   - `analog_cands.json` (Cell 33 modified-cosine biotransformation analog scores)
   - `apex_extlib_audit.json`
2. In-RAM globals `_C2_E160_STATE` (all 6 upstream models on Base-25 across ALL `lm` molecules):
   - `_ice_out` (ICEBERG 2.1, positive-mode covered)
   - `_gl_out` (GLACIER, positive-mode + H1N1 proxy)
   - `_v10_out`, `_v9_out`, `_cp_out`, `_v11_out` (4 independent neural scorers on Base-25)
   - `_top25_by_mid`, `_ice_cands_by_mid`
3. Cell 41 (`NEON17` 12-arch R2-25 KEEP1 stack): currently NOT exported (keeping 42/42 untouched), but micro-invasive read-only SMILES-keyed export of `{sc, sig, sig_self}` (8 self-trained zero-leak models) is already written & byte-lossless verified if warranted.
4. Cell 42 models already loaded & scored on `prio_mids`:
   - `2x V12-XL` (forward frag), `1x V14-D3 (s42)` (depth-3 forward frag; 2nd seed `s137` exists on local disk `63 MB` — tested continuous MAD-z = `-0.0001` vs 1-seed), `2x S56-v2` (DreaMS peak-token dual cross-attention), `S38` (bi-encoder) & `S39` (DreaMS adapter) over `BioNP-547k` (`top_novel=12`), PLUS frozen `DreaMS` SSL backbone (`hp, hf` embeddings computed for every query molecule in `_sr_retrieve_bionp_clean`!).
5. Raw `test.parquet` (`molecule_id, spectrum_id, ms2_mzs, ms2_normalized_intensities, base_peak_intensity, adduct, ionization_mode, instrument_type, precursor_mz, collision_energy_ev`).
6. Full `train.parquet` (2.54M spectra) + `MassBank` + `GNPS` mounted in `/kaggle/input`.

=== ALREADY KILLED IDEAS (DO NOT SUGGEST THESE AGAIN!) ===
- `DreamsFP-D2` in R1 (`rho=0.577` vs Base-25, `-0.0107` on `timsTOF` live-L664 R1)
- `zjzdgrzh` V14/V18 weights (`-0.0144` on doubly-0-leak ENP-48)
- `V14 2-seed RRF` (`-0.0028`, destroyed MAD-z margin); `V14 2-seed MAD-z` (`-0.0001` flat)
- `RejR1` (`61` blind swaps for `0` timsTOF TP)
- `Novel->Rank-2` insert (`0` timsTOF TP, `-0.0003`)
- Coarse `-log1p(rank)` R2-25 reranking (`523`/`525` lost `-0.007` to `-0.009` live!)
- `S55` / `S55-v2` (`0.411` ALL)
- `SMARTS` 1-step biotransformation (`0/181` C4 rescued)
- `BioNP` cutoff `k=12 -> k=50` (`1/57` timsTOF C4)
- `M5b` runtime 2.9GB library scan & `M6` post-hoc `4/4` cross-adduct scan
- `P4+` post-hoc relaxed `lm >= 0.80` override (`jn4>=0.50, ig_d<-0.25`)

=== EXACT PRODUCTION CODE OF `build_wave2_nod2_nb.py` (CORE LOGIC) ===
```python
def _sr_eval_wave2_r1(
    cs, nb, lm, pol, nm, nm_ok, ctr, pol_cal, ppm, acids,
    jmaps, mid, ice_map, gl_map, v11_map, v10_map, v9_map, cp_map,
):
    n = len(cs)
    if n < 2: return None
    b_fwd = _sr_blk_from_dicts(cs, n, [(jmaps['v12'], 1.15), (jmaps['v14'], 1.30)], mid)
    b_xat = _sr_blk_from_dicts(cs, n, [(jmaps['s56'], 1.00)], mid)
    bi_pairs = [(jmaps['s38'], SR_W38)] + ([(jmaps['s39'], 1.0 - SR_W38)] if SR_W38 < 0.999999 else [])
    b_bi = _sr_blk_from_dicts(cs, n, bi_pairs, mid)
    b_ig = _sr_blk_from_dicts(cs, nb, [(ice_map, 1.0), (gl_map, 0.7)], mid)
    b_v11 = _sr_blk_from_dicts(cs, nb, [(v11_map, 1.0)], mid)
    b_jn4 = _sr_blk_from_dicts(cs, nb, [(v10_map, 0.35), (v9_map, 0.25), (cp_map, 0.20), (v11_map, 0.20)], mid)

    def neg_acid_ok(j):
        if (not SR_USE_NEG_ACID) or pol != 'neg_only': return True
        return not (acids[0] >= 1 and acids[j] == 0)

    def ig_veto_ok(j, strict_zero=False):
        if b_ig is None or (not _srm.isfinite(b_ig[0])) or (not _srm.isfinite(b_ig[j])): return True
        diff = float(b_ig[0] - b_ig[j])
        return (diff < 0.0) if strict_zero else (diff < SR_R1_IG_VETO)

    # Priority 1: Lane 3A Authoritative Mass-Invalid Rescue (Base-25 only, ANY lm)
    if SR_USE_L3A and nm_ok and nb >= 2 and _srm.isfinite(ppm[0]):
        ppm_out_eff = SR_L3A_PPM_OUT if pol_cal else 15.0
        ppm_in_eff = SR_L3A_PPM_IN if pol_cal else 7.0
        if abs(ppm[0] - ctr) > ppm_out_eff and b_fwd is not None and b_xat is not None:
            jf = int(_srnp.nanargmax(b_fwd)); js = int(_srnp.nanargmax(b_xat))
            if jf == js and 0 < jf < nb and _srm.isfinite(ppm[jf]) and abs(ppm[jf] - ctr) <= ppm_in_eff:
                mf = float(b_fwd[jf] - b_fwd[0]); ms = float(b_xat[jf] - b_xat[0])
                mb3 = float(b_bi[jf] - b_bi[0]) if (b_bi is not None and _srm.isfinite(b_bi[jf]) and _srm.isfinite(b_bi[0])) else 0.0
                if mf >= SR_L3A_M_FWD and ms >= SR_L3A_M_S56 and mb3 >= SR_L3A_M_BI and neg_acid_ok(jf):
                    return (jf, 20.0 + 0.5 * (mf + ms), mb3, 'L3A_mass')

    # Priority 2: Core Self3P Parliament on lm < SR_R1_TAU_LIB
    if lm < SR_R1_TAU_LIB:
        lim = n if SR_ALLOW_NOVEL_R1 else nb
        if lim >= 2:
            blks = [b for b in (b_fwd, b_xat, b_bi) if b is not None] if SR_ALLOW_NOVEL_R1 else [
                b for b in (
                    _sr_blk_from_dicts(cs, nb, [(jmaps['v12'], 1.15), (jmaps['v14'], 1.30)], mid),
                    _sr_blk_from_dicts(cs, nb, [(jmaps['s56'], 1.00)], mid),
                    _sr_blk_from_dicts(cs, nb, bi_pairs, mid),
                ) if b is not None
            ]
            if len(blks) >= 2:
                mb = _srnp.nanmean(_srnp.vstack(blks), axis=0)
                if _srnp.any(_srnp.isfinite(mb[:lim])):
                    top = int(_srnp.nanargmax(mb[:lim]))
                    if top != 0:
                        t1c = sum(1 for bs in blks if _srm.isfinite(bs[top]) and int(_srnp.nanargmax(bs[:lim])) == top)
                        margs = [float(bs[top] - bs[0]) for bs in blks if _srm.isfinite(bs[top]) and _srm.isfinite(bs[0])]
                        if len(margs) >= 2:
                            bm, mm = float(_srnp.median(margs)), float(min(margs))
                            no_v = all((float(bs[0] - bs[top]) < SR_R1_BLK_VETO) for bs in blks if _srm.isfinite(bs[top]) and _srm.isfinite(bs[0]))
                            if not ig_veto_ok(top, strict_zero=False): no_v = False
                            if t1c >= SR_R1_MIN_TOP1 and bm >= SR_R1_MIN_BM and mm > SR_R1_MIN_MM and no_v and neg_acid_ok(top):
                                return (top, 10.0 + bm, mm, 'L1_self3p')
        # Priority 3: Lane 2 RAM-only V11 verifier (Base-25 only, strict ig_drop < 0!)
        if SR_USE_L2 and nb >= 2 and b_fwd is not None and b_xat is not None and b_bi is not None and b_v11 is not None:
            jf = int(_srnp.nanargmax(b_fwd)); js = int(_srnp.nanargmax(b_xat))
            if jf == js and 0 < jf < nb:
                mf = float(b_fwd[jf] - b_fwd[0]); ms = float(b_xat[jf] - b_xat[0])
                mv = float(b_v11[jf] - b_v11[0]) if (_srm.isfinite(b_v11[jf]) and _srm.isfinite(b_v11[0])) else float('nan')
                mb3 = float(b_bi[jf] - b_bi[0]) if (_srm.isfinite(b_bi[jf]) and _srm.isfinite(b_bi[0])) else float('nan')
                if mf >= SR_L2_M_FWD and ms >= SR_L2_M_S56 and _srm.isfinite(mv) and mv >= SR_L2_M_V11 and _srm.isfinite(mb3) and mb3 >= SR_L2_M_BI and ig_veto_ok(jf, strict_zero=True) and neg_acid_ok(jf):
                    return (jf, 5.0 + 0.5 * (mf + ms), mv, 'L2_v11')
        return None

    # Priority 4: Lane 3B All-5-Paradigm lm >= SR_R1_TAU_LIB override (Base-25 only, strict ig_drop < 0!)
    if SR_USE_L3B and nb >= 2 and b_fwd is not None and b_xat is not None and b_bi is not None and b_jn4 is not None and b_ig is not None:
        jf = int(_srnp.nanargmax(b_fwd)); js = int(_srnp.nanargmax(b_xat))
        if jf == js and 0 < jf < nb:
            mf = float(b_fwd[jf] - b_fwd[0]); ms = float(b_xat[jf] - b_xat[0])
            mb3 = float(b_bi[jf] - b_bi[0]) if (_srm.isfinite(b_bi[jf]) and _srm.isfinite(b_bi[0])) else float('nan')
            mj = float(b_jn4[jf] - b_jn4[0]) if (_srm.isfinite(b_jn4[jf]) and _srm.isfinite(b_jn4[0])) else float('nan')
            ig_act = bool(_srm.isfinite(b_ig[0]) and _srm.isfinite(b_ig[jf]) and (b_ig[0] - b_ig[jf]) < 0.0)
            if mf >= SR_L3B_M_FWD and ms >= SR_L3B_M_S56 and _srm.isfinite(mb3) and mb3 >= SR_L3B_M_BI and _srm.isfinite(mj) and mj >= SR_L3B_M_JN4 and ig_act and neg_acid_ok(jf):
                return (jf, 2.0 + 0.5 * (mf + ms), mb3, 'L3B_all5')
    return None
```

Also note in `_sr_run_once`:
- `med_off` & `cal_ok` are computed from `lm >= 0.85` molecules' `orig[0]` mass error (`len >= 5`), per `pol in {'pos_only', 'neg_only', 'dual'}`.
- After R1 swap, `pure_r1_only` places `[cs[r1_idx]]` at Rank 1 and keeps all remaining Base-25 candidates in exact `0.532` order (deduping by `ik14` if `r1_idx >= nb`), filling empty tail slots if `len < 25` with Novel-12.
- Then `Guarded MASS-TOP8` partitions Ranks `2..8` (`abs(ppm - ctr) <= 7.0` before `> 7.0`) if `nm_ok and cal_ok[pol]`.

=== WHAT WE WANT FROM YOU ===
Think like a world-class Grandmaster + Mass Spec physicist + adversarial systems engineer:
1. **Hidden Bugs / Silent Parity or Live-Execution Risks in `build_wave2_nod2_nb.py` right now** (things beyond `argmax(:nb)` that could silently lose MRR or trigger wrong behavior on live `0.532` hidden test!).
2. **Concrete, Genuinely Orthogonal New Ideas (ranked #1, #2, #3...)** that we HAVEN'T tried yet and that are **testable on `CLEAN_F0 (1,331 / 288 timsTOF)` within the next 60 minutes** with ZERO leakage and ZERO risk of breaking `0.532` (for example: chemistry/MS physics invariants, smarter use of `_C2_E160_STATE` / `frozen_candidate_evidence.parquet` / `submission_pre_apex_extlib.csv` / `analog_cands.json` / `test.parquet` raw MS2 spectra / Rank-2..5 surgery / candidate tautomer-metric-key dedup / within-test networking / polarity-aware or formula-aware scoring / anything else!).
3. **Honest Stop-Rule**: Tell us clearly which of your ideas are actually worth testing tonight vs which ones are clever-sounding traps we should leave alone!
