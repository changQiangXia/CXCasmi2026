**Verdict: split it. Submit `S16a` before midnight; hold `S16b` until after reset. Do not bundle.**

`S16a` is the only change with a clean rollback, no `FROZEN_NB` repack, and enough evidence to justify spending the last slot. Socket 1 has the stronger asymptotic upside, but its `p['pc_fz']`/ICE/GL interaction is exactly where a silent no-op or downstream overwrite can occur.

## Submission order

| Wave | Architecture | Decision |
|---|---|---|
| `S16a` now | `S15c` bit-exact + Socket 2 only | **GO** |
| `S16b` after reset | `S15c` bit-exact + Socket 1 only, `w=.08/.08` | **GO after no-op hash test** |
| `S16c` | `S16a + S16b` only if both individual LB deltas are non-negative | Conditional |
| Last slot | Best single or seed42 variant; no seed1337 until validated | Hold |

Do not use `seed1337` before its counterfactual audit. `seed42` is the frozen production model for this wave.

## Exact parameter lock

### `S16a`: VT Dual-FIORA

Your `sn` catch is correct. Re-running `neural_rerank(d)` normally reconstructs from `s`, which would erase the existing `0.65`-weight neural blend. Use a dedicated additive helper:

```python
sn2[:K] = sn[:K] + 0.35 * z_frozen[:K] + 0.35 * z_timsTOF[:K]
```

with these invariants:

- `K = min(50, len(d["smiles"]))`
- Use the exact `zs` implementation and implementation hash from the diagnostic, not a reimplementation.
- Standardize each FIORA score independently within the same molecule’s frozen candidate order.
- Normalize only valid model scores; unsupported/missing candidates receive zero FIORA deviation.
- If fewer than 5 valid candidates or either score is constant/NaN, skip that molecule unchanged.
- `d2["s"] = d["s"]` bit-for-bit. Do not write the new score into `s`.
- Preserve the existing `sn`; add to it. Do not rebuild it from `s`.
- Apply after `_vt_agree`.
- Re-run `vt_core.merge(L, d2, VT_RULE)` without changing `VT_RULE`, `tz`, thresholds, `pmin`, `kmax`, or fill slots.
- Use `prob_avg` for the Cold model’s stepped CE path. Seed42 only.

The measured `.35/.35 zs` beats replacing it with `.15/.15 RawFI` on the important true-class-3 set (`+0.0141` versus `+0.0022` MRR25). Lock `.35/.35`; do not interpolate to `.25/.25`, which is untested.

### Cell 37

Keep `S15c` completely bit-exact. Do **not** switch Frozen FIORA-OS from `meanCE` to stepped `prob_avg` in this submission. That is a separate model-behavior experiment. You need attribution and rollback for the final pre-midnight slot.

### `S16b`: PubChem Top-100

Lock:

```python
w_fr = 0.08
w_tm = 0.08
sc_new = exact_parent_fp_score \
       + 0.08 * (RawFr / 0.15) \
       + 0.08 * (RawTm / 0.15)
```

That is `+0.5333333 * step_fr + 0.5333333 * step_tm`.

Use `.08/.08`, not `.10/.12` or `.12/.15`. The only complete nested-CV Pareto result is `.08/.08`, with positive results across all nine `TruthPop0` strata and neutral RealPop. The `.12/.15` end-to-end advantage over `.08/.08` is only about `0.0012–0.0013` on `dbdrop`, with no confidence interval; that is weight noise, not enough to justify moving from the fully validated point.

Do not use within-U z-normalization for FIORA. `ParentFP + RawFI/0.15` is the proven normalization.

If `U` is intended to reproduce the evaluated Full100 universe, define it without overlap-related shrinkage:

```text
U = top25(old_sc) ∪ top75(raw_fz excluding top25(old_sc))
```

A literal union can contain fewer than 100 candidates when the two top sets overlap substantially.

## `p['pc_fz']` and Socket 1 ordering

Yes: if Socket 1 changes the ranking and you want ICE+GL to see it, `p['pc_fz']` must temporarily be `sc_new` **before** the ICE and GL calls. Leaving the upgraded score only in a new variable makes Socket 1 irrelevant.

The required sequence is:

```python
sc_pre_dual = copy(p["pc_fz"])
sc_new = dual_fiora(sc_pre_dual, U)
p["pc_fz"] = sc_new          # ICE/GL base
p["pc_fz"] = ice_fuse.rerank(..., p["pc_fz"], ...)
p["pc_fz"] = gl_rerank(..., p["pc_fz"], ...)
```

However, freeze the old calibration state before this assignment:

- Keep `fz_top`, `best_pool_fz`, `pool_fz_mean`, and original `top_pc_fz` unchanged.
- Preserve the original `rel` and therefore the original `SLOTS_AGG`/`SLOTS_GENTLE` choice.
- Do not change `p['pc_form']`, `promotion_evidence`, `S`, `top_pop`, or pool membership.
- Do not inject candidates absent from the original `p['pc']`/`pc_form` arrays unless ICE/GL explicitly support them.
- Save `sc_pre_ice`, `sc_post_ice`, and `sc_post_gl`; assert candidate-key alignment after every call.

If assigning `sc_new` changes `rel` or `SLOTS`, the socket is not calibrated. Abort that submission.

## Sneaky failure modes

1. **`vt_tail_restore` overwrite.** Applying Dual-FIORA after `_vt_agree` and then allowing `vt_tail_restore`/S2-v2 to consume `s` can erase the intended change. Instrument the list hash immediately after `d2` construction and again immediately before the final merge. If downstream restores the old order, move the dual rerank to the latest feasible point after tail restore.

2. **Partial array permutation.** If you sort candidates by `sn`, reorder every candidate-aligned field together: smiles, keys, `s`, `sn`, `pc`, `prior`, `nb`, and any other arrays. Sorting only `smiles` is fatal.

3. **Accidental `neural_rerank` re-entry.** Do not call the ordinary helper on `d` and let it rebuild `sn` from `s`. Use the additive-on-`sn` path and assert:

   ```python
   np.array_equal(d2["s"], d["s"])
   set(d2["smiles"]) == set(d["smiles"])
   ```

4. **Global stratum mutation.** Only the selected `notrestpos` molecules may differ. All other rows must be byte-identical to `S15c`.

5. **Checkpoint ambiguity.** Assert the SHA-256 of `fiora_timstof_cold_seed42.pt` and use an exact path. Do not allow a recursive glob to select an older/newer dataset version.

6. **Cached commit run.** Force the visible smoke through the same `KAGGLE_IS_COMPETITION_RERUN`/hidden-rerun code path. A cached `vt_lists.json` without the new scoring would produce a false no-op.

7. **Per-molecule fail-closed.** Catch model and merge errors per molecule. On any exception, emit the original `L` unchanged. An overlay-level exception may keep the old submission only if Kaggle still produces a valid file; verify that behavior in smoke.

8. **Double Frozen exposure.** Socket 2 and Cell 37 both use Frozen FIORA. With `.35/.35` Socket 2, this is the main residual scoring risk after the `sn` transfer. It is acceptable for an isolated ablation, but one reason not to add Socket 1 simultaneously.

## Mandatory pre-commit gate

Run a forced-zero Socket 2 smoke:

```text
z_frozen = 0, z_timsTOF = 0
```

The resulting visible `submission.csv` must be SHA-256 identical to `S15c`. Then enable `.35/.35` and verify:

- exactly 25 candidates per row;
- no new duplicate tautomer-IK14 keys;
- `s` unchanged for every molecule;
- rows outside the intended stratum hash-identical;
- changed rows confined to the expected approximate `notrestpos` set;
- a nonzero but sensible number of rank changes.

If the zero-weight no-op differs, if downstream reorders erase the effect, or if the deployment path cannot be frozen within roughly the next 20 minutes, submit the safe `S15c` artifact instead. The expected direct LB increment is modest; I estimate roughly `+0.001–0.004` for `S16a`, versus a larger but materially riskier `+0.003–0.007` for Socket 1. Take the clean experiment now, then spend the three post-reset slots on attribution and combination.