# Climb Skill 20-Round Scan — 2026-12-12

This directory is the persistent index for the long differential scan of
`kaggle-score-climb`.

## Existing evidence folded into this archive

- `../s41_candidates/skill_transfer_playbook_20261212.md`
- `../s41_candidates/s42_brainstorm_rounds.md`
- `../s41_candidates/endgame_protocol_20261212.md`
- `../s41_candidates/listwise_base_multiseed_report.json`
- `../s43_candidates/adversarial_spectrum_domain_report.json`
- `../public_sweep_1212/public_sweep_refresh_20261212.md`

## Long-running training alarm — completed

- Training shell PID: `340154`.
- Watcher PID: `360246` (detached with `setsid`).
- Watcher starttime guard: `/proc/<pid>/stat` field 22.
- State: `../s41_candidates/training_completion_alarm.json`.
- Ready marker: `../s41_candidates/training_completion_alarm.ready`.
- Final state: `completed`; alarm fired at `2026-12-11T18:53:27.900465Z`.
- GPU was rechecked idle after completion (`0%`, `0 MiB`).

When the training shell exits, inspect the alarm JSON, both `training_result`
files, best-validation metrics, output hashes, and then run the frozen Fold-1
audit.

This review has been completed:

- `fold1_s44_checkpoint_ensemble_report.json`
- `s44_candidate_manifest.json`
- `s44_results_summary.json`
- `s44_artifact_audit.json`

## Round files

- `rounds_001_005.md`
- `rounds_006_010.md`
- `rounds_011_015.md`
- `rounds_016_020.md`
- `round_registry.json`
- `research_frontier_2024_2026.md`

Every round states evidence, the transfer mechanism, CASMI action, and the
killing condition that prevents blind adoption.

The registry records 20/20 rounds as complete. Post-training results were
reviewed and converted into the S44 candidate decision record; no external
upload, kernel push, or submission was performed.
