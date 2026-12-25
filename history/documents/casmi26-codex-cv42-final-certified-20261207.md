**Verdict: QUALIFIED AS OFFICIAL RULER (CV4.2).**

All five checks pass with zero blocking defects. The audit was read-only using `.mamba-repro312/bin/python -B`; no files were modified, no Kaggle command was run, and no submission was touched.

| Check | Result | Independently verified evidence |
|---|---|---|
| 1. Manifest & disk integrity | **PASS** | `99/99` SHA-256 fields match disk: 12 checkpoints, 3 scripts, 45 import-closure files, environment lock, 2 Step-1 hashes, 3 Step-2 hash fields, Step-2b, 27 Step-3 hash fields covering all 9 artifacts, 3 Step-4 hash fields, and 2 evaluation outputs. All `85` uniquely referenced paths are consistent. Of 29 files under `experiments/cv42_ruler`, all 28 non-manifest files are covered. The embedded report manifest matches all `12/12` non-eval top-level fields. |
| 2. Complete local import closure | **PASS** | `45/45` manifest closure files exist and match their recorded hashes. All `20/20` previously flagged files are included, including the three scripts, JNLIANG kits, V4 `casmi` modules, `gl_fuse.py`, and transitive `src`/evaluation modules. An independent dynamic trace loaded exactly the recorded closure: 44 normal `sys.modules` files plus explicitly loaded `gl_fuse.py`; zero executed local files were missing. Worker imports of `casmi.chem` were covered. |
| 3. Environment reproducibility | **PASS** | `87/87` distributions exactly match `importlib.metadata.distributions()`, with zero missing or extra entries and identical ordering. Runtime headers match: Python `3.12.13`, Torch `2.10.0+cu128`, CUDA `12.8`, cuDNN `91002`, RDKit `2026.03.3`, NumPy `2.0.2`, pandas `2.3.3`, RTX 4080. `env_lock.txt` SHA-256 is `18e2cc0bf4870e3be3d1e791653e4c654c9a54e30fcdbac093fadcd672df5305`. |
| 4. Persisted dual-pass verification | **PASS** | `11/11` repeated artifacts have two distinct file paths and distinct inodes, 22 physical files total, all byte-identical with matching Pass-1/Pass-2 digests. Source inspection confirms genuine second inference: reversed molecule order for Step 2 and the 4P models, reversed group order for V11, and reversed domain/group order for sealed20 in [cv42_build_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_build_ruler.py:498) and its later sealed20 path. |
| 5. Repair Items 1–4 regression | **PASS** | Directly invoking all four read-only evaluation panels from parquet recomputed `17/17` key claims with zero mismatch. Report and summary also passed `30/30` exact-content assertions. `G1` and `G6` both recompute to `PASS`; [G6](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_eval_ruler.py:945) genuinely hashes all 11 pairs, the environment lock, and the closure from disk rather than relying on hardcoded booleans. |

Key file digests:

```text
cv42_manifest.json      7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a
cv42_build_ruler.py     9eb48c9d68bef0cc789ced24cd3e74ab5051746aaf8df557c9c70b59a9d90498
cv42_eval_ruler.py      820aee22e07863dea22df2650eff9e3a3eb33b0fd7b470b6973d28f9fd225a87
gl_fuse.py              ea390f5f29705c015f39c509cc2b86e6a360d0bb90db61c87c507068f38ae58e
cv42_ruler_report.json  98ed9b7e25f78bf15740303a93a2f318b04e48e2871a759947a8479cc082281c
cv42_ruler_summary.txt  6ba3f9a793e58eb2141a536eb4c6966d2d2a523cd72cebc757e22080553ef9fd
```

Persisted repeat receipts, where Pass 1 and Pass 2 share each digest:

| Artifact | Rows | Identical Pass-1/Pass-2 SHA-256 |
|---|---:|---|
| `step2_d2_dnx_fp32` | 24,544 | `97d87ca514dd46674b439d6573a205b138282b14de71305efa622e4366fb5e1b` |
| `np246_base_fp25_v11_fp32` | 6,150 | `412a587f6fc30974a5bd35133745e74fad9c6418ed7e57dda1bbf2a6c0baffef` |
| `np246_f7a_d2_05ctrl_v11_fp32` | 6,150 | `7f430b0f30f8b3e41b122b27976b3d9c107d7259345b65fab2580cd645ed4868` |
| `np246_f7a_d2_05dnx_v11_fp32` | 6,150 | `87ef04c2062aeb22d98cf60604e1bfd86e6b585a401bf4671e626553dcf58f1c` |
| `np246_f7a_d2_05shuf_v11_fp32` | 6,150 | `994cfd1a16dd44d5ba8f3766ba92048ceaaa9095c364633afcb685c9f94a50c3` |
| `np246_f7a_d2_v11_fp32` | 6,150 | `6c533cff23047c2b284259a53a2ad009ee22bab9519b53992c5b68e6a3bd4381` |
| `np246_f7a_dnx_v11_fp32` | 6,150 | `adaea6cdd404c94bb0051180b365887f32260d9b6fe82e02728153d411019547` |
| `np246_sup_v10_fp32` | 9,871 | `ca1d1a3e900ac41a5595da11418a406170d028e5e34d6b8fbd84a63e3049cdae` |
| `np246_sup_v7cp_fp32` | 9,871 | `181eacfc72049c44764c8d9a62aa10058b9efc98b72600b02654b78b6644715c` |
| `np246_sup_v9_fp32` | 9,871 | `47fab0b4a3d7849911c0e64f02ad90a3737b9548bbe824fb037dbcf3a93c69a3` |
| `sealed20_fp32_nm_per_group_rr` | 377 | `295aff0a4218597e0f3d70f7963c9dff8b426fd85894b5cd4ff3622e42c37f17` |

Recomputed frozen anchors match exactly: sealed20 `377` groups / `240` clusters / `355/377`; `Prod+1D2=0.75330`; `Fusion=0.76659`; NP246 `0.42716`; `cb/hard/np1500=0.93169/0.77617/0.87313`; V66AG `0.97960 / 0.98824 / 0.36053 / 0.51912 / 0.68079 / 0.71849 / 0.95133`.

Non-blocking caveats:

- G1 remains marginal: `Fusion − Prod+1D2 = +0.01329 [+0.00022,+0.02689]`; the `Fusion − Ctrl_D2` interval remains `[-0.00212,+0.02667]`, so certification does not establish a statistically significant incremental DNX advantage over D2 substitution.
- `cv42_manifest.json` is the only un-hashed file in its own directory because self-hashing requires a detached signature or external anchor. All actual generated outputs are covered.
- The environment lock authenticates resolved package versions and runtime headers, but not binary wheel-file hashes.