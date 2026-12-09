# S12 — compact export reconciliation

**Review date:** 2026-12-04. **Input:** Gattaca2 S12 compact production export created 2026-12-04T18:18:11Z. **Status:** Pass; 6/6 scientifically finalized runs; all five required compact artifacts per run; five telemetry logs present; no missing required analysis artifacts.

## Integrity

- Archive: `S12_compact_20261204T181811Z.zip` (6,595,810 bytes compressed; Python archive validation passed, no corrupt members).
- SHA256 of archive: `dcaa17af91535f81a9be92477b2a275f932a90c5f02f5744e2db633757bd9c8c` (matches transferred `.sha256`).
- Export manifest: schema `s12_compact_export/1`; `run_count=6`; **35 data files** and one manifest = **36 ZIP entries**. All 35 expected file sizes and SHA256 checks reproduced from extracted contents.
- Contents per run: `run_manifest.json`, `run_config_resolved.json`, `history.csv`, `metrics.json`, `evaluation_predictions.npz`; telemetry exists for 5/6 runs, absent only for `S12-E01-R001` (pre-telemetry revision). `source_snapshot.txt` is not present; source Git provenance is recorded in each run manifest.
- No checkpoint artifacts, prepared training dataset, Slurm logs or original failed-run evidence were included; this package is intended for **post-hoc validation analysis**, not new inference.

## Scientific run inventory

| Run | Source commit prefix | Epochs | Best epoch (1-based) | Finalized via | Frozen predictions |
| --- | --- | ---: | ---: | --- | --- |
| S12-E01-R001 | `f781cb62` | 600 | 569 | Max epochs | Present |
| S12-E01-R002 | `85d279e8` | 509 | 497 | Early stop | Present |
| S12-E01-R003 | `85d279e8` | 544 | 464 | Early stop | Present |
| S12-E02-R001 | `85d279e8` | 600 | 542 | Max epochs | Present |
| S12-E02-R002 | `85d279e8` | 522 | 502 | Early stop | Present |
| S12-E02-R003 | `85d279e8` | 556 | 476 | Early stop | Present |

Checks performed: history final epoch equals recorded completion count; max-epoch/early-stop flags agree between `run_manifest` and `metrics`; archived `best_validation_loss` equals `validation.selection_loss.science_loss`; recomputed global Fisher RMSE from the 1024×20 prediction/truth arrays agrees with metrics; every per-parameter Fisher RMSE matches the known 20-coordinate layout; separation's physical scale is identical across runs; source revisions match authorized production revisions; validation-only `test_evaluated=false` is present for all six; NumPy train noise and reference/JAX validation noise are recorded in each runtime manifest.

## Frozen evaluation identity checks

- Pair manifest canonical content identity is identical across all six runs.
- Noisy-validation recipe `content_sha256` agrees across runs; the fixed validation seed is **12031**, and pair manifest seed is **12001**.
- Exact `pair_record_id`, `y_true_z`, `eval_slice`, `pair_family`, `dataset_family`, `distance_bin_label`, and `fisher_distance_l2` arrays agree across all six prediction bundles.
- All arrays have shape `y_true_z = y_pred_z = (1024,20)` with exactly the same ordering.
- The only slice is `heldout_science_seen_nuisance`; only pair family `same_nuisance_different_science`; only dataset family `joint_full_v4`.
- Accepted initial Fisher-distance bin counts: 0 at 0–100; 0 at 100–250; 94 at 250–500; 206 at 500–1000; 382 at 1000–2000; 342 at 2000–5000.

## Execution/version boundaries

The E01-R001 source SHA `f781cb62...` differs from the other five runs' `85d279e8...`, which introduced telemetry without an intended scientific change. Matching scientific experiment configurations and frozen validation contracts support comparison, but source-version provenance should remain explicit. Checkpoint resumes were used for E01-R002, E01-R003, E02-R001 and E02-R003. Neither archival predictions nor this audit demonstrate bitwise continuous-training equivalence across resumes.

Since `evaluate_test=false` for every run, this closeout is restricted to frozen validation. Keep the locked test set unused until a prespecified final evaluation. The original S12 failed-run evidence (no usable epoch-0 checkpoint) is excluded to avoid conflicting run identities in strict campaign-analysis discovery.

## Analysis paths

- Local raw imported data: `Results/hpc_imports/ml/gattaca2/S12/`.
- Local immutable export ZIP: `Results/ml_analysis/S12/S12_compact_20261204T181811Z.zip`.
- Local derived figures/tables: `Results/ml_analysis/S12/derived/`.
- Reproducible analysis: `work/experiments/ml/analysis/s12/analyze_s12.py`.
- Scientific findings: [S12 review](review.md).
