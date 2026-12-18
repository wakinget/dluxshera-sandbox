# S12 — photon-noise observation robustness: scientific review

**Review date:** 2026-12-04. **Status:** Six of six runs finalized; compact export SHA256-verified; frozen-validation review complete. **Test evaluation:** Not performed. See [reconciliation](reconciliation.md) for provenance and audit.

## Scientific question and controls

S12 extends the V4 large `concat_diff` Siamese pairwise regressor to noisy observations. **E01** trains with dynamic SHERA photon-noise realizations and selects the best checkpoint against a fixed noisy-validation realization. **E02** adds a prediction-consistency loss between independent training-time photon-noise realizations, with weight **0.05**. The two experiments share architecture (3,055,060 parameters), AdamW at `1e-3`, batch size 32, 16,384 ordered training pairs per epoch, `joint_full_v4` science states, family-A pairs (same nuisance/different science), seeds **11, 23, 47**, a 600-epoch maximum and patience 80. All training uses the qualified NumPy Poisson realization path; frozen noisy validation stays JAX/reference-backed.

S12 uses only photon noise on the observation-side image under the prescribed unity `DN = electron` count conversion. Read noise, dark current and a calibrated detector conversion are absent. Noise is applied before fixed global-max-abs image scaling. Only **heldout-science / seen-nuisance** validation pairs are in the export; heldout-nuisance and test generalization are *not* characterized. The clean S10-E01 cohort is the study's external reference, but has a different frozen validation condition; we do **not** interpret cross-study differences as paired effects of photon noise.

## Run-level results

The exported `evaluation_predictions.npz` arrays are the predictions at each run's **selected best checkpoint**, not necessarily its final training epoch. All results below refer to these saved predictions and the same 1,024 frozen validation pairs (confirmed exactly identical ordered pair IDs, truth arrays, family/slice labels and correction distances across all six runs).

| Run (seed) | Final epoch | Best epoch | Stopping | Global Fisher RMSE | Separation RMSE (mas) | Best selection loss |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| E01-R001 (11) | 600 | 569 | Max epochs | 150.54 | 4.596 | 22,661.40 |
| E01-R002 (23) | 509 | 497 | Early stop | 154.43 | 4.682 | 23,847.73 |
| E01-R003 (47) | 544 | 464 | Early stop | 151.62 | 4.382 | 22,988.22 |
| E02-R001 (11) | 600 | 542 | Max epochs | 152.30 | 4.698 | 23,194.94 |
| E02-R002 (23) | 522 | 502 | Early stop | 153.76 | 4.627 | 23,640.82 |
| E02-R003 (47) | 556 | 476 | Early stop | 154.00 | 4.429 | 23,715.93 |

`best_selection_loss` is the mean science-coordinate squared loss; its square root is the global Fisher-space RMSE reported here. Residuals are the network correction prediction minus the prescribed correction. The **physical separation RMSE** is reported in milliarcseconds after applying the archived coordinate scale; it is not a post-ADORA separation uncertainty or achieved astrometric precision.

## Does training-time noise consistency help?

Three-seed means ± sample standard deviations (arithmetic means of each seed's RMSE, **not** pooled over seed-replicated validation pairs):

| Metric | E01, noise only | E02, noise + consistency |
| --- | ---: | ---: |
| Global Fisher RMSE (scaled `z`) | **152.19 ± 2.01** | 153.35 ± 0.92 |
| Separation RMSE (mas) | **4.553 ± 0.154** | 4.585 ± 0.139 |
| Fisher-space MSE skill vs zero correction | **0.8422** | 0.8398 |
| Fraction of pairs with smaller Fisher error after correction | 99.97% | 99.93% |
| Median per-pair residual/initial distance | 0.398 | 0.399 |

The E02-minus-E01 **matched-seed** global RMSE differences are **+1.76, −0.67, +2.38** scaled units for seeds 11, 23 and 47, respectively. Separation RMSE differences are **+0.101, −0.055, +0.047 mas**. Two seeds favor E01 and one favors E02 by each criterion. E02 averages ~0.76% larger global RMSE and ~0.69% larger separation RMSE, but this small and mixed-seed difference is **not persuasive evidence of either benefit or harm** at weight 0.05. E02's observed across-seed variation is lower, but `n=3` is too small to claim a stability improvement.

Importantly, this evaluates **accuracy on one deterministic noisy-validation realization**, not stability of each learned prediction across repeated independent noise draws. The training consistency penalty was active for E02, but its intended noise-invariance effect has **not** been independently measured on repeated-noise pairs. A separate controlled evaluation is necessary before claiming robustness to changing photon-noise realizations.

## Correction geometry, distance dependence and remaining errors

The 1,024-pair evaluation comprises 94 pairs at Fisher distance 250–500, 206 at 500–1,000, 382 at 1,000–2,000, and 342 at 2,000–5,000. **No pairs below 250** are present. The distance is the norm of the pairwise target correction in stored Fisher-scaled coordinates—not the radius of either optical state about nominal.

| Initial correction distance | Pairs/seed | E01 global RMSE | E02 global RMSE | E01 MSE skill | E02 MSE skill |
| --- | ---: | ---: | ---: | ---: | ---: |
| 250–500 | 94 | 43.5 | 43.3 | 0.745 | 0.746 |
| 500–1,000 | 206 | 73.6 | 73.6 | 0.797 | 0.797 |
| 1,000–2,000 | 382 | 131.0 | 131.5 | 0.835 | 0.834 |
| 2,000–5,000 | 342 | 215.4 | 217.5 | 0.848 | 0.845 |

Model residual *absolute* RMSE grows as initial correction distance increases; MSE skill can improve simultaneously because the initial error grows faster. Nearly every pair receives a correction closer to its synthetic target in Fisher-space Euclidean distance: 100% or 1023/1024 pairs for each seed. This is a **single-step correction geometry** result, not a demonstrated capture region or success rate for iterative optical inference.

Across all runs **99.5–99.6% of total Fisher-scaled squared residual error lies in the 16 optical coordinates** (M1/M2 Z4–Z11). This result concerns the stored normalized `z` target, not a physically normalized variance budget and not an astrometric error budget. The two objectives leave essentially the same dominant optical ambiguity.

The residuals for matched M1/M2 Zernike coefficients are strongly *anti-correlated* for several indices. Mean E01/E02 mirror-pair correlations are approximately **−0.99** for Z5, Z6, Z9 and Z10, and **−0.94/−0.95** for Z11. The paired true correction coordinates are not comparably anti-correlated. In the equal-weight mirror difference coordinates `(e_M1 − e_M2)/sqrt(2)`, **91.7% (E01)** and **91.8% (E02)** of optical squared residual error resides in the difference combination, averaged over seeds.

This is compelling evidence of structured mirror-assignment error in the trained inverse mapping, consistent with the earlier S06/S07 identifiability picture. **It is not a measured projection onto the actual physical weak Fisher eigenspace**: the equal-weight differences are in stored scaled coordinates, and the Schur-marginalized physical information basis has asymmetric, cross-coefficient eigenvectors. A validated transformation plus matched optical configuration is needed for quantitative physical eigenmode comparisons.

## Runtime and reproducibility observations

Five runs include per-epoch runtime telemetry. E01-R001 predates the telemetry commit. Telemetry segments reflect the original allocations plus valid checkpoint continuations. Across segments, **median DataLoader waiting accounts for ~97.6–98.9% of training-phase wall time**, while PyTorch peak reserved allocation is only **450–682 MiB** on 40 GB MIG jobs. These allocator metrics exclude memory from other GPU frameworks and the CUDA runtime. The major runtime constraint is in the host/data pipeline, not PyTorch model memory occupancy.

E01-R003 exhibited extreme late-epoch slowdowns (>4,000 s/epoch) in its first 72-hour MIG allocation, but its continuation segment had a median **467 s/epoch**. This supports transient contention as a hypothesis, not a confirmed cause. The early-stopped runs completed through the prescribed 80 bad-epoch patience limit; R001 in each experiment reached the 600-epoch budget instead. Checkpoint continuations preserve training identity but are not guaranteed bitwise equivalent to uninterrupted execution because global RNG states were not fully checkpointed.

## Interpretation and paper-facing claims

1. **Demonstrated:** A large differentiable-optics-trained CNN learns useful single-step corrections from photon-noisy synthetic observations; in this heldout-science/seen-nuisance population, the mean global Fisher-space MSE reduction versus predicting zero correction is ~84%.
2. **Not demonstrated:** The additional independent-view consistency loss at weight 0.05 does **not** produce a consistent improvement in global or separation accuracy across the three matched seeds. Nor have we directly measured prediction invariance across repeated photon-noise draws.
3. **Scientifically salient:** Residuals remain highly concentrated in optically coupled, anti-correlated mirror coordinates. Noise augmentation does not remove that inverse-problem limitation.
4. **Important boundaries:** This is synthetic family-A validation with frozen photon noise only, not detector-systematic robustness, general nuisance robustness, iterative ADORA convergence, planet detectability, or microarcsecond precision.
5. **Related work:** S10's strong-mode weighting substantially improves separation on its own V4 frozen protocol but worsens global RMSE; S12 does not supersede that tradeoff. Do **not** compare S10's clean and S12's noisy RMSE numerically as if they were paired evaluations.

For the manuscript, present S12 as a **controlled robustness-to-photon-noise training study** with a conservative, negative/neutral regularizer result. Place it after the regressor architecture, optical identifiability, and loss-design discussion. The next compelling end-to-end test is an ADORA initialization benchmark with common observations and seeds, including separation-focused loss candidates and explicit weak-mode guardrails—not a claim that S12 has already demonstrated final astrometry.

## Reproducibility and outputs

Archive: `S12_compact_20261204T181811Z.zip`; SHA256 `dcaa17af91535f81a9be92477b2a275f932a90c5f02f5744e2db633757bd9c8c`; 35 input files plus one `export_manifest.json`; all internal file hashes verified. Original S12 failed-run incident directories were not imported. The R001 E01 model was trained at source SHA `f781cb62...`, while the remaining five use the telemetry-only successor `85d279e...`; scientific prescription and frozen validation identities agree. The archive contains no training checkpoints, so **new inference from alternative noise realizations cannot be run from this compact archive alone**.

Reproduce tables and figures from imported files (no training or test inference):

```bash
python work/experiments/ml/analysis/s12/analyze_s12.py \
  --input-root Results/hpc_imports/ml/gattaca2/S12 \
  --output-root Results/ml_analysis/S12/derived
```

Key local tables: `runs.csv`, `experiment_summary.csv`, `matched_seed_deltas.csv`, `distance_bin_comparison.csv`, `parameter_comparison.csv`, `mirror_correlation_comparison.csv`, `runtime_segments.csv`. Figures: `s12_validation_convergence.png`, `s12_global_rmse_by_seed.png`, `s12_separation_rmse_by_seed.png`, `s12_distance_bin_rmse.png`, `s12_optical_zernike_rmse.png`, `s12_mirror_residual_correlations.png`, and `s12_epoch_runtime.png`. All are generated under `Results/ml_analysis/S12/derived/` and remain out of version control.

The [scientific follow-up](scientific_followup.md) verifies that the six weakest nominal fixed-registration Fisher modes contain 98.01–98.68% of frozen noisy-validation residual energy across the six selected models. Intermediate modes dominate physical separation MSE.
