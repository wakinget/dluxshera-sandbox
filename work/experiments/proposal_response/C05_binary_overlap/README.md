# C05 binary overlap investigation

The [follow-up report](followup.md) extends this baseline to ten position angles, noisy static observations, and three target-specific geometry checks.

## Reviewer response supported by the evidence

ADORA jointly fits the summed diffraction patterns. In the matched-model seven-target campaign, it completed ten 300 s synthetic draws at each of five injected separations below 12.7″. From 4.690″ to 11.444″, target-level median absolute endpoint errors ranged from 9.1 to 45.5 µas. At 5.236″, 36 Oph improved from a median 53.4 µas initial error to 9.1 µas. Xi Boo at 4.690″ finished at 28.4 µas median absolute error with a 53.7 µas RMSE. Five of its ten draws improved. The campaign used truth-conditioned frame registration. A separate actual 30-minute Alpha Cen draw at 9.765″ finished 0.025 µas from truth. The latter is an individual endpoint. The simulations establish that ADORA can retrieve separation in overlapping images under these conditions. Mission-epoch target geometry, recovered frame registration, realistic mismatch, and empirical precision at the required averaging duration remain validation questions.

The seven-target cross-check confirmed every injected separation against the archived slow-parameter truth. Five targets are below 12.7″ in this campaign. Mission-epoch separations and per-target precision requirements remain unverified. See the [evidence audit](evidence_audit.md), [target properties and realized values](../../../../Results/binary_overlap_study/review/target_registry_summary.csv), and [historical evidence figure](../../../../Results/binary_overlap_study/review/historical_retrieval.png).

## Controlled experiment

The static study uses the three-plane `SHERA_FLIGHT_3P_CONV` preset, its packaged diffractive pupil, 256-pixel pupil and output grids, 3× optical oversampling, and 0.1232069″ detector pixels. It retains HWK4123 pixel MTF, diffusion, offset and response maps. The run removes trajectory jitter and smear and uses matched truth and inference without high-order WFE. Float64 is enabled. The source uses Alpha Cen A/B component SED weights at the preset's three wavelengths (529.5, 550, 570.5 nm), 1.0367 × 10⁷ model incident photons per 50 ms, and A/B contrast 3.36593. Model counts are treated as detected electrons for the likelihood. The absolute budget inherits preset throughput and SED normalization. A separate QE/filter throughput deck and a spectral-sampling convergence study are needed for an absolute flight forecast. No image, pupil, or spectral sampling was reduced relative to this preset.

M1/M2 have fixed seeded coefficient vectors for Noll Z4–Z11, each with Euclidean norm 0.3 nm in OPD coefficient space. Physical pupil RMS would require the masked, sampled basis. The source coordinates are midpoint coordinates and remain centered. The PA convention is from +Y toward +X for the A-minus-B separation vector. PA 90° puts A on +X. Component fluxes, SED weights, sampling and contrast stay fixed. The primary comparison changes only separation at one subpixel phase rule and one PA.

### Forward and clipping checks

All eight forward conditions completed at 2, 4, 4.69, 6, 8, 10, 12.7, and 16″. The individually propagated detector images add to the joint image. The overlap coefficient sums the per-pixel minimum of the component images after normalizing each separately by its in-field detector counts. It is 0.43 at 2″, 0.28 at 4.69″, 0.14 at 8″, and 0.067 at 16″. This describes the sampled footprints. Fisher derivatives and noise weighting determine astrometric information.

Captured counts fall from 9.396 million at 2″ to 9.194 million at 16″. The five-pixel edge strip contains about 0.45% and 0.74% of the captured component flux, respectively. At the same plate scale and oversampling, a 384-pixel optical diagnostic puts 3.71% (2″), 3.81% (4.69″), and 5.21% (16″) of the light within its larger field outside the nominal 256-pixel window. This is a pre-detector diagnostic and measures only light within the enlarged optical field. The 16″ comparison retains overlapping wings and modest differential clipping. It is useful as the wide reference on the nominal detector. The A1/A2 ratios capture both overlap and field effects. A larger active field, matched field masks, and the actual projected geometry of 61 Cyg are worthwhile cross-checks. The angular footprint is 31.54″ square, and the 32.185″ target can place a component fairly near an edge even when both cores fit diagonally.

[PSF montage](../../../../Results/binary_overlap_study/review/binary_psf_montage.png) · [Forward metrics](../../../../Results/binary_overlap_study/review/forward_model_summary.csv)

### Fisher information at PA 90°

Per-frame variance is deterministic, fixed at truth, and set to max(expected counts + 0.5² e², 0.5 e²) using the repository detector-noise helper. The summed Gaussian information is the weighted image Jacobian Gram matrix. A single set of float64 forward-mode derivatives per separation supplies all nested matrices. The local separation column agrees with a centered 50 µas finite difference to 5.8 × 10⁻⁷ in relative norm, and the A1 Gram element agrees with the public summed `fim_theta` weighting on the cached linearization to floating-point precision.

A1 fits separation, A2 adds X/Y/PA, log10 total flux and contrast, A3 adds plate scale, and A4 adds the 16 Zernike coefficients. The scaled axes also define diagnostic independent Gaussian prior widths of 100 µas separation, 1 mas X/Y, 0.0001° PA, 0.0001 dex log10 flux, 100 ppm fractional contrast and scale, and 1 nm per Zernike coefficient. These widths describe the illustrative posterior calculation. Likelihood-only results use no prior or mode truncation. The code withholds likelihood-marginal uncertainties when the scaled matrix falls below full rank at relative eigenvalue threshold 10⁻¹⁰. It records the separation projection into discarded modes in that case. All eight cases have full numerical rank, including all 23 directions in A4.

| Separation | Set | Single-frame marginal σ (µas) | Repeated static 30 min σ (µas) | Relative to 16″ |
| --- | --- | ---: | ---: | ---: |
| 16″ | A1 / A2 / A3 / A4 | 149 / 180 / 522 / 537 | 0.79 / 0.95 / 2.75 / 2.83 | 1 / 1 / 1 / 1 |
| 4.69″ | A1 / A2 / A3 / A4 | 163 / 215 / 275 / 282 | 0.86 / 1.13 / 1.45 / 1.48 | 1.09 / 1.19 / 0.53 / 0.52 |
| 2″ | A1 / A2 / A3 / A4 | 178 / 260 / 273 / 275 | 0.94 / 1.37 / 1.44 / 1.45 | 1.19 / 1.44 / 0.52 / 0.51 |

A1 and A2 degrade as separation shrinks in this grid. Adding plate scale reverses the comparison. The A4 separation–plate-scale correlation is +0.87 at 16″, +0.60 at 4.69″, and +0.30 at 2″. The wider pair has a stronger separation dependence on angular calibration. Separately, scaled A4 conditioning worsens from 1.21 × 10⁶ at 16″ to 2.10 × 10⁶ at 4.69″ and 1.35 × 10⁷ at 2″. Separation uncertainty and full-matrix conditioning describe different outcomes. At 2–4″, A4 uncertainty is nonmonotonic across the sampled points. The coarse grid and single PA leave diffraction-order alignments unresolved.

The 30-minute figures multiply measurement information by 36,000 copies of one 50 ms exposure. Read noise is included in each exposure. Registration and calibration parameters are shared across the fixed geometry. A single Gaussian prior precision is added after information scaling for the separately exported posterior column. For example, the A4 4.69″ posterior σ is 93.79 µas for one frame and 1.484 µas at 30 minutes. A time-dependent forecast needs frame-specific X/Y/PA derivative blocks with local Schur elimination, realistic cadence and duty cycle, and accumulated calibration information. The values above are expected fixed-variance Gaussian information bounds under the static model. The Poisson-plus-read likelihood, temporal PSF variation and a genuinely flight-calibrated photon budget could change the absolute scale.

[Fisher plot](../../../../Results/binary_overlap_study/review/fisher_precision.png) · [Fisher table](../../../../Results/binary_overlap_study/review/fisher_results.csv) · [Per-case matrices, correlations and spectra](../../../../Results/binary_overlap_study/fisher/)

### Noiseless numerical retrieval

A2 and A4 each fit the 4.69″ and 16″ images with one paired deterministic initialization. Separation starts +100 µas from truth, X/Y offsets are −/+1 mas and PA is −0.0001°. Log10 flux starts +0.001 dex (about +0.231% linear), contrast −0.1%, and A4 plate scale +10 ppm. A4 WFE perturbations alternate signs with coefficient-vector norm 0.3 nm on each mirror. All runs use the same summed Gaussian residual loss, no prior, a full whitened eigenbasis computed separately at each perturbed start, and SGD with learning rate 0.7.

| Fit | Updates | 4.69″ endpoint (µas) | 16″ endpoint (µas) | Strict convergence check |
| --- | ---: | ---: | ---: | --- |
| A2 | 14 | −0.00368 | −0.00866 | Both pass |
| A4 | 18 | +0.000581 | −0.00707 | Both fail image criterion |
| A4 | 30 | +0.000581 | −0.00707 | Both fail image criterion |

The exploratory convergence check required absolute separation error below 0.01 µas and residual χ² below 10⁻⁸. Both A4 cases met the separation criterion. The 30-update A4 final residual χ² values are 1.89 × 10⁻⁷ at 4.69″ and 1.70 × 10⁻⁶ at 16″. The objective reached a stable floor by about 18 updates. The artifact retains a separate final forward residual evaluation. The independently compiled gradient trace and final forward evaluation differ slightly near the floor. At 4.69″ an eager standard Binder comparison and the eager implementation with explicit runtime bindings agreed, while the compiled image differed from eager by 1.72 × 10⁻⁷ relative L2 (0.0026 maximum counts/pixel). That is a numerical consistency limit for interpreting sub-0.01 µas endpoints. These smoke tests establish good local separation recovery with a matched image and a prescribed starting perturbation. Noise and independent initialization draws were absent.

[Convergence plot](../../../../Results/binary_overlap_study/review/noiseless_convergence.png) · [Retrieval table](../../../../Results/binary_overlap_study/review/retrieval_results.csv)

## Existing infrastructure and cost

- The Binder and its parameter contracts define source photometry and runtime separation/PA. The run uses the existing builders, dLux telescope and detector stack, noise helper, eigenmaps and SGD loop. The optical sample counts must stay Python integers for dLux interpolation inside JIT. The runner restricts runtime binding to fitted fields so the existing Binder’s structural scalar conversion cannot trace interpolation sizes. Initial setup attempts are preserved in the ignored result tree.
- Prescribed MC can sweep runtime values through per-run truth overrides. `truth.source.separation_as` can vary while source target, SEDs, midpoint, and photometric seed stay fixed. The plan rejects `system.*` and `experiment.*` row overrides, so structural changes should use separate prescriptions. Reuse this workflow for noisy MC once the Fisher reference policy is fixed at initialization. The canonical and smear recipes provide the 23-parameter layout and diagnostics. Canonical astrometry uses the true state for Fisher preconditioning, which this experiment avoids.
- The candidate screen is built around one shared scalar and changing per-frame nuisance structure. Its dense branch uses the observed scalar Hessian after `7131cbd`, rather than the fixed-variance expected Fisher, and the branch uses a pseudoinverse in the Schur step. It can guide an observation-level follow-up, but its existing summary is unsuitable as the primary nested expected Fisher sweep. The current runner uses the same weighted Gram formula as `fim_theta` with a serial JVP to avoid batching the full optical workspace. It does not evaluate a Hessian. The observation-level structured information tools can accumulate changing local nuisances when the follow-up uses frame-backed data.
- Local CPU timings overlapped with other small commands. The eight-point Fisher run took about 2–3 minutes, with roughly 11–25 s per case and order 1–2 s for initial forward compilation/render. The ordinary compiled forward conditions after warmup took about 0.4 s plus writes, with the wide-field diagnostic cases taking about 2 s each after warmup. The two A2 runs took ~74 s total and the two 30-step A4 runs took ~77 s total. Large Fresnel/MFT workspaces and repeated differentiation dominate. A seven-case noiseless sweep should budget 4–6 minutes locally. Budget 6–10 minutes for a 3 × 3 noisy pilot at comparable budgets, excluding implementation and QA. A 70-trial run would be around 40–60 minutes serial at this fidelity. Five eight-point Fisher angles would take roughly 10–17 minutes serial. Benchmark a supported GPU only if scaling to many more conditions. Full-fidelity historical registration jobs ran in hours and requested much more RAM. Recover compact HPC evidence before considering a new observation-level run. No HPC jobs were submitted.

## Recommended next work

1. Verify the historical target renders, per-frame PA and registration-source records and mission-epoch requirements. Use the 36 Oph and long Alpha Cen examples alongside the full Xi Boo scatter. Keep the five-minute realized endpoints and the 30-minute projection labels explicit.
2. Rerun the Fisher comparison at 0°, 22.5°, 45°, and 67.5°, initially at 4.69, 5.236, 6.714, 9.765, 11.444, 12.7, and 16″. Use the 384-pixel diagnostic to check suspected field effects, then inspect narrow intervals where the diffraction orders align. Add a subpixel midpoint check and a spectral sampling check (3 versus 7 or 11 wavelengths) at the reference and closest cases. The 2″ case is a stress test until the science team confirms the minimum expected separation.
3. Begin a 3 × 3 noise and initialization pilot at 4.69, 8, and 16″, comparing empirical scatter and bias to the matching single-frame prediction. Use independent reproducible noise draws within conditions, pair initialization offsets across separations, record all nonfinite and nonconverged rows, and check the A4 numerical floor before choosing a stopping tolerance. Repeat selected conditions for the actual Xi Boo and 36 Oph photometry. Any projection to 30 minutes should follow the per-frame noise and shared/local information policy.
4. If required, use short image-backed subblocks at matched conditions with recovered registration, plus one representative calibration mismatch. The historical adverse WFE and detector cases motivate that comparison. The separate resume branch was inspected through Git history and left untouched.

## Reproduction

Run from the repository root with the project environment. Each numerical invocation expects a fresh output directory. The recorded baseline is `7131cbd` on `feature/proposal-response`, with existing untracked ML work and new study sources in the working tree. Each run has its command, Git status and runner blob hash, effective configuration, deterministic WFE seed, completed case summaries, and image or matrix artifacts. The six successful numerical run directories also contain exact runner snapshots checked against their manifest hashes. The earlier setup attempts and A4 18-update pilot are available in the same local results root. No noise draws were generated in this pass.

```bash
export MPLCONFIGDIR=/private/tmp/shera-overlap-mpl
study=work/experiments/proposal_response/C05_binary_overlap
out=Results/binary_overlap_study/reproduce

.venv/bin/python "$study/run_study.py" forward --output "$out/forward" \
  --optical-field-check --separations 2 4 4.69 6 8 10 12.7 16
.venv/bin/python "$study/run_study.py" fisher --output "$out/fisher" \
  --separations 16 8 4 4.69 2 6 10 12.7
.venv/bin/python "$study/run_study.py" retrieval_noiseless --output "$out/a2" \
  --parameters A2 --separations 16 4.69 --iterations 14
.venv/bin/python "$study/run_study.py" retrieval_noiseless --output "$out/a4" \
  --parameters A4 --separations 16 4.69 --iterations 30
.venv/bin/python "$study/summarize.py" --output "$out/review" \
  --forward "$out/forward" --fisher "$out/fisher" --retrieval "$out/a2" "$out/a4"

.venv/bin/python -m pytest -q tests/inference/test_fim_theta.py \
  tests/inference/test_eigen_theta_map.py tests/inference/test_run_eigen_gd.py
```

For a two-angle pilot, add `--angles 0 45` to the Fisher command and limit it to `--separations 4.69 16`. Per-case JSON and the CSV retain every angle. Figures use the first PA in the run. Existing inference tests passed (24).
