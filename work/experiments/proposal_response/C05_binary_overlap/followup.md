# C05 follow-up numerical validation

The follow-up preserves the initial investigation and uses the same Alpha Cen photometry, 50 ms frame model, float64 three-plane SHERA propagation, packaged diffractive pupil, detector sampling, and matched static optics. The [initial investigation](README.md) and [historical evidence audit](evidence_audit.md) retain their original results. The throughput and absolute-precision qualifications there apply here. The [seven-target equal-flux comparison](equal_flux.md) extends Table 9 of the ADORA manuscript by normalizing total incident flux across all seven curated targets. The [A05 pupil sampling convergence study](../A05_adora_methodology/pupil_sampling.md) found the A4 (WFE-inclusive) marginal uncertainty is not converged at the 256-point pupil used throughout this document and the equal-flux comparison; A1-A3 are stable to under 1%.

## Multi-angle Fisher sweep

All 100 separation–PA conditions completed. The runner reused six PA 90° cases after checking source revision, JAX backend and version, resolved system and truth, photometry, numerical rank policy, noise, parameter set and frame count. It computed 94 new cases with the original 3-wavelength sampling and fixed-variance, summed-likelihood Fisher assumptions. Every A1–A4 matrix had full numerical rank at the scaled eigenvalue threshold. This includes the 2″ stress tests with the poorest conditioning. Separation–plate-scale correlations are defined for A3 and A4, where plate scale is active.

| Set | Rank | Static 1,800 s marginal σ range (µas) | Worst σ geometry | Range of scaled condition numbers | Relative σ at 4.69″ across PAs |
| --- | ---: | ---: | --- | ---: | ---: |
| A1 | 1/1 | 0.783–0.950 | 2″, 22.5° | 1 | 1.070–1.094 |
| A2 | 6/6 | 0.945–1.397 | 2″, 22.5° | 1.26 × 10⁴–8.02 × 10⁵ | 1.160–1.197 |
| A3 | 7/7 | 1.396–2.759 | 16″, 180° | 1.50 × 10⁴–8.02 × 10⁵ | 0.511–0.534 |
| A4 | 23/23 | 1.423–2.840 | 16″, 180° | 1.09 × 10⁶–1.52 × 10⁷ | 0.507–0.531 |

Each ratio uses the 16″ reference at its own PA. The largest ratios were 1.214 (A1) and 1.478 (A2), both at 2″ and 22.5°. At 4.69″, source-only information degrades by 16–20% in σ across the sampled angles. With plate scale free, separation–scale coupling is stronger at 16″, and all sampled shorter separations have better marginalized separation σ in both A3 and A4. A4 has its smallest σ at 4″/90°, with a slight increase at 2″. A4 separation–scale correlations span +0.296 to +0.873 and A3 spans +0.305 to +0.939. The worst A4 condition number occurs at 2″/22.5°, distinct from the worst A4 separation uncertainty. Across the sampled PAs at any fixed separation, the largest max/min σ spread is 2.57%, 3.44%, 4.47%, and 4.62% for A1, A2, A3, and A4, respectively. The A4 spread peaks at 4.69″. Individual angle evaluations were performed without rotational symmetry assumptions. The grid spacing leaves narrow coincidences or subpixel-phase effects unresolved.

[Fisher envelopes](../../../../Results/binary_overlap_study/followup_review/fisher_pa_envelopes.png) · [Heatmaps](../../../../Results/binary_overlap_study/followup_review/fisher_pa_heatmaps.png) · [400-row Fisher grid](../../../../Results/binary_overlap_study/followup_review/fisher_grid.csv) · [Extrema and locations](../../../../Results/binary_overlap_study/followup_review/fisher_extrema.csv)

## Controlled noisy retrieval

Each simulated image is the frame average of a 1,800 s static observation. For 36,000 identical 50 ms frames with model mean μ per pixel, the draw is `[Poisson(N μ) + Normal(0, √N × 0.5 e⁻)] / N`. The fixed Gaussian objective and preconditioner use the expected average variance `(μ + 0.25 e⁻²) / N`, with μ evaluated at truth for the variance only. This gives a positive variance in the faintest pixels without a numerical floor. The separate multi-angle Fisher forecast preserves the initial campaign's per-frame 0.5 e⁻² floor. The two weightings yield essentially identical reported forecast figures at the representative separations. The compound-noise simulation preserves shot and read variance without materializing frame cubes. It represents a single fixed geometry, shared X/Y/PA, independent noise, matched calibration and no scene drift, jitter or smear. A real time series can have independently varying frame-local registration, detector sampling and PSF structure.

Each run uses all 23 A4 parameters. Per-trial preconditioning uses a fresh Jacobian at the perturbed start and the same fixed variance as the likelihood. The optimizer is full-rank Fisher-whitened SGD at 0.7. Deterministic normal starting draws use trial-index streams `[seed, 0, trial]` paired across controlled separations. Independent simulated noise uses `[seed, 1, condition_index, trial]` with a stable condition order across pilot and expansion. Starts use widths of 100 µas separation, 1 mas X/Y, 0.0001° PA, 0.001 dex flux, 0.1% contrast, 10 ppm scale and 0.3/√8 nm per WFE coefficient. There is no prior penalty. The 13-update pilot convergence check requires a whitened score norm under 0.05 and final separation step under 0.02 forecast σ. It does not use the injected separation error or require an image residual near zero. Trial completion, optimizer convergence and nonfinite failures are recorded independently. The aggregate retains all finite endpoints and includes nonconverged counts.

All nine pilot runs converged with no failures. Per-case median wall times were 16–18 seconds plus startup and truth diagnostics. Three observations per separation are insufficient to characterize tails. Pilot signed mean, sample SD and RMSE (µas) were 1.05, 1.44, 1.57 at 4.69″, 1.26, 1.04, 1.52 at 8″, and 1.70, 0.99, 1.88 at 16″. The corresponding Fisher bounds were 1.48, 1.72 and 2.83 µas. The expansion used trial indices 3–9 with the same settings. The complete controlled sample had 30 completed and converged fits, zero failures and zero budget-limited endpoints. Paired starts were verified from the saved parameter vectors. All nine pilot images also passed checks of the mean and variance of noise residuals normalized by the simulated per-pixel standard deviation.

| Separation | Completed / attempted | Signed mean (µas) | Sample SD (µas) | RMSE (µas) | Fisher σ (µas) | SD / Fisher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.69″ | 10 / 10 | +0.30 | 1.33 | 1.29 | 1.48 | 0.89 |
| 8″ | 10 / 10 | +0.78 | 2.52 | 2.51 | 1.72 | 1.46 |
| 16″ | 10 / 10 | −0.29 | 2.09 | 2.01 | 2.83 | 0.74 |

At PA 90°, the most-overlapping controlled binary had the smallest observed scatter in this sample. The 8″ sample scattered more than its forecast and more than the 16″ sample. Ten draws leave substantial sampling uncertainty, and these empirical orderings carry no tail-performance claim. [Trial-level errors and diagnostics](../../../../Results/binary_overlap_study/followup_review/noisy_trials.csv) · [Aggregate](../../../../Results/binary_overlap_study/followup_review/noisy_aggregate.csv) · [Noisy retrieval figure](../../../../Results/binary_overlap_study/followup_review/noisy_retrieval.png)

## Actual registry cases

These use the named target photometry and nominal 2027.0 registry geometry. The PA is used as a model angle at the detector. The mission-epoch geometry and detector orientation remain unconfirmed.

| Target | Separation (″) | PA (°) | Footprint overlap | A4 forecast σ (µas) | One noisy endpoint (µas) |
| --- | ---: | ---: | ---: | ---: | ---: |
| XI_BOO | 4.690 | 286.461 | 0.274 | 17.40 | +23.90 |
| 36_OPH | 5.236 | 137.129 | 0.252 | 12.02 | −10.23 |
| ALPHA_CEN | 9.765 | 14.508 | 0.110 | 1.95 | −1.11 |

All three completed and met the convergence check with separate 16-update fits. These are demonstration draws. The Xi Boo and 36 Oph source fluxes and contrasts differ materially from the controlled Alpha Cen runs. The individual component and joint detector images, source settings and per-run Fisher matrices are in the [target run directories](../../../../Results/binary_overlap_study/). Their historical analogs used trajectory, noise, exposure-window dynamics and model components described in the historical audit. [Registry PSF montage](../../../../Results/binary_overlap_study/followup_review/target_psfs.png)

## Numerical checks and A05 reuse

At 4.69, 8 and 16″ (PA 90°), compiled/eager images differ by 1.72 × 10⁻⁷, 2.32 × 10⁻⁷ and 3.95 × 10⁻⁷ in relative L2 norm. An A4 weighted least-squares fit to eager minus compiled predicts shifts of −0.00058, +0.00368 and +0.00708 µas, respectively. The shifts are below 0.3% of the static Fisher σ in these cases. The calculation diagnoses a local equivalent bias under the tested sampling and software path. It does not identify the exact low-level cause or characterize all possible model mismatches. Central finite differences of about 1 ppm in plate scale and 0.01 nm in each mirror's Z4 agree with JVP columns to relative L2 error below 1.5 × 10⁻⁶. Separation-JVP agreement is recorded throughout the grid.

The 384-pixel optical field check at PAs 0°, 45°, 90° and 135° places 3.81–3.83% of the larger optical-field flux outside the nominal 256-pixel crop for 4.69″ and 4.74–5.26% for 16″. Captured detector counts vary across those angles from 9.381–9.383 million (4.69″) and 9.194–9.244 million (16″) per 50 ms. The 16″ reference still has overlap coefficients 0.064–0.067. These comparisons use the full nominal detector and a larger pre-detector diagnostic, without extrapolating calibration maps. Field losses and the sampled diffraction structure can both contribute to the geometry dependence.

For A05, each [pilot case](../../../../Results/binary_overlap_study/noisy_pilot/) contains `image_jacobian.npz` with nominal and eager expected images, the individual-frame variance, both ordinary and noise-weighted columns in scaled coordinates, labels, physical scales, and the truth vector. Divide a scaled column by its recorded scale to express derivatives per physical unit. Multiply the weighted columns by √36,000 for the static exposure. The companion JSON stores the finite-difference and equivalent-bias checks. These are local signatures at the flight-detector sampling. They can be used without rerendering the sky model.

At PA 90°, the 3/7/11-wavelength A4 forecasts are 1.484/1.451/1.437 µas at 4.69″ and 2.830/2.753/2.711 µas at 16″. These checks hold the model's total flux, contrast and wavelength range fixed while updating target SED weights on the denser grids. The 3-to-11 changes are 3.2% and 4.2% respectively, and the relative ratio stays near 0.53. The 7-to-11 change is smaller, at 0.9–1.5%. This check preserves the qualitative result at the two tested geometries. It does not establish sampling convergence for the full PA grid or other targets. [Spectral table](../../../../Results/binary_overlap_study/followup_review/spectral_check.csv)

## Historical evidence for C01 and C02

The actual-duration Alpha Cen convergence curves were already present in the local family import. The [historical extraction](../../../../Results/binary_overlap_study/followup_review/historical_actual_pilots.csv) ties the 15- and 30-minute endpoints to their 9.765″ campaign roots. The key results remain two individual trajectories, starting at the same separation offset. The [compact HPC request](hpc_artifact_request.md) enumerates the forecast tables, recovered-registration endpoint files and closest-target render provenance to recover. No HPC jobs or transfers were launched.

## Runtime and remaining validation

On the local CPU, the 94 new Fisher cases summed to about 11.3 minutes of case wall time. The nine-run pilot with diagnostic exports took about 3.2 minutes of case wall time, and the 21-run expansion took 5.8 minutes. Median trial times by controlled separation were 13.5–16.9 s across both batches. The target-specific trials took about 25 s per fit plus model setup and truth Fisher. The two-point spectral checks summed to about 48 s at seven bins and 74 s at eleven bins. Concurrent local jobs shared the CPU during these measurements. All 27 targeted tests passed, including the three new study-local tests.

The new result supports robust local separation recovery across the tested static matched-model conditions. To assess proposal requirements, recover the requested historical products, establish the mission-epoch target ranges and requirement conventions, and validate time-dependent recovered registration with a representative mismatch. The three science-target retrievals are single draws rather than empirical target precision estimates. The strong separation–scale effects also make the calibration assumptions relevant to any claim based on a single relative precision number.

## Reproduce

From the repository root with the existing editable environment. Each numerical invocation uses a fresh output directory. Both noisy batches must preserve the same ordered condition list.

```bash
export MPLCONFIGDIR=/private/tmp/shera-overlap-mpl
study=work/experiments/proposal_response/C05_binary_overlap
results=Results/binary_overlap_study
out="$results/followup_reproduce"
.venv/bin/python "$study/run_study.py" fisher --output "$out/fisher_angles" \
  --reuse-fisher "$results/fisher" --separations 2 4 4.69 5.236 6.714 8 9.765 11.444 12.7 16 \
  --angles 0 22.5 45 67.5 90 135 180 225 270 315
.venv/bin/python "$study/run_study.py" retrieval_noisy --output "$out/noisy_pilot" \
  --separations 4.69 8 16 --iterations 13 --diagnostics
.venv/bin/python "$study/run_study.py" retrieval_noisy --output "$out/noisy_expansion" \
  --separations 4.69 8 16 --iterations 13 --trials 7 --trial-start 3

for target in XI_BOO 36_OPH ALPHA_CEN; do
  .venv/bin/python "$study/run_study.py" forward --output "$out/${target}_forward" \
    --target "$target" --registry-geometry --optical-field-check
  .venv/bin/python "$study/run_study.py" retrieval_noisy --output "$out/${target}_noisy" \
    --target "$target" --registry-geometry --trials 1 --seed 5203 --iterations 16
done
.venv/bin/python "$study/run_study.py" forward --output "$out/field_angles" \
  --separations 4.69 16 --angles 0 45 90 135 --optical-field-check
.venv/bin/python "$study/run_study.py" fisher --output "$out/spectral_7" \
  --angles 90 --separations 4.69 16 --wavelength-count 7
.venv/bin/python "$study/run_study.py" fisher --output "$out/spectral_11" \
  --angles 90 --separations 4.69 16 --wavelength-count 11
.venv/bin/python "$study/analyze_followup.py" --history --fisher "$out/fisher_angles" \
  --noisy "$out/noisy_pilot" "$out/noisy_expansion" "$out/"{XI_BOO,36_OPH,ALPHA_CEN}_noisy \
  --target-forward "$out/"{XI_BOO,36_OPH,ALPHA_CEN}_forward --field-check "$out/field_angles" \
  --spectral "$results/fisher" "$out/spectral_7" "$out/spectral_11" --output "$out/review"
.venv/bin/python -m pytest -q "$study/test_followup.py"
```
