# Response numerical checks

## A05 native pupil pair

The matched 2048² pupil Fisher pair finished in 1,059 s in the runner
(1,073 s process wall time), with 702 s for DP and 351 s for phase-neutral optics.
The native DP case overlapped both C05 jobs. A 13.3 GiB resident memory snapshot
was taken during the first case on a 64 GiB host. MacOS restricted the peak RSS
counter in the timing wrapper. Both case archives and the completed manifest
were written before the wrapper reported that restriction.

The resulting A4 separation σ is 2.243/5.229 µas and fractional plate-scale σ
is 0.615/1.849 ppm (DP/phase-neutral). The σ ratios are 2.331 for separation and
3.008 for scale. The native map removes phase interpolation; it leaves the
three-plane propagation, spectral quadrature and detector discretizations to
be assessed separately. See the [pupil sampling report](../A05_adora_methodology/pupil_sampling.md)
and the generated `A05_sampling_summary.csv`, `A05_psf_comparison.csv`,
`A05_parameter_ratios.csv` and paired likelihood NPZs for the entire comparison.

## C05 pupil sampling

The 512-point check changes only the pupil grid, retaining the 256² detector and its 0.1232069″ pixels. The run contains three registry-geometry equal-flux targets and four controlled PA-90° cases. The likelihood is A4 at 1,800 s equivalent, with 36,000 repetitions of the 50 ms reference. Values below are marginalized separation σ.

| Case | 256-point σ (µas) | 512-point σ (µas) | Relative comparison, 256 → 512 |
| --- | ---: | ---: | --- |
| Alpha Cen | 1.945 | 2.049 | Reference |
| Xi Boo | 1.805 | 1.834 | 0.928 → 0.895 of Alpha Cen |
| 36 Oph | 1.363 | 1.432 | 0.701 → 0.699 of Alpha Cen |
| 4.69″, A:B 0.991 | 1.337 | 1.405 | 0.473 → 0.465 of 16″ at matching contrast |
| 16″, A:B 0.991 | 2.827 | 3.022 | Wide reference |
| 4.69″, A:B 7.015 | 1.840 | 1.876 | 0.636 → 0.615 of 16″ at matching contrast |
| 16″, A:B 7.015 | 2.893 | 3.051 | Wide reference |

The absolute σ increases by 1.6–6.9% in this subset. The sampled relative ordering survives: the two closer registry targets retain smaller σ than Alpha Cen, the controlled 4.69″ cases retain smaller σ than their matched 16″ cases, and the high-contrast penalty remains greater at 4.69″ (33%) than at 16″ (1%) at 512 points. The complete controlled plot uses 256 points throughout. The 512-point subset establishes persistence over this refinement step and leaves higher-sampling convergence and intermediate grid points open.

The source transform implements A:B as `F_A/F_B`, with `F_A = F_total × ratio/(1+ratio)` and `F_B = F_total/(1+ratio)`. The baseline manifests and reruns confirm 10,366,968 incident photons per 50 ms in every equal-flux and controlled-contrast case. The registry comparison retains each target’s component spectra, separation, position angle and contrast. The controlled contrast sweep keeps Alpha Cen's component SED shapes.

## C05 expanded detector

The 384² detector spans 47.31″ on a side at the same physical sampling, up from 31.54″. At 61 Cyg’s registry separation of 32.185″, the two image peaks in the wider field are 32.13″ apart with approximately 10.90″ and 7.45″ clearance to the nearest edge. The nominal field's brightest isolated features are only 27.96″ apart because the other stellar core is clipped. The wider image captures both cores and surrounding modeled diffraction structure. Its outer five-pixel border still contains 0.60% of the captured counts, and the finite field omits more distant diffraction structure. The detector map builder conditions the packaged maps to the larger ROI and uses reflect padding when the input map is smaller.

| Quantity | 256² field | 384² field |
| --- | ---: | ---: |
| 61 Cyg captured incident fraction, native and equal flux | 59.32% | 91.29% |
| 61 Cyg native σ (µas) | 79.30 | 60.69 |
| 61 Cyg equal-flux σ (µas) | 6.452 | 4.769 |
| Alpha Cen equal-flux σ (µas) | 1.945 | 1.771 |
| 61 Cyg equal-flux σ / Alpha Cen σ | 3.317 | 2.692 |
| Xi Boo equal-flux σ / Alpha Cen σ | 0.928 | 0.985 |
| HR 2667/8 equal-flux σ / Alpha Cen σ | 1.932 | 1.881 |

All seven equal-flux forecasts were rerun at 384² for Figure C05(c). At equal flux, the field expansion reduces σ by 3.3–26.1% depending on target. Alpha Cen improves by 8.9%, so the normalization uses its wider-field result. At native flux, the wider-field Xi Boo and HR 2667/8 checks change σ by −0.7% and −2.0%, respectively. The standalone native/equal comparison uses the original 256² runs for both curves and marks the 61 Cyg clipping.

The 512-point check took 524 s inside the runner (552 s including startup), and the 384² check took 474 s (511 s with startup). These CPU runs overlapped with the native A05 calculation. MacOS restricted the detailed `time -l` hardware counters.

## Regeneration

From the repository root, choose unused numerical output directories when reproducing the runs. The saved commands used the following paths.

```sh
.venv/bin/python work/experiments/proposal_response/A05_adora_methodology/scripts/pupil_sampling_study.py --output Results/proposal_response/A05_adora_methodology/pupil_sampling/native_fisher --npix 2048 --stage fisher
.venv/bin/python work/experiments/proposal_response/response_figures/c05_checks.py pupil Results/binary_overlap_study/response_pupil
.venv/bin/python work/experiments/proposal_response/response_figures/c05_checks.py roi Results/binary_overlap_study/response_roi
.venv/bin/python work/experiments/proposal_response/response_figures/generate.py
SHERA_REVIEW_OUTPUT=Results/proposal_response/response_figures/notebook .venv/bin/python work/experiments/proposal_response/review/execute.py
```
