# C05 seven-target equal-flux comparison (Task 3)

## Method

`equal_flux_study.py` evaluates all seven curated science targets at their registry geometry
(2027.0 separation, PA, A:B contrast, component SED shapes unchanged) in two photometric states:

- **native**: each target's own total incident in-band photon flux, derived from its Johnson-V
  magnitudes/SED files via the existing source-photometry builder.
- **equal_flux**: `source.log_flux_total` overridden so the total incident in-band photon count
  exactly matches Alpha Cen's (verified to machine precision — see `manifest.json`), with contrast,
  separation, PA and SED shape otherwise identical to the native state.

Both states share the same `SHERA_FLIGHT_3P_CONV` optics/detector configuration, 256-point pupil
(the existing A05/C05 numerical approximation — see the pupil-sampling caveat below), seeded 0.3 nm
M1/M2 WFE, and the full 23-parameter (A4) inference definition, so native vs. equal-flux pairs are
comparable term-for-term. The Alpha Cen/Alpha Cen pair is a self-consistency check: it reproduces
the existing A05 A4 marginal separation σ (1.9450515 µas) to 7 significant figures, confirming the
Fisher construction matches the production pipeline. (An earlier draft of this script divided the
weighted Jacobian by `scales` twice, which silently produced a badly conditioned, rank-deficient
Fisher matrix; this was caught by the Alpha Cen/Alpha Cen identity check and fixed before any other
result was reported.)

## Field coverage

Captured native-flux detector fraction ranges from 90.1–90.5% for the five targets within 12″
(XI_BOO, 36_OPH, 70_OPH, ALPHA_CEN, P_ERI), 87.1% for HR_2667_2668 (21.9″), and only **59.3% for
61 Cyg (32.2″)** — the widest target's native separation puts one stellar core and substantial PSF structure outside the nominal 256-pixel/31.5″ detector field. This is a genuine
geometric clipping effect, not a bug: projection and the off-center placement of the unequal-flux components matter in addition to separation. The 61 Cyg comparison below should be
read as **field-of-view-limited**, not purely photon- or geometry-limited — a wider detector crop
or mosaic would be needed to compare unclipped captured flux at that separation.

## Results

Full table: `equal_flux/seven_target_comparison.csv`. Figure: `equal_flux/seven_target_comparison.png`.

| Target | Sep (″) | PA (°) | A:B flux ratio | Native total photons | Normalized total photons | Native A4 σ_sep, 1800s (µas) | Equal-flux A4 σ_sep, 1800s (µas) | Equal-flux σ / Alpha Cen σ | Captured fraction (native) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XI_BOO | 4.690 | 286.461 | 7.015 | 124,475 | 10,366,968 | 17.44 | 1.805 | 0.93 | 0.905 |
| 36_OPH | 5.236 | 137.129 | 0.991 | 148,372 | 10,366,968 | 12.05 | 1.363 | 0.70 | 0.904 |
| 70_OPH | 6.714 | 115.704 | 5.439 | 199,659 | 10,366,968 | 13.10 | 1.732 | 0.89 | 0.903 |
| ALPHA_CEN | 9.765 | 14.508 | 3.366 | 10,366,968 | 10,366,968 | 1.945 | 1.945 | 1.00 | 0.901 |
| HR_2667_2668 | 21.916 | 123.243 | 3.292 | 61,965 | 10,366,968 | 55.87 | 3.757 | 1.93 | 0.871 |
| P_ERI | 11.444 | 184.024 | 1.120 | 76,021 | 10,366,968 | 27.62 | 2.132 | 1.10 | 0.899 |
| 61_CYG | 32.185 | 154.399 | 2.148 | 98,077 | 10,366,968 | 79.30 | 6.452 | 3.32 | 0.593 (FOV-limited) |

The native-flux A4 forecasts are dominated by each target's much lower photon budget relative to
Alpha Cen (62k-200k incident photons vs. 10.4M) — native σ_sep spans 12-79 µas, roughly an order of
magnitude worse than Alpha Cen across the fainter targets. Normalizing to equal incident flux
removes the total incident photon-budget difference while retaining geometry, contrast and component spectra: at equal flux, four of six non-Alpha-Cen targets
(XI_BOO, 36_OPH, 70_OPH, P_ERI) have A4 separation uncertainty *better than or comparable to* Alpha
Cen (0.70-1.10×), driven by their closer separations and higher overlap, consistent with the
existing C05 controlled-geometry finding that A4 separation information improves at smaller
separation when plate scale is free. HR_2667_2668 and 61_CYG are worse even at equal flux (1.93×
and 3.32×) — for 61 Cyg this is confounded by the field-of-view clipping above, so its 3.32×
equal-flux penalty should not be read as a pure separation/contrast effect without a wider-field
rerun.

30 s representative forecasts (same table, `*_30s_*` columns) show the same qualitative ordering;
A1 at 30 s ranges 6.1-7.1 µas at equal flux across all seven targets versus 46-83 µas at native flux
for the six fainter targets. These are static-model Fisher forecasts, not new Monte Carlo
retrievals, and are kept distinct from the historical Table 9 observation-level posterior
uncertainties (`C05_binary_overlap/README.md`/`followup.md`), which used actual noisy draws under a
different campaign and photometry.

## Caveats

- Pupil sampling uses the existing 256-point numerical approximation, not the higher-sampled grids
  investigated in Task 2 (`pupil_sampling.md`). Task 2 found A4 (WFE-inclusive) marginal separation
  uncertainty is not converged at 256 samples and grows substantially (up to +41% for the
  phase-neutral control at 1024 samples); the same caveat applies to every A4 number in this table.
  A1-A3 (no WFE) are stable to <1% under resampling, so the native/equal-flux *A1 ratios* above are
  robust even though the absolute A4 values are not.
- 61 Cyg's native-flux comparison is confounded by field-of-view clipping (59% captured); its
  equal-flux comparison may also be affected to a lesser degree, since it uses the same 256-pixel
  detector crop.
- No new Monte Carlo retrievals were run for this task, per scope.

## Response figure follow-up

The [targeted checks](../response_figures/numerical_checks.md) retain the original
table above and add a matched 384²-ROI comparison for all seven equal-flux targets
at 0.1232069″ per pixel. At 61 Cyg, the wider field recovers both cores and raises
capture from 59.3% to 91.3%. Native/equal-flux A4 σ changes from 79.30/6.45 to
60.69/4.77 µas. Alpha Cen changes from 1.945 to 1.771 µas, so the equal-flux
61 Cyg ratio changes from 3.32 to 2.69 when both use the wider field. Approximate
wing loss remains. The independent 512-point pupil check at the nominal field
retains the relative advantage of the Xi Boo and 36 Oph equal-flux forecasts
against Alpha Cen.
