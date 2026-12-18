# A05 native pupil sampling and resampling investigation

## Native map and resampling implementation

The packaged diffractive pupil (`src/dluxshera/data/pupils/diffractive_pupil.npy`) is a
2048×2048 float32 array of phase values in units of π radians, with 5 unique values
(0, 0.25, 0.5, 0.75, 1.0) and no continuous intermediate structure — it is a quantized
phase mask, not an analog OPD map. `SheraThreePlaneOptics` (`src/dluxshera/components/optics.py:316-336`)
loads it, and when the runtime pupil grid (`optics.pupil_npix`, 256 at nominal) differs
from the native 2048 samples, resamples with `scale_array` (`src/dluxshera/utils/utils.py:73-76`),
a bilinear (`order=1`) `jax.scipy.ndimage.map_coordinates` interpolation onto the new grid before
converting phase to OPD via `dlu.phase2opd`. The interpolation uses neighboring input values and has no explicit antialiasing filter,
so frequencies above the output Nyquist can alias into the resampled map.

The illuminated pupil transmission (circular aperture, M2 obscuration, struts) is built
independently on its own `pupil_oversample × wf_npixels` grid and is unaffected by the DP
resampling at a fixed runtime grid. Phase interpolation changes the complex pupil field
even when aperture amplitude is unchanged. Propagated and detector-captured flux can also
change as the phase and runtime pupil sampling change.

## Native carrier and the explicit grating

A circular-aperture Fraunhofer check (`scripts/pupil_audit.py`, `final_checks.md`) finds the native
2048-sample map's dominant high-frequency peak at ±256 cycles across the 0.22 m aperture (≈132″ at
550 nm), i.e. at the Nyquist limit of a 512-sample grid and twice the Nyquist of the current
256-sample runtime grid. This is **not the same carrier** as the 128-cycle, π/16-amplitude diagonal
sinusoidal grating used in the earlier rendering scripts (`scripts/figures.py` grating calculator):
the native map's carrier is axial (±X/±Y), roughly twice the explicit carrier's cycle count, and the
native map is a hard-quantized 5-level phase mask rather than a smooth sinusoid. The explicit
128-cycle grating does not reproduce or explain the native 256-cycle axial carrier; their relationship
is unresolved and remains an open question (not assumed to be the intended first-order flight
spectrum in either direction).

## Convergence study: matched DP/no-DP forward images and flux

`scripts/pupil_sampling_study.py` reuses the exact C05/A05 build path (`SHERA_FLIGHT_3P_CONV`
preset, Alpha Cen registry geometry, seeded 0.3 nm M1/M2 WFE, 3-wavelength SED, fixed detector
sampling 256² at 0.1232069″/pixel, 3× oversampling, fixed incident photon budget), varying only
`optics.pupil_npix` (and the derived `wf_npixels`) at 256, 512, 1024, and native 2048 (no phase-map resampling). Detector sampling, field of view, incident flux, optical
state and the 23-parameter inference definition are all held fixed. Results in
`Results/proposal_response/A05_adora_methodology/pupil_sampling/`.

**Forward images and flux** (`pupil_sampling/forward/`): captured detector flux is stable to
better than 0.3% across 256→2048 for both pupils (DP: 9.344M→9.321M e⁻, −0.24%; no-DP:
10.254M→10.225M e⁻, −0.29%). The full-image relative L2 difference from the native (2048) render
falls monotonically: DP 2.9% (256) → 1.6% (512) → 0.8% (1024); no-DP 0.41% → 0.15% → 0.10%. The
central image is therefore closer to converged at 1024 than at 256, and the DP image (which carries
the resampled phase structure) is more sensitive to sampling than the phase-neutral image, as
expected.

**Fisher information** (`pupil_sampling/fisher/`, full 23-column serial-JVP Jacobian at 256, 512,
1024 in the original study): the public-API relative Fisher cross-check (`fim_theta`) stays below ~1.3×10⁻¹⁴ at every
sampling (`pupil_sampling_fisher_summary.csv`). A1-A3 (separation, source nuisances, plate scale —
no WFE) are essentially sampling-invariant: conditional and marginal separation/scale σ change by
well under 1% from 256 to 1024 for both pupils. **A4 (adds the 16 M1/M2 Zernike coefficients) is
not converged at 256.** The A4 marginal separation σ grows with sampling — DP: 1.945 → 2.049 →
2.180 µas (+12% from 256 to 1024); no-DP: 3.491 → 4.192 → 4.929 µas (+41%) — driven by the A4
condition number growing from 1.16×10⁶ (DP, 256) to 6.6×10⁶ (DP, 1024) and from 3.7×10⁶ (no-DP,
256) to 6.6×10⁷ (no-DP, 1024). Three independent linear-algebra methods (eigendecomposition,
direct solve, pseudoinverse) agree on each value, and central finite differences confirm the
underlying Jacobian columns are numerically accurate (relative L2 ≤1.1×10⁻⁸) at every sampling, so
this is a genuine degeneracy effect, not a numerical artifact: M1 Z4 and M2 Z4 (defocus) become
more nearly degenerate — and the resulting near-null Fisher eigenvalue smaller — as pupil sampling
increases, which is plausible since finer sampling better resolves the (near-identical, Nyquist-limited)
optical structure involved in distinguishing the two mirrors’ defocus signatures. The changes in the weak eigenvalues and marginal correlations quantify the degeneracy directly.

| npix | DP A4 σ_sep (µas) | no-DP A4 σ_sep (µas) | DP/no-DP info ratio | A4 condition number (DP / no-DP) |
| --- | ---: | ---: | ---: | ---: |
| 256  | 1.945 | 3.491 | 3.22 | 1.16×10⁶ / 3.70×10⁶ |
| 512  | 2.049 | 4.192 | 4.18 | 3.60×10⁶ / 1.59×10⁷ |
| 1024 | 2.180 | 4.929 | 5.11 | 6.60×10⁶ / 6.61×10⁷ |
| 2048 | 2.243 | 5.229 | 5.43 | 1.26×10⁷ / 2.31×10⁸ |

The original 256–1024 summaries remain under `pupil_sampling/`. The
[response checks](../response_figures/numerical_checks.md) describe the native run
and link its configuration to the regenerated comparison tables.

## Native matched Fisher completion

The full 23-column pair at 2048 samples is saved under `pupil_sampling/native_fisher/`.
Both new PSFs reproduce their saved 2048 forward renders. The 1024-point central
24″-square relative image differences are 0.81% (DP) and 0.096% (phase-neutral).
At 2048, the modeled detector captures 9.321 million e⁻ with DP and 10.225 million
e⁻ with phase-neutral optics, at 10.367 million incident photons per 50 ms in both cases.

Native A4 fractional plate-scale σ is **0.615 ppm with DP and 1.849 ppm with
phase-neutral optics**, up from 0.324/1.014 ppm at 1024. Separation changes less,
from 2.180/4.929 to 2.243/5.229 µas. The native no-DP/DP σ ratios are 2.331 for
separation and 3.008 for scale. Log flux, contrast and both Z11 coefficients
favor the phase-neutral pupil. M1/M2 Z4 marginalized correlations are −0.954
(DP) and −0.997 (phase-neutral). The smallest one-frame study-scaled eigenvalues
are 2.53×10⁻⁴ and 2.63×10⁻⁵, respectively. The two cases remain full rank at
the study cutoff. The likelihood Gram, eigenvalue spectrum and covariance
were checked with Jacobian SVD, eigendecomposition and direct linear solves.
The public Fisher separation cross-check differs by at most 1.3×10⁻¹⁴.

The native pair took 1,059 s inside the runner, with 702 s for DP and 351 s
for the phase-neutral control. The first case overlapped the C05 checks.
A memory snapshot during the first case measured 13.3 GiB resident on the
64 GiB host. The detailed peak resource counters were unavailable.
The response figure uses 2048 samples for its PSFs, covariance and ratios.
The replicated retrieval panel uses the historical 256-point static model.

## Robustness of the original A05 conclusions

Across the tested sampling grids, **the phase-neutral pupil gives better A1/A2 separation
precision** when instrument calibration is fixed. **The DP gives better A3/A4 separation
precision** with free plate scale (A3) and with both mirrors’ low-order wavefront coefficients
also jointly estimated (A4). Both pupils retain all 23 directions at the study rank cutoff.
The A4 results in `findings.md` and `final_checks.md` refer to the nominal 256-sample
pupil. The full A4 covariance remains sensitive to optical discretization. A native
phase-map calculation removes the phase-map interpolation step, while propagation-grid,
spectral and detector discretization remain separate questions.

## Claims requiring revision

- `findings.md`'s T03 table (A4 DP/phase-neutral marginal σ of 1.945/3.491 µas separation and
  0.174/0.367 ppm scale) and the stated "44% improvement" / "DP/no-DP ratio" figures for A4 should
  be qualified as 256-sample-pupil values with an unresolved, monotonically-growing sampling
  sensitivity, not as converged flight-geometry numbers.
- `final_checks.md`'s A4 parity/eigenmode medians (M1/M2 even/odd conditional and marginalized
  information) are also 256-sample values subject to the same caveat, since they derive from the
  same Jacobian family.
- A1-A3 quantitative claims (conditional/marginal separation and scale σ without WFE, rank, the
  qualitative pupil ordering) are not materially affected and do not require revision.
