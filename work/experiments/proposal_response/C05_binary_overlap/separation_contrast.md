# C05 controlled separation and contrast sensitivity (Task 4)

## Method

`contrast_sensitivity_study.py` extends the existing C05 Fisher study to a controlled 6×4 grid of
separation (4.69, 6.714, 8, 9.765, 12.7, 16″ — spanning the closest historical science target,
XI_BOO, through the existing wide 16″ reference) and A:B flux ratio (0.991, 2.148, 3.366, 7.015 —
drawn directly from the target registry: 36_OPH, 61_CYG, ALPHA_CEN, XI_BOO). Total incident flux
and each component's SED shape are held fixed at the Alpha Cen value throughout; only separation
and contrast vary. One representative position angle (90°) is used, matching the existing C05 PA
90° baseline. A2 and A4 are evaluated (A4 is the full 23-parameter inference set including M1/M2
WFE); A3 is also recorded for plate-scale coupling context.

## Results

Full grid: `separation_contrast/separation_contrast_grid.csv`. Figure:
`separation_contrast/separation_contrast_sweep.png` (three panels: absolute σ_sep vs. separation,
relative σ_sep vs. the 16″ reference at matched contrast, and A4 separation-plate-scale
correlation).

- **Absolute uncertainty** is lower at 4.69″ than at 16″ at every tested contrast, by a
  factor of ~1.6-2.1× (e.g. at A:B=3.366, close to Alpha Cen's own ratio: 2.83 µas at 16″ → 1.48 µas
  at 4.69″). This matches the existing C05 finding that A4 marginal separation information improves
  at smaller separation when plate scale is free, now confirmed across the full sampled contrast
  range rather than at one fixed photometry.
- **Relative uncertainty** (σ/σ at 16″, same contrast) ranges 0.47-0.64 at 4.69″ and generally rises toward 1.0 at 16″ across all four contrasts — the closer-separation advantage holds at
  every tested flux ratio, though it weakens somewhat as the binary becomes more unequal (0.47 at
  A:B=0.99 vs. 0.64 at A:B=7.02, both at 4.69″).
- **Contrast dependence at fixed separation**: more unequal binaries (higher A:B) have a higher A4 uncertainty at the highest contrast than at near-equal flux at every tested separation — e.g. at 4.69″, σ_sep rises from 1.34 µas (A:B=0.99, near-equal)
  to 1.84 µas (A:B=7.02, most unequal), a 38% increase holding total flux and separation fixed. The
  effect shrinks at wider separation (16″: 2.83 → 2.89 µas, a 2% spread) — contrast sensitivity is
  strongest where the components overlap most.
- **Plate-scale coupling**: the A4 separation-plate-scale correlation stays positive (0.47–0.89
  across the grid) and generally grows with separation, consistent with the existing
  C05/A05 finding that wider, more separated pairs couple separation and scale more strongly; this
  coupling is not materially contrast-dependent in the sampled range.
- Captured detector fraction falls smoothly from ~90.5% (4.69″) to ~88.7% (16″) and is
  contrast-insensitive at fixed separation (varies by <0.02 percentage points across contrasts at
  each separation) — the wide reference retains overlapping wings and is not strictly nonoverlapping
  at any tested contrast.

## Caveats

- Uses the existing 256-point pupil approximation; the A4 (WFE-inclusive) absolute magnitudes carry
  the same pupil-sampling caveat documented in `A05_adora_methodology/pupil_sampling.md` — A2 (no
  WFE) trends are not subject to this caveat.
- One PA (90°) only, per task scope; the existing C05 multi-angle sweep (`followup.md`) shows up to
  ~4.6% A4 spread across sampled PAs at fixed separation/contrast, which is not resampled here.
- No new Monte Carlo retrievals; this is a static Fisher forecast only.

## Response figure follow-up

The [512-point subset](../response_figures/numerical_checks.md) explicitly checks
4.69″ and 16″ at A:B = 0.991 and 7.015. The ratio of close to wide A4 σ changes from
0.473 to 0.465 at near-equal flux and from 0.636 to 0.615 at high contrast. The
complete 256-point sweep remains the uniform configuration for Figure C05(b).
At A:B = 7.015 the 6.714″ forecast is about 0.005 µas below the 4.69″ result,
and at 16″ the A:B = 2.148 forecast is about 0.002 µas below the near-equal case.
The close-to-wide and contrast endpoint comparisons are more robust than strict
monotonicity across every sampled point.
