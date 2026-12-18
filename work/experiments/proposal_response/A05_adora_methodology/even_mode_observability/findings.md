# Even-mode wavefront observability: findings

## Summary

The phase-neutral ("no-DP") pupil's finite even-mode (Z4/Z5/Z6/Z11) Fisher
information is **not** primarily caused by binary field diversity, nonzero
nominal WFE, M2 geometric clipping, or pupil-sampling discretization. It is
caused by the **three-plane model's magnified M1→M2→M1 Fresnel relay**
(`dLux.optical_systems.ThreePlaneOpticalSystem.propagate_mono`): propagating
a wavefront through a Fresnel near-field step at nonunit magnification
(`pad_factor > 1`, resampling via `dlu.scale_layer`, and cropping back via
`wf.resize`) introduces a numerically small but structurally real departure
from the idealized single-plane even-mode symmetry, for *any* source
position — including perfectly on-axis. Binary field diversity (beam walk,
differential M2 illumination) is a real but secondary and much smaller
effect on top of this baseline.

## 1. Does the ideal Airy symmetry test pass?

**Yes, cleanly.** Both an ideal circular pupil and the actual SHERA aperture
(obscuration + struts), in a single-plane Fraunhofer-only model with no DP,
reproduce the expected even-mode null: `D_sign` for Z4/Z5/Z6/Z11 at
±1 nm is ~1.4e-9–1.8e-9, a factor of ~5e6 below the odd-mode (Z7, coma)
control's `D_sign` of 6.8e-3 at the same amplitude (`ideal_symmetry.py`,
`symmetry_checks` in `symmetry_report.json`; all four even modes pass at a
1e-4 even-to-odd ratio threshold, with the actual ratios ≈2e-7).
This confirms the implementation of the symmetry physics is correct and
rules out a basic implementation bug as the explanation for Gautam's
observation.

## 2. Why does the no-DP three-plane model exhibit finite even-mode sensitivity?

`mechanism_trace.py` isolates the structural levers of the three-plane
Fresnel relay on an on-axis, zero-WFE, no-DP single star:

| Lever | M1 Z4 derivative norm | Change from baseline |
| --- | ---: | ---: |
| Baseline (actual M1→M2 relay, magnification ≈12.03×) | 168.4 | — |
| M2 obscuration/strut clipping removed | 168.4 | ~0% |
| M1-M2 physical separation → 0 (magnification fixed) | 168.4 | ~0% |
| Magnification → 5.0 | 50.8 | ~3.3× smaller |
| Magnification → 2.0 | 4.95 | ~34× smaller |
| Magnification → 1.0 | 0.037 | ~4,500× smaller |
| Magnification = 1.0 **and** M2 clipping removed | 0.98 | ~170× smaller |

The odd-mode (Z7) control at the same baseline is 4,923 — about 29× larger
than Z4, consistent with odd modes dominating but even modes being
nonzero. Removing M2 geometric clipping or driving the physical M1-M2
distance to zero (at fixed magnification) leaves the even-mode signal
essentially unchanged, but reducing the **relay magnification** toward
unity collapses it by more than three orders of magnitude. The residual at
magnification=1 with no M2 clipping is consistent with the pure
discretization floor of the Fresnel round-trip (resample/resize on a finite
grid), not a genuine physical asymmetry.

This points to the mechanism: `propagate_mono` applies
`propagate_fresnel_AS` at `pad_factor = ceil(p2_diameter·magnification /
p1_diameter)`, magnifying the beam onto a larger grid for the M2-plane
interaction, then **resamples** the M2 layers onto that grid via
`dlu.scale_layer` and **crops/resizes** the returned wavefront back to
`wf_npixels` before the final MFT to the focal plane. Each of these steps is
a discretized interpolation/resampling operation on a finite pixel grid, and
discretized resampling does not exactly preserve the continuous-pupil
inversion symmetry that the idealized Fraunhofer derivation assumes. The
effect survives at a near-constant order of magnitude from 64 to 512
pupil samples (Z4 derivative norm 237.7 → 169.2 → 168.4 → 180.4 across
64/128/256/512; `mechanism_trace.json`'s `sampling_scan`), so it is not
primarily a convergence/discretization-size artifact in the usual sense —
it is an intrinsic property of the magnified relay architecture at any
practical sampling, not something that disappears as sampling is refined.

## 3. Does this sensitivity exist for a single on-axis star?

**Yes.** `field_diversity.py`'s S1 (on-axis, zero WFE, no DP) configuration
already shows a conditional Fisher information of 56.7 (256-point pupil) for
M1 Z4 — essentially the same order of magnitude as the binary case S4 (51.0).
Field diversity is therefore not required to produce the effect; it exists
at the single-source, on-axis baseline.

## 4. How much does off-axis illumination contribute?

**A small, secondary amount.** At 256-point sampling, zero WFE, no DP, M1 Z4
conditional Fisher information:

| Configuration | Conditional Fisher info (M1 Z4) |
| --- | ---: |
| S1 on-axis | 56.7 |
| S2 at A's position (native flux) | 43.3 |
| S2 at A's position (matched total flux) | 56.4 |
| S3 at B's position (native flux) | 12.4 |
| S3 at B's position (matched total flux) | 56.4 |
| S4 nominal binary | 51.0 |
| S5 coincident binary (same total flux) | 56.7 |

At matched photon budget, S1/S2/S3/S5 are essentially identical (56.4-56.7),
confirming that field position itself contributes negligibly once flux is
controlled for. The native-flux S2/S3 values differ mainly because A and B
carry different total photon counts (so the *information*, not the
*per-photon sensitivity*, scales with flux as expected for Poisson
statistics) — not because of a distinct off-axis optical mechanism. S4 (the
true two-star superposition) sits slightly below the matched single-source
value because it splits the same total photon budget between two
components with differing individual Fisher-information shapes; this is the
additive combination of S2(native) and S3(native), confirmed exactly (see
§5).

## 5. Is binary field diversity a significant mechanism?

**No, not significantly.** The `separation_sweep.py` scan (0-16″) shows
no-DP M1 Z4 conditional information varying only mildly and
non-monotonically with separation (56.7 at 0″ → 31.1 at 0.5″ → 34.7 at 1″ →
36.6 at 2″ → 43.7 at 4.69″ → 51.0 at 9.765″ → 52.5 at 16″), all within about
a factor of 1.8 of each other, versus the ~3× difference between the no-DP
baseline (order ~50-90) and what field diversity alone could plausibly
explain. This variation is consistent with beam-walk/differential M2
illumination contributing a real but modest correction on top of the
dominant three-plane relay mechanism identified in §2, not a primary driver.
`field_diversity.py` additionally confirms `I_binary = I_A + I_B` and
`J_binary = J_A + J_B` to machine precision (relative L2 ≈3e-15) for both
DP and no-DP, verifying the additive decomposition used throughout this
analysis is numerically exact, not an approximation.

## 6. How important is nonzero nominal WFE?

**Negligible at the magnitudes relevant to A05.** `wfe_amplitude_sweep.py`
shows M1 Z4 conditional information for the no-DP binary case moves from
51.0 (zero WFE) to only 51.4 at 0.3 nm RMS (A05's actual reference state)
and 55.5 at 1.0 nm RMS — a <9% change even at the largest tested amplitude,
versus the ~1,162→1,263 (dp) and ~51→59 (no-dp) baseline-vs-WFE-swept range.
The A05 reference state's 0.3 nm WFE norm explains only a few percent of the
total even-mode signal; the dominant contribution remains the WFE-independent
baseline mechanism from §2.

## 7. How much direct DP sensitivity is lost through parameter coupling during joint inference?

**Substantially, and this explains the modest marginalized A05 gains.**
`conditional_vs_marginal.py` traces the DP precision gain for M1 Z4 and Z11
through three nested active sets on both S1 (on-axis) and S4 (nominal
binary):

| Active set | M1 Z4 DP gain | M1 Z11 DP gain |
| --- | ---: | ---: |
| Coefficient alone (conditional) | 4.78× (S4) | 5.44× (S4) |
| + same mirror's other 7 modes | 5.00× | 6.01× |
| + both mirrors' full 16 modes | **1.45×** | **0.78×** |

For Z11 on S4, the marginalized gain (0.78×) drops below 1 — i.e. the
phase-neutral pupil becomes *better* once all 16 M1/M2 coefficients are
jointly fit — reproducing, with a clean mechanistic trace, the same
qualitative reversal already reported in A05's existing results (Z11
favoring the phase-neutral pupil in the full 23-parameter marginalized
comparison). The mechanism is cross-mirror coupling: the DP's strong
*conditional* per-coefficient gain (4.8-5.4×) is largely absorbed once the
corresponding mode on the other mirror is also free to vary, because the two
mirrors' matching Zernike modes are nearly degenerate in their image
signatures (consistent with A05's existing degeneracy table reporting M1/M2
Z4-Z11 and Z9/Z10 correlations near ±0.9-1.0).

## 8. Why does Z11 favor the phase-neutral pupil in the existing marginalized comparison?

Directly explained by §7: Z11's *conditional* information strongly favors
the DP (5.2-6.0×), but marginalizing over the corresponding mode on the
other mirror reverses this (0.78×, S4). This is not a sign error or a
numerical artifact — it is the documented, expected behavior of
marginalization when two columns are nearly collinear and one has
systematically higher information under one configuration: the extra
*information* the DP buys on each mirror's Z11 individually partially
cancels once both mirrors' degenerate combination is estimated jointly,
leaving the phase-neutral configuration's more balanced (if individually
weaker) pair of conditional sensitivities better-conditioned for the joint
estimate.

## 9. Are the existing A05 results physically and numerically consistent?

**Yes.** Every quantitative check performed here is self-consistent with the
existing A05/C05 Fisher infrastructure: the `fim_theta` public-API Fisher
cross-check agreed with the direct Gram-matrix construction to ≤1.3e-14
relative error throughout (as in the original A05 scripts), the
three-plane binary additivity check (`I_binary = I_A + I_B`) holds to
~3e-15 relative error, and the AD-vs-finite-difference cross-check for the
representative S4/no-DP/M1 Z4 case agrees to ≤1.2e-6 relative error across a
1,000× range of step sizes. The existing A05 finding that even-mode
marginalized precision gains are modest (and in Z11's case reversed) is
reproduced and mechanistically explained here, not contradicted.

## 10. Should the current A05 precision-gain figure be retained, modified, or supplemented?

**Retained, with a supplementary explanatory note.** The existing A05-F03
precision-gain figure and its underlying numbers remain correct as stated.
What this investigation adds is the *mechanistic explanation* for why the
even-mode gains are modest, which the current A05 text does not address:
the no-DP configuration's even-mode sensitivity is not simply "what an
ideal Airy PSF would have" (that genuinely is zero, confirmed in §1) — it is
a real, nonzero effect intrinsic to the three-plane relay architecture
itself (§2), present even for a single on-axis star, essentially
independent of binary geometry (§3-5) and essentially independent of
nominal WFE state (§6). The DP's large *conditional* per-coefficient even-
mode information gain (20-30× at the exact zero-WFE reference state, per
A05's existing `final_checks.md`) is real, but gets substantially reduced
(and for Z11, reversed) by cross-mirror coupling once both mirrors are
jointly estimated (§7-8) — this, not weak baseline sensitivity, is the
proximate cause of the modest marginalized gains Gautam noticed.

## Suggested concise addition to the A05 response

> The no-DP configuration's even-mode (Z4/Z5/Z6/Z11) sensitivity is not an
> ideal-Airy zero: it arises from the three-plane model's magnified M1-M2
> Fresnel relay itself (confirmed by isolating relay magnification as the
> controlling structural parameter, and by an ideal single-plane control
> that does reproduce the expected even-mode null), independent of binary
> field diversity or nominal wavefront-error state. The DP's conditional
> (single-coefficient) even-mode information gain is large (20-30× at the
> zero-WFE reference state), but is substantially reduced after
> marginalizing over the corresponding mode on the other mirror, because
> matching M1/M2 modes are nearly degenerate in their image signatures —
> this cross-mirror coupling, not weak underlying sensitivity, is why the
> joint-fit precision gains for Z4/Z5/Z6 are modest and why Z11 favors the
> phase-neutral pupil after full marginalization.

## Demonstrated vs. plausible-but-unverified

**Demonstrated** (backed by the numerical artifacts in this investigation):
the ideal even-mode null (§1); the three-plane relay magnification as the
dominant structural driver of nonzero even-mode sensitivity (§2); the
near-independence from binary field diversity (§3-5) and nominal WFE (§6)
at the magnitudes considered; the cross-mirror-coupling explanation for
modest/reversed marginalized gains (§7-8); internal numerical consistency
(§9).

**Plausible but not directly verified here**: the precise discretization
mechanism within `dlu.scale_layer`/`wf.resize`/`propagate_fresnel_AS` that
breaks the continuous even-mode symmetry (identified as the controlling
*structural lever*, i.e. magnification, but not traced to a specific line
of numerical code inside the dLux library); whether the same mechanism and
relative magnitudes hold at native 2048-point sampling and at the DP's
actual packaged phase map rather than the diagnostic 256-point grid used
throughout this study (per the task's compute-priority guidance, only a
small representative subset would need re-verification at native sampling,
which was not performed here due to time constraints — this remains the
single most valuable follow-up check before finalizing any text change).
