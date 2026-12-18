# A05 final observability checks

The original Alpha Cen geometry, detector, noise and incident photometry were retained. Each pupil pair uses the same mirror coefficient vectors. The 1 nm trial scales the original direction. Seeds 5202 and 5203 each give independent M1/M2 vectors at 0.3 nm norm. Norms are per mirror in coefficient space. The 11-sample trial uses the original state and band edges, with target SEDs resampled and overall flux and contrast preserved.

## Parity and sign

Pupil inversion multiplies a Zernike by `(−1)^n` for radial order `n`. Even modes here are defocus Z4, astigmatism Z5/Z6 and spherical Z11. Odd modes are coma Z7/Z8 and trefoil Z9/Z10. In the ideal in-focus Fourier image of a real, centrosymmetric pupil, an even phase perturbation and its negative yield the same intensity. Its linear derivative vanishes at zero. An odd-fold, non-centrosymmetric phase pattern can produce a sign-sensitive reference field. The ADORA control has additional asymmetry and phase diversity from the struts, multi-plane propagation, off-axis sources and detector. An exact inversion symmetry is therefore an idealized limit.

A direct zero-state sign test injected +1 and −1 nm of M1 defocus with every other low-order coefficient zero. With the same nominal DP pixel weights, the per-frame weighted norm of the signed image difference is **68.17 with DP and 13.16 with phase-neutral optics**. The corresponding norms of the sign-even image change are **0.979 and 4.940**. Thus sign sensitivity is stronger with the DP and measurable in both modeled pupils. This single-axis test and the local Fisher rank do not establish global nonlinear uniqueness across all mirror combinations. [Sign test and pupil audit](../../../../Results/proposal_response/A05_adora_methodology/final_checks/pupil_audit.json)

## Spectral sidelobes

The native 2048² packaged phase map includes high-frequency axial structure. The circular-aperture Fraunhofer inspection at 550 nm shows paired axial peaks at **±132.01″** (256 cycles across 0.22 m, about 859 µm period), plus weaker harmonics at integer multiples. The carrier center spans approximately **127.09–136.93″** over the modeled band. The nominal detector spans only ±15.77″ per axis and each stellar center is within 4.73″ of the midpoint per axis. These peak locations lie far outside the modeled field. The 256² pupil used by the Fisher run has a Nyquist limit of 128 cycles across the aperture and cannot represent the native carrier as a resolved grating. The audit locates the features in the map and verifies their exclusion from the modeled detector; design provenance, intended spectral orders, and on-sky resolving power require independent evidence. [Phase map and Fourier audit](../../../../Results/proposal_response/A05_adora_methodology/final_checks/pupil_audit.png) · [SHERA science concept §5.2](https://arxiv.org/html/2608.04250v1#S5.SS2)

The A05 plate-scale and WFE results use the central structured astrometric images, including their extended diffraction structure inside the modeled field, with fixed wavelength bins, component SEDs and bandpass. The dedicated first-order spectra would supply separate information about spectral shape or effective wavelength. For a comparison with Langker (2025), Chapters 2–4, keep the central-image and satellite-spectrum pixel regions explicit and compare conditional and marginalized information after adding wavelength or spectral-state columns and their calibration assumptions. The present Jacobian has no such columns, so it cannot establish joint wavelength and plate-scale recovery. The cited thesis chapters were not available for verification here. [Related Langker et al. spectral-information paper](https://arxiv.org/abs/2610.41092)

## Machine-readable products

- [Observability CSV](../../../../Results/proposal_response/A05_adora_methodology/final_checks/observability.csv) contains rank at three relative thresholds, separation and plate-scale errors, and their projection into excluded modes.
- [Per-parameter CSV](../../../../Results/proposal_response/A05_adora_methodology/final_checks/parameter_information.csv) contains conditional information (F_{ii}) and marginalized information (1/\mathrm{Var}(q_i)) per frame in the original scaled coordinates. Mirror columns use 1 nm per unit of (q). [Parity summary](../../../../Results/proposal_response/A05_adora_methodology/final_checks/parity_information.csv) reports medians across the four coefficients in each mirror/parity group.
- Each state/pupil directory stores the Fisher, scaled eigenvectors, reference and rank mask, and covariance when full rank. The new runs include physical and weighted Jacobians, images, and resolved configs. The reference inputs remain in the original A05 calculation. [Run manifest](../../../../Results/proposal_response/A05_adora_methodology/final_checks/run.json)
- The pupil audit retains Fourier grids, axis metadata and signed image arrays. The Fraunhofer check uses a circular aperture to locate the carrier. It is separate from the detector propagation and its noise model.

Run `scripts/final_checks.py <fresh-results-child>` from the repository root, using a fresh child of the original A05 results root and the repository venv. Run `scripts/pupil_audit.py <same-child>` after the zero-state pair is present. `final_checks.py --summarize-only` rebuilds the tables from existing Jacobians.

## Quantitative results

All 12 matrices, including the two preserved reference matrices, have rank 23/23 at the original relative eigenvalue cutoff of 10⁻¹⁰ and at 10⁻⁸ and 10⁻¹². Their smallest scaled eigenvalues are 2.69 × 10⁻⁷ to 9.04 × 10⁻⁷ times the largest. No prior, damping or eigenvalue floor enters the likelihood inversion. For an excluded mode, the analysis withholds coordinate uncertainties when the coordinate has a detectable projection into the excluded subspace, and only saves a full covariance for full rank.

| Reference state | Separation σ, DP / phase-neutral (µas) | Scale σ, DP / phase-neutral (ppm) |
| --- | ---: | ---: |
| Zero WFE | 1.9450 / 3.4918 | 0.1740 / 0.3688 |
| 0.3 nm, original | 1.9451 / 3.4913 | 0.1739 / 0.3671 |
| 1 nm, original direction | 1.9452 / 3.4910 | 0.1736 / 0.3631 |
| 0.3 nm, seed 5202 | 1.9449 / 3.4882 | 0.1740 / 0.3679 |
| 0.3 nm, seed 5203 | 1.9452 / 3.4885 | 0.1740 / 0.3698 |
| 0.3 nm, original, 11 wavelengths | 1.8671 / 3.5017 | 0.1659 / 0.3670 |

These are 1,800 s static A4 marginal likelihood forecasts. Conditional separation and scale in the three-wavelength runs stay near 0.7995 µas and 0.0728 ppm with DP, versus 0.6487 µas and 0.0648 ppm with phase-neutral optics. At 11 wavelengths they are 0.7811 µas and 0.0707 ppm with DP, versus 0.6409 µas and 0.0642 ppm with phase-neutral optics. Thus the 11-sample calculation preserves the conditional trade-off and the joint observability gain. It improves the nominal DP marginal separation bound by 4.0% and changes the phase-neutral result by 0.3%. It represents only one geometry and bandpass.

| Zero-state group | Conditional information, DP / phase-neutral | Marginalized information, DP / phase-neutral |
| --- | ---: | ---: |
| M1 even | 943 / 36.6 | 0.145 / 0.0122 |
| M2 even | 271 / 12.1 | 0.0270 / 0.00350 |
| M1 odd | 1648 / 3686 | 0.243 / 0.586 |
| M2 odd | 1495 / 2426 | 0.0374 / 0.0906 |

Each entry is the median per-coefficient information in a group in nm⁻² per frame. The DP raises the median conditional even information by 25.8× on M1 and 22.3× on M2. After marginalizing all other columns, the median gains are 11.9× and 7.7×. The odd-mode medians favor the phase-neutral pupil. The same ordering holds at 11 wavelengths, where the median even marginalized gains are 10.1× and 6.5×. The comparison isolates the effect of the packaged DP as a whole. It does not isolate the causal contribution of odd-fold symmetry from other design features.

- **Defocus** at zero sees conditional gains of 22.8× on M1 and 22.7× on M2, with marginal gains of 5.5× and 3.1×.
- **Astigmatism** sees conditional gains of 21.8–24.1× across the four coefficients and marginal gains of 12.0–12.8×.
- **Coma and trefoil** have higher conditional and marginalized information without DP for every zero-state coefficient in this comparison.
- **Spherical aberration** sees conditional gains of 29.6× and 27.3× on M1 and M2. The individual marginalized information falls to 65% and 64% of the phase-neutral values as the other modes compensate. This is an important exception to inferring mirror observability from image sensitivity alone.

The five new paired runs took 225 s on local CPU, with about 45–47 s per pupil for the 11-wavelength case. The audit took about 14 s. Ten focused A05 tests passed, covering paired state, rank, singular handling and baseline products. [Verification](../../../../Results/proposal_response/A05_adora_methodology/final_checks/verification.txt)
