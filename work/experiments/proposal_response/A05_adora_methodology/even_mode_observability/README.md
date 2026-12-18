# Even-mode wavefront observability investigation

[Findings](findings.md) · [Results](../../../../../Results/proposal_response/A05_adora_methodology/even_mode_observability/)

Investigates why the phase-neutral ("no-DP") SHERA three-plane model retains
finite first-order sensitivity to even Zernike aberrations (Z4 defocus, Z5/Z6
astigmatism, Z11 spherical), despite the ideal-Airy expectation that a real
centrosymmetric pupil's even-mode derivative should vanish at zero
aberration. This was raised as a direct question about the existing A05
DP/no-DP precision-gain comparison and is answered here with new,
diagnostic-scale (256-point pupil) experiments that reuse the existing A05
render/Fisher infrastructure.

## Reproduce

```bash
export MPLCONFIGDIR=/private/tmp/shera-a05-mpl PYTHONDONTWRITEBYTECODE=1
study=work/experiments/proposal_response/A05_adora_methodology/even_mode_observability
out=Results/proposal_response/A05_adora_methodology/even_mode_observability
.venv/bin/python "$study/scripts/ideal_symmetry.py" "$out/ideal_symmetry" --npix 256
.venv/bin/python "$study/scripts/field_diversity.py" "$out/field_diversity"
.venv/bin/python "$study/scripts/mechanism_trace.py" "$out/mechanism_trace"
.venv/bin/python "$study/scripts/sign_test.py" "$out/sign_test"
.venv/bin/python "$study/scripts/separation_sweep.py" "$out/separation_sweep"
.venv/bin/python "$study/scripts/wfe_amplitude_sweep.py" "$out/wfe_amplitude_sweep"
.venv/bin/python "$study/scripts/conditional_vs_marginal.py" "$out/conditional_vs_marginal" \
  --field-diversity-root "$out/field_diversity"
.venv/bin/python "$study/scripts/figures.py" --root "$out"
.venv/bin/python -m pytest -q -p no:cacheprovider "$study/scripts/test_common.py"
```

## Scripts

| Script | Investigates |
| --- | --- |
| `ideal_symmetry.py` | §2 ideal control: ideal-circular and SHERA-aperture single-plane (Fraunhofer) models reproduce the expected even-mode null to ~1e-7–1e-8 relative to the odd-mode control. |
| `field_diversity.py` | §3 principal experiment: single on-axis/at-A/at-B stars (S1-S3), nominal binary (S4), coincident binary (S5), DP/no-DP. Verifies `I_binary = I_A + I_B` at machine precision. |
| `mechanism_trace.py` | §4 mechanism isolation: scans plane separation, M1-M2 relay magnification, and M2 clipping to identify which three-plane structural element introduces the even-mode leakage. |
| `sign_test.py` | §5 signed D_sign/D_even sweep across S1-S5, Z4/Z5/Z6/Z7/Z11, ±0.01/0.1/1.0 nm, with AD-vs-finite-difference cross-checks. |
| `separation_sweep.py` | §6 (P1): conditional and nuisance-projected Fisher info vs. Alpha Cen separation 0-16″. |
| `wfe_amplitude_sweep.py` | §7 (P1): conditional Fisher info vs. nominal per-mirror WFE norm 0-1 nm RMS. |
| `conditional_vs_marginal.py` | §8: nested conditional → single-mirror-marginalized → both-mirrors-marginalized DP precision gain, reproducing the Z11 marginalized reversal seen in the original A05 comparison. |
| `figures.py` | Builds F1-F5 from the saved arrays above. |
| `common.py` | Shared system builders (reusing the C05/A05 `SHERA_FLIGHT_3P_CONV` build path) and Jacobian/Fisher helpers. |
| `test_common.py` | Unit tests: ideal even-mode null, three-plane binary additivity, Fisher decomposition sanity. |

All diagnostic sweeps run at 256-point pupil sampling per the task's compute
priorities; the mechanism identified in `mechanism_trace.py` (the magnified
M1→M2→M1 Fresnel relay, not pupil discretization) is not itself a sampling
artifact — its magnitude is roughly stable (within ~40%) from 64 to 512
points (see `mechanism_trace.json`'s `sampling_scan`).

## Notes on parameter units

`SheraThreePlaneOptics` pre-scales its Zernike basis by `1e-9` internally, so
`p1_layers.m1_aperture.coefficients` / `p2_layers.m2_aperture.coefficients`
are set in **plain nanometers** when assigned directly via `.set(...)`
(as in `mechanism_trace.py`/`sign_test.py`), in contrast to
`SheraTwoPlaneOptics` (used in `ideal_symmetry.py`/`field_diversity.py`'s
two-plane control), whose `coefficients` are in **meters** OPD with no
internal rescaling. This was confirmed empirically (see `common.py`'s
inline note and the AD-vs-finite-difference cross-check in `sign_test.py`,
which converges to <1e-6 relative error once the correct convention is used).
