"""A05 even-mode investigation, P0 step 2: ideal optical symmetry control.

Builds an ideal circular-pupil and an actual-SHERA-aperture single-plane
(Fraunhofer) model with no diffractive pupil, zero non-design aberrations,
and verifies the even-mode null: for a real centrosymmetric pupil amplitude
and an even Zernike phase perturbation, I(+a) == I(-a) and the first-order
signed derivative should vanish, while an odd-mode control (coma, Z7) should
show finite sign sensitivity. Repeats with the DP applied where supported.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

import common as c

NOLL_SET = (4, 5, 6, 11, 7)  # even modes + odd-mode (Z7, coma) control
AMPLITUDES_NM = (0.01, 0.1, 1.0)
WAVELENGTH_M = 550e-9
FLUX = 1.0e7


def run_case(aperture, mask, npix):
    optics0 = c.build_two_plane_optics(aperture=aperture, npix=npix, noll_indices=NOLL_SET,
                                        coefficients=np.zeros(len(NOLL_SET)), mask=mask)
    image0 = np.asarray(c.render_point_source_image(optics0, [WAVELENGTH_M], [1.0], FLUX))
    results = {}
    for noll in NOLL_SET:
        idx = NOLL_SET.index(noll)
        per_amp = []
        for amp_nm in AMPLITUDES_NM:
            coeffs = np.zeros(len(NOLL_SET))
            coeffs[idx] = amp_nm * 1e-9
            optics_plus = c.build_two_plane_optics(aperture=aperture, npix=npix, noll_indices=NOLL_SET,
                                                     coefficients=coeffs, mask=mask)
            coeffs_minus = coeffs.copy()
            coeffs_minus[idx] = -amp_nm * 1e-9
            optics_minus = c.build_two_plane_optics(aperture=aperture, npix=npix, noll_indices=NOLL_SET,
                                                      coefficients=coeffs_minus, mask=mask)
            image_plus = np.asarray(c.render_point_source_image(optics_plus, [WAVELENGTH_M], [1.0], FLUX))
            image_minus = np.asarray(c.render_point_source_image(optics_minus, [WAVELENGTH_M], [1.0], FLUX))
            d_sign, d_even = c.signed_difference_metrics(image_plus, image_minus, image0)
            per_amp.append({"amplitude_nm": amp_nm, "d_sign": d_sign, "d_even": d_even})
        results[f"Z{noll}"] = per_amp
    return image0, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--npix", type=int, default=256)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)

    native_dp = "src/dluxshera/data/pupils/diffractive_pupil.npy"
    summary = {"npix": args.npix, "wavelength_m": WAVELENGTH_M, "flux": FLUX, "cases": {}}
    for aperture in ("ideal", "shera"):
        for pupil_name, mask in (("no_dp", None), ("dp", native_dp)):
            image0, results = run_case(aperture, mask, args.npix)
            np.savez_compressed(args.output / f"{aperture}_{pupil_name}.npz", image0=image0)
            summary["cases"][f"{aperture}_{pupil_name}"] = results

    # Pass/fail: ideal, no-DP even modes should have D_sign well below the odd-mode (Z7) control
    # at matching amplitude, and well below an absolute tolerance set by numerical noise.
    checks = {}
    for noll in (4, 5, 6, 11):
        even_d_sign = [row["d_sign"] for row in summary["cases"]["ideal_no_dp"][f"Z{noll}"]]
        odd_d_sign = [row["d_sign"] for row in summary["cases"]["ideal_no_dp"]["Z7"]]
        ratios = [e / o for e, o in zip(even_d_sign, odd_d_sign)]
        checks[f"Z{noll}_vs_Z7_no_dp_ideal"] = {
            "even_d_sign": even_d_sign, "odd_d_sign_control": odd_d_sign,
            "even_to_odd_ratio": ratios,
            "pass": bool(max(ratios) < 1e-4),
        }
    summary["symmetry_checks"] = checks
    summary["wall_s"] = perf_counter() - started
    (args.output / "symmetry_report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
