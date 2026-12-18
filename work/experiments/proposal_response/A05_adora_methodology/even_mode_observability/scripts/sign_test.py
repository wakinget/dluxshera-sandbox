"""A05 even-mode investigation, P0 step 5: positive/negative aberration signatures.

Generalizes the existing A05 ``pupil_audit.py`` sign test across the S1-S5
source configurations, Zernikes Z4/Z5/Z6/Z7/Z11, and amplitudes
+/-0.01/0.1/1.0 nm, for the DP and no-DP three-plane model. Computes the
normalized signed-image difference D_sign and the symmetric response D_even,
and cross-checks automatic differentiation against central finite
differences for a representative nonzero case.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import dLux
import jax
import jax.numpy as jnp
import numpy as np

import common as c

NPIX = 256
NOLL_SET = (4, 5, 6, 7, 11)
NOLL_POSITIONS = {noll: idx for idx, noll in enumerate(range(4, 12))}
AMPLITUDES_NM = (0.01, 0.1, 1.0)


def render_with_coefficient(optics, binder, mirror, noll_idx, value_nm):
    """Render with one Zernike coefficient set to ``value_nm`` (plain nanometers;
    ``SheraThreePlaneOptics`` pre-scales its basis by 1e-9 internally)."""
    layer_key = "p1_layers.m1_aperture.coefficients" if mirror == "M1" else "p2_layers.m2_aperture.coefficients"
    coeffs = jnp.zeros(8).at[noll_idx].set(value_nm)
    o2 = optics.set(layer_key, coeffs)
    return dLux.Telescope(o2, binder.source, binder.detector).model()


def sign_sweep(optics, binder, mirror="M1"):
    image0 = np.asarray(render_with_coefficient(optics, binder, mirror, 0, 0.0))
    rows = {}
    for noll in NOLL_SET:
        idx = NOLL_POSITIONS[noll]
        per_amp = []
        for amp_nm in AMPLITUDES_NM:
            plus = np.asarray(render_with_coefficient(optics, binder, mirror, idx, amp_nm))
            minus = np.asarray(render_with_coefficient(optics, binder, mirror, idx, -amp_nm))
            d_sign, d_even = c.signed_difference_metrics(plus, minus, image0)
            per_amp.append({"amplitude_nm": amp_nm, "d_sign": d_sign, "d_even": d_even})
        rows[f"Z{noll}"] = per_amp
    return image0, rows


def ad_vs_finite_difference(optics, binder, mirror="M1", noll=4, step_nm=0.01):
    idx = NOLL_POSITIONS[noll]
    layer_key = "p1_layers.m1_aperture.coefficients" if mirror == "M1" else "p2_layers.m2_aperture.coefficients"

    def predict(coeffs):
        return dLux.Telescope(optics.set(layer_key, coeffs), binder.source, binder.detector).model()

    direction = jnp.zeros(8).at[idx].set(1.0)
    ad_deriv = np.asarray(jax.jvp(predict, (jnp.zeros(8),), (direction,))[1])

    steps_nm = (0.001, 0.01, 0.1, 1.0)
    checks = []
    for step in steps_nm:
        plus = np.asarray(predict(jnp.zeros(8).at[idx].set(step)))
        minus = np.asarray(predict(jnp.zeros(8).at[idx].set(-step)))
        finite = (plus - minus) / (2 * step)
        denom = np.linalg.norm(ad_deriv)
        absolute_diff = float(np.linalg.norm(finite - ad_deriv))
        relative = absolute_diff / denom if denom > 1e-12 else None
        checks.append({"step_nm": step, "absolute_l2_diff": absolute_diff, "relative_l2_diff": relative})
    return {"ad_deriv_norm": float(np.linalg.norm(ad_deriv)), "finite_difference_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)

    separation_as, position_angle_deg = 9.765, 14.508
    a_xy, b_xy = c.alpha_cen_component_position_as(separation_as, position_angle_deg)

    ref_system, ref_store, ref_binder = c.build_system_at(
        "binary_target", npix=NPIX, separation_as=separation_as, position_angle_deg=position_angle_deg)
    from dluxshera.components.sources import compute_source_flux_diagnostics
    diag = compute_source_flux_diagnostics("binary_target", ref_store)
    flux_a, flux_b, total_flux = (float(diag["component_fluxes"]["primary"]),
                                   float(diag["component_fluxes"]["secondary"]), float(diag["total_flux"]))
    wavelengths_m = np.asarray(ref_binder.source.wavelengths) * 1e-9
    weights_a = np.asarray(ref_binder.source.weights)[0]
    weights_b = np.asarray(ref_binder.source.weights)[1]

    configs = {
        "S1_on_axis": c.build_system_at("single_star", npix=NPIX, x_position_as=0.0, y_position_as=0.0,
                                          log_flux_total=np.log10(total_flux), wavelengths_m=wavelengths_m,
                                          weights=weights_a),
        "S2_at_A": c.build_system_at("single_star", npix=NPIX, x_position_as=float(a_xy[0]),
                                      y_position_as=float(a_xy[1]), log_flux_total=np.log10(flux_a),
                                      wavelengths_m=wavelengths_m, weights=weights_a),
        "S3_at_B": c.build_system_at("single_star", npix=NPIX, x_position_as=float(b_xy[0]),
                                      y_position_as=float(b_xy[1]), log_flux_total=np.log10(flux_b),
                                      wavelengths_m=wavelengths_m, weights=weights_b),
        "S4_binary_nominal": (ref_system, ref_store, ref_binder),
        "S5_binary_coincident": c.build_system_at("binary_target", npix=NPIX, separation_as=1e-6,
                                                     position_angle_deg=position_angle_deg),
    }

    summary = {"npix": NPIX, "cases": {}}
    for name, (system, store, binder) in configs.items():
        case_dir = args.output / name
        case_dir.mkdir(parents=True, exist_ok=True)
        case_summary = {}
        for pupil_name, optics in (("dp", binder.optics), ("no_dp", c.zero_dp(binder.optics))):
            image0, rows = sign_sweep(optics, binder, mirror="M1")
            np.savez_compressed(case_dir / f"{pupil_name}_image0.npz", image0=image0)
            case_summary[pupil_name] = rows
        summary["cases"][name] = case_summary

    # AD vs finite-difference cross-check on the representative S4/no-DP/Z4 case.
    s4_system, s4_store, s4_binder = configs["S4_binary_nominal"]
    summary["ad_vs_fd_check_S4_no_dp_Z4"] = ad_vs_finite_difference(
        c.zero_dp(s4_binder.optics), s4_binder, mirror="M1", noll=4)
    summary["ad_vs_fd_check_S4_dp_Z4"] = ad_vs_finite_difference(
        s4_binder.optics, s4_binder, mirror="M1", noll=4)

    summary["wall_s"] = perf_counter() - started
    (args.output / "sign_test_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"ad_vs_fd": {"no_dp": summary["ad_vs_fd_check_S4_no_dp_Z4"],
                                     "dp": summary["ad_vs_fd_check_S4_dp_Z4"]}}, indent=2))


if __name__ == "__main__":
    main()
