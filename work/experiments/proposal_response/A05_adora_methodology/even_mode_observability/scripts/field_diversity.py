"""A05 even-mode investigation, P0 step 3: isolate binary field diversity.

Compares five source configurations at zero nominal WFE through the actual
SHERA three-plane model (and, as a negative control, the single-plane
Fraunhofer model with the real SHERA aperture): a single on-axis star (S1),
single stars at Alpha Cen A's and B's nominal field positions (S2, S3), the
nominal Alpha Cen binary (S4), and coincident binary components at the
midpoint (S5). Each is rendered with and without the diffractive pupil (DP).

For S2/S3, both the component's actual photon flux and a common
total-photon-budget-matched flux are rendered, so sensitivity-per-photon can
be compared fairly against the binary case.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import common as c
from dluxshera.components.sources import compute_source_flux_diagnostics

NPIX = 256
NOLL_INDICES = tuple(range(4, 12))
WFE_KEYS = ("optics.primary.zernike_coeffs_nm", "optics.secondary.zernike_coeffs_nm")
REG_KEYS = ("source.x_position_as", "source.y_position_as")


def wfe_jacobian_for(system, binder, source_keys=()):
    """Serial-JVP Jacobian over 16 M1/M2 Zernike coefficients plus optional source keys."""
    keys = (*WFE_KEYS, *source_keys)
    point = np.concatenate([np.atleast_1d(binder.base_forward_store.get(k)) for k in keys])
    labels = [*(f"M1[Z{n}]" for n in NOLL_INDICES), *(f"M2[Z{n}]" for n in NOLL_INDICES), *source_keys]
    scales = np.array([1.0] * 16 + [1e-4] * len(source_keys))

    for name, optics in (("dp", binder.optics), ("no_dp", c.zero_dp(binder.optics))):
        yield name, c.render_and_jacobian(system, binder, optics, point, scales, labels, keys=keys)


def single_star_config(position_as, flux, npix=NPIX, wavelengths_m=None, weights=None):
    x_as, y_as = position_as
    system, store, binder = c.build_system_at(
        "single_star", npix=npix, x_position_as=float(x_as), y_position_as=float(y_as),
        log_flux_total=float(np.log10(flux)), wavelengths_m=wavelengths_m, weights=weights,
    )
    return system, store, binder


def binary_config(separation_as, position_angle_deg, npix=NPIX):
    return c.build_system_at(
        "binary_target", npix=npix, separation_as=separation_as, position_angle_deg=position_angle_deg,
    )


def two_plane_single_star_jacobian(position_as, flux, aperture="shera"):
    """Negative control: single-plane (no Fresnel, no M2) Jacobian over M1 Zernike only."""
    optics0 = c.build_two_plane_optics(aperture=aperture, npix=NPIX, noll_indices=NOLL_INDICES,
                                        coefficients=np.zeros(len(NOLL_INDICES)))
    position_rad = np.asarray(position_as) * c.ARCSEC_TO_RAD

    def predict(coeffs):
        optics = optics0.set("layers.aperture.coefficients", coeffs)
        return c.render_point_source_image(optics, [550e-9], [1.0], flux, position_rad)

    point = jnp.zeros(len(NOLL_INDICES))
    render = jax.jit(predict)
    mu = np.asarray(render(point))

    @jax.jit
    def derivative(theta, direction):
        return jax.jvp(predict, (theta,), (direction,))[1]

    scales = np.ones(len(NOLL_INDICES)) * 1e-9  # 1 nm steps, matching three-plane convention
    directions = np.diag(scales)
    jac = np.stack([np.asarray(derivative(point, d)) for d in directions], axis=-1)
    return {"model": mu, "jacobian_raw": jac / scales, "scales": scales,
            "labels": np.array([f"M1[Z{n}]" for n in NOLL_INDICES]), "truth": np.asarray(point)}


def check_binary_additivity(jac_a, jac_b, jac_binary, atol=1e-6):
    """I_binary == I_A + I_B and J_binary == J_A + J_B, for matching global parameter columns."""
    model_residual = float(np.linalg.norm(jac_binary["model"] - (jac_a["model"] + jac_b["model"])) /
                            np.linalg.norm(jac_binary["model"]))
    jac_residual = float(np.linalg.norm(jac_binary["jacobian_raw"] - (jac_a["jacobian_raw"] + jac_b["jacobian_raw"])) /
                          np.linalg.norm(jac_binary["jacobian_raw"]))
    return {"model_relative_l2": model_residual, "jacobian_relative_l2": jac_residual,
            "pass": bool(model_residual < 1e-9 and jac_residual < 1e-9)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)

    separation_as, position_angle_deg = 9.765, 14.508
    a_xy, b_xy = c.alpha_cen_component_position_as(separation_as, position_angle_deg)

    # Reference binary flux split (zero WFE, same photometry regardless of WFE norm).
    ref_system, ref_store, ref_binder = binary_config(separation_as, position_angle_deg)
    diag = compute_source_flux_diagnostics("binary_target", ref_store)
    flux_a = float(diag["component_fluxes"]["primary"])
    flux_b = float(diag["component_fluxes"]["secondary"])
    total_flux = float(diag["total_flux"])
    wavelengths_m = np.asarray(ref_binder.source.wavelengths) * 1e-9
    weights_a = np.asarray(ref_binder.source.weights)[0]
    weights_b = np.asarray(ref_binder.source.weights)[1]

    configs = {}

    # S1: single on-axis star, native total flux, using A's SED shape as a representative spectrum.
    configs["S1_on_axis"] = single_star_config((0.0, 0.0), total_flux, wavelengths_m=wavelengths_m, weights=weights_a)
    # S2: single star at A's position, two flux variants, A's actual SED shape.
    configs["S2_at_A_native_flux"] = single_star_config(a_xy, flux_a, wavelengths_m=wavelengths_m, weights=weights_a)
    configs["S2_at_A_matched_flux"] = single_star_config(a_xy, total_flux, wavelengths_m=wavelengths_m, weights=weights_a)
    # S3: single star at B's position, two flux variants, B's actual SED shape.
    configs["S3_at_B_native_flux"] = single_star_config(b_xy, flux_b, wavelengths_m=wavelengths_m, weights=weights_b)
    configs["S3_at_B_matched_flux"] = single_star_config(b_xy, total_flux, wavelengths_m=wavelengths_m, weights=weights_b)
    # S4: nominal Alpha Cen binary.
    configs["S4_binary_nominal"] = (ref_system, ref_store, ref_binder)
    # S5: coincident binary components at the midpoint (separation ~ 0).
    configs["S5_binary_coincident"] = binary_config(1e-6, position_angle_deg)

    results = {}
    for name, (system, store, binder) in configs.items():
        case_dir = args.output / name
        case_dir.mkdir(parents=True, exist_ok=True)
        case_summary = {}
        for pupil_name, jac in wfe_jacobian_for(system, binder):
            np.savez_compressed(case_dir / f"{pupil_name}.npz", **jac)
            case_summary[pupil_name] = {
                "public_fisher_relative_error": jac["public_fisher_relative_error"],
                "incident_photons": float(np.asarray(binder.source.raw_fluxes if hasattr(binder.source, "raw_fluxes") else binder.source.flux).sum()),
                "captured_detector_e": float(jac["model"].sum()),
                "conditional_fisher_diag": (jac["jacobian_weighted"].reshape(-1, len(jac["scales"])) ** 2).sum(axis=0).tolist(),
            }
        results[name] = case_summary

    # Single-plane negative control: Zernike-only Jacobians for S1/S2/S3/S4(sum)/S5.
    two_plane_dir = args.output / "two_plane_control"
    two_plane_dir.mkdir(exist_ok=True)
    tp_s1 = two_plane_single_star_jacobian((0.0, 0.0), total_flux)
    tp_s2 = two_plane_single_star_jacobian(a_xy, flux_a)
    tp_s3 = two_plane_single_star_jacobian(b_xy, flux_b)
    tp_binary_sum = {"model": tp_s2["model"] + tp_s3["model"],
                      "jacobian_raw": tp_s2["jacobian_raw"] + tp_s3["jacobian_raw"]}
    for name, jac in (("S1_on_axis", tp_s1), ("S2_at_A", tp_s2), ("S3_at_B", tp_s3)):
        np.savez_compressed(two_plane_dir / f"{name}.npz", **{k: v for k, v in jac.items() if k != "labels"})
    additivity_two_plane = check_binary_additivity(tp_s2, tp_s3, tp_binary_sum)

    # Three-plane additivity check: S4 binary vs S2(native)+S3(native) at matching columns.
    def load_case_jac(name, pupil):
        with np.load(args.output / name / f"{pupil}.npz") as data:
            return {k: data[k] for k in ("model", "jacobian_raw")}

    additivity_three_plane = {}
    for pupil in ("dp", "no_dp"):
        a_data = load_case_jac("S2_at_A_native_flux", pupil)
        b_data = load_case_jac("S3_at_B_native_flux", pupil)
        binary_data = load_case_jac("S4_binary_nominal", pupil)
        additivity_three_plane[pupil] = check_binary_additivity(a_data, b_data, binary_data)

    summary = {
        "npix": NPIX, "separation_as": separation_as, "position_angle_deg": position_angle_deg,
        "component_fluxes": {"A": flux_a, "B": flux_b, "total": total_flux},
        "results": results,
        "additivity_three_plane_S4_vs_S2+S3": additivity_three_plane,
        "additivity_two_plane_control": additivity_two_plane,
        "wall_s": perf_counter() - started,
    }
    (args.output / "field_diversity_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"additivity_three_plane": additivity_three_plane,
                       "additivity_two_plane": additivity_two_plane}, indent=2))


if __name__ == "__main__":
    main()
