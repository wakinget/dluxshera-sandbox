"""Shared helpers for the A05 even-mode observability investigation.

Reuses the C05/A05 build path (``SHERA_FLIGHT_3P_CONV`` preset, ``SheraBinder``,
``fim_theta``) so every experiment script here is a thin driver over the same
numerical machinery already validated by the existing A05 study.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import dLux
import dLux.layers as dll
import dLux.utils as dlu
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "C05_binary_overlap"))
from run_study import (  # noqa: E402
    ARCSEC_PER_RADIAN, FRAME_S, NOISE, PRESET, WFE_SEED, ParameterStore,
    bind_optics, bind_source, expected_noise_variance, fim_theta, get_target_spec,
    resolve_detector_noise_spec,
)

from dluxshera.components.optics import SheraThreePlaneOptics, SheraTwoPlaneOptics  # noqa: E402
from dluxshera.config.io import load_user_config  # noqa: E402
from dluxshera.config.resolver import resolve_config  # noqa: E402
from dluxshera.systems.base import SheraBinder, compose_forward_spec  # noqa: E402

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
NOLL_NAMES = {4: "Z4", 5: "Z5", 6: "Z6", 7: "Z7", 8: "Z8", 9: "Z9", 10: "Z10", 11: "Z11"}
EVEN_NOLL = (4, 5, 6, 11)
ODD_NOLL = (7, 8, 9, 10)


def alpha_cen_component_position_as(separation_as, position_angle_deg, x0_as=0.0, y0_as=0.0):
    """Return (x, y) arcsec for Alpha Cen A and B using dLuxToliman's convention.

    Mirrors ``dLuxToliman.AlphaCen.xy_positions``: r = separation / 2,
    sep_vec = r * (sin(PA), cos(PA)), stars at midpoint +/- sep_vec.
    """
    r = separation_as / 2.0
    phi = np.deg2rad(position_angle_deg)
    sep_vec = np.array([r * np.sin(phi), r * np.cos(phi)])
    pos_vec = np.array([x0_as, y0_as])
    a_xy = pos_vec + sep_vec
    b_xy = pos_vec - sep_vec
    return a_xy, b_xy


def wfe_vector(seed, norm_nm, size=8):
    """Return a seeded unit-norm-times-``norm_nm`` Zernike coefficient vector."""
    if norm_nm == 0:
        return np.zeros(size)
    rng = np.random.default_rng(seed)
    draw = rng.normal(size=size)
    return norm_nm * draw / np.linalg.norm(draw)


def build_system_at(
    source_kind,
    *,
    npix=256,
    target_key="ALPHA_CEN",
    separation_as=None,
    position_angle_deg=None,
    x_position_as=0.0,
    y_position_as=0.0,
    log_flux_total=None,
    contrast=None,
    wavelengths_m=None,
    weights=None,
    m1_wfe_norm_nm=0.0,
    m2_wfe_norm_nm=0.0,
    wfe_seed=WFE_SEED,
    exposure_time_s=FRAME_S,
):
    """Build a (system, store, binder) triple at a given pupil sampling and source kind.

    ``source_kind`` is one of ``"single_star"`` or ``"binary_target"``. Geometry,
    flux, contrast and WFE are overridden after resolving the nominal
    ``SHERA_FLIGHT_3P_CONV`` preset so every experiment uses exactly the same
    structural configuration as the existing A05 study, varying only what the
    caller asks for.
    """
    system = resolve_config(load_user_config(
        config_path=None, system_preset=PRESET, experiment_preset=None,
    ))["system"]
    system["optics"]["pupil_npix"] = npix
    system["detector"]["layers"] = [
        layer for layer in system["detector"]["layers"]
        if layer["name"] not in {"jitter", "smear"}
    ]

    target = get_target_spec(target_key)
    if separation_as is None:
        separation_as = target.nominal_separation_as
    if position_angle_deg is None:
        position_angle_deg = target.nominal_position_angle_deg

    if source_kind == "single_star":
        single_star_cfg = {
            "kind": "single_star",
            "exposure_time_s": exposure_time_s,
            "x_position_as": x_position_as,
            "y_position_as": y_position_as,
            "log_flux_total": 7.0 if log_flux_total is None else log_flux_total,
        }
        if wavelengths_m is not None:
            single_star_cfg["wavelengths_m"] = list(wavelengths_m)
            single_star_cfg["n_lambda"] = len(wavelengths_m)
            if weights is not None:
                single_star_cfg["weights"] = list(weights)
        else:
            single_star_cfg["wavelength_m"] = system["source"].get("wavelength_m", 550e-9)
            single_star_cfg["bandwidth_m"] = system["source"].get("bandwidth_m", 40e-9)
            single_star_cfg["n_lambda"] = system["source"].get("n_lambda", 3)
        system["source"] = single_star_cfg
    elif source_kind == "binary_target":
        system["source"].update(kind="binary_target", target=target_key, exposure_time_s=exposure_time_s)
    else:
        raise ValueError(f"Unsupported source_kind: {source_kind!r}")

    spec = compose_forward_spec(system)
    store = ParameterStore.from_spec_defaults(spec).refresh_derived(spec)

    overrides = {}
    if source_kind == "binary_target":
        overrides["source.separation_as"] = separation_as
        overrides["source.position_angle_deg"] = position_angle_deg
        overrides["source.x_position_as"] = x_position_as
        overrides["source.y_position_as"] = y_position_as
        if log_flux_total is not None:
            overrides["source.log_flux_total"] = log_flux_total
        if contrast is not None:
            overrides["source.contrast"] = contrast
    overrides["optics.primary.zernike_coeffs_nm"] = wfe_vector(wfe_seed, m1_wfe_norm_nm)
    overrides["optics.secondary.zernike_coeffs_nm"] = wfe_vector(wfe_seed + 1, m2_wfe_norm_nm)
    store = store.replace(overrides)

    binder = SheraBinder(system, spec, store)
    return system, store, binder


def set_single_wfe_coefficient(binder, mirror, noll_index, value_nm, noll_indices=range(4, 12)):
    """Return optics with every coefficient zero except ``noll_index`` on ``mirror``."""
    layer_key = "p1_layers.m1_aperture.coefficients" if mirror == "M1" else "p2_layers.m2_aperture.coefficients"
    noll_list = list(noll_indices)
    coeffs = np.zeros(len(noll_list))
    coeffs[noll_list.index(noll_index)] = value_nm
    return binder.optics.set(layer_key, jnp.asarray(coeffs))


def zero_dp(optics):
    """Return optics with the M1 diffractive-pupil OPD zeroed (the A05 phase-neutral control)."""
    return optics.set("p1_layers.dp.opd", jnp.zeros_like(optics.dp.opd))


def build_two_plane_optics(aperture="shera", npix=256, noll_indices=None, coefficients=None,
                            mask=None, dp_design_wavel=550e-9):
    """Build a ``SheraTwoPlaneOptics`` instance for the ideal-symmetry control.

    ``aperture="ideal"`` gives a clean circular pupil (no M2 obscuration, no
    struts). ``aperture="shera"`` reproduces the SHERA M1 aperture geometry
    (obscuration + struts) in a single Fraunhofer propagation, i.e. without
    the M2 plane or Fresnel step of the three-plane model.
    """
    common = dict(
        wf_npixels=npix, psf_npixels=npix, oversample=3,
        psf_pixel_scale=0.1232069, mask=mask, dp_design_wavel=dp_design_wavel,
        noll_indices=np.asarray(noll_indices) if noll_indices is not None else None,
        coefficients=np.asarray(coefficients) if coefficients is not None else None,
    )
    if aperture == "ideal":
        return SheraTwoPlaneOptics(m1_diameter=0.220, m2_diameter=0.0, n_struts=0, strut_width=0.0, **common)
    if aperture == "shera":
        return SheraTwoPlaneOptics(m1_diameter=0.220, m2_diameter=0.025, n_struts=4,
                                    strut_width=0.002, strut_rotation_deg=45.0, **common)
    raise ValueError(f"Unsupported aperture: {aperture!r}")


def render_point_source_image(optics, wavelengths_m, weights, flux, position_rad=(0.0, 0.0)):
    """Render a monochromatic/broadband point-source image through ``optics`` (two-plane model)."""
    position = jnp.asarray(position_rad, dtype=float)
    return optics.propagate(jnp.asarray(wavelengths_m), position, jnp.asarray(weights) * flux)


def render_and_jacobian(system, binder, optics, point, scales, labels, *, keys):
    """Compute a serial-JVP image Jacobian and its Fisher cross-check.

    Mirrors ``render_reference.render_case`` / ``pupil_sampling_study.fisher_case``
    but takes an explicit ``keys`` tuple so callers can restrict (or extend) the
    differentiated parameter set beyond the full 23-parameter A05 vector.
    """
    optics = optics.set("wf_npixels", int(optics.wf_npixels)).set("psf_npixels", int(optics.psf_npixels))
    source_keys = [k for k in keys if k.startswith("source.")]
    optical_keys = [k for k in keys if k.startswith("optics.")]
    source_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in source_keys)
    optical_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in optical_keys)

    sizes = [np.atleast_1d(binder.base_forward_store.get(key)).shape[0]
              if binder.forward_spec.get(key).shape else 1 for key in keys]
    offsets = np.cumsum([0, *sizes])

    def split(theta):
        return {key: theta[offsets[i]] if sizes[i] == 1 else theta[offsets[i]:offsets[i + 1]]
                for i, key in enumerate(keys)}

    def predict(theta):
        values = split(theta)
        state = ParameterStore.from_dict(values)
        source = bind_source(binder.source, state, cfg=system, bindings=source_bindings) if source_bindings else binder.source
        optical = bind_optics(optics, state, optical_bindings) if optical_bindings else optics
        return dLux.Telescope(optical, source, binder.detector).model()

    render = jax.jit(predict)

    @jax.jit
    def derivative(theta, direction):
        return jax.jvp(predict, (theta,), (direction,))[1]

    mu = np.asarray(render(point))
    if mu.dtype != np.float64 or np.min(mu) < 0 or not np.isfinite(mu).all():
        raise ValueError("Expected finite nonnegative float64 counts.")
    noise = resolve_detector_noise_spec(system, NOISE, strict=True)
    variance = np.asarray(expected_noise_variance(mu, noise_cfg=NOISE, detector_noise=noise, variance_floor=0.5))
    directions = np.diag(scales)
    jac = np.stack([np.asarray(derivative(point, direction)) for direction in directions], axis=-1)
    raw = jac / scales
    white = raw / np.sqrt(variance[..., None])
    white_sep = white[..., 0] * scales[0]
    check = fim_theta(lambda q: jnp.asarray(mu) + q[0] * jac[..., 0], jnp.zeros(1), variance)
    api_relative = float(abs(float(check[0, 0]) / np.sum(white_sep**2) - 1))
    return {
        "model": mu, "variance": variance, "jacobian_raw": raw, "jacobian_weighted": white,
        "scales": scales, "labels": np.array(labels), "truth": point,
        "public_fisher_relative_error": api_relative,
    }


def decompose(matrix, rtol=1e-10):
    """Eigendecompose a Fisher matrix with a relative rank cutoff (A05 convention)."""
    eigenvalues, vectors = np.linalg.eigh(matrix)
    keep = eigenvalues > rtol * max(eigenvalues[-1], 0)
    dominant = np.argmax(np.abs(vectors), axis=0)
    vectors = vectors * np.sign(vectors[dominant, np.arange(len(dominant))])
    covariance = (vectors / eigenvalues) @ vectors.T if keep.all() else None
    return eigenvalues, vectors, keep, covariance


def residualize(column, nuisance, rtol=1e-10):
    """Remove the identifiable nuisance-column subspace from ``column`` (A05 convention)."""
    coefficients = np.linalg.lstsq(nuisance, column, rcond=np.sqrt(rtol))[0]
    return column - nuisance @ coefficients


def signed_difference_metrics(image_plus, image_minus, image_zero):
    """Return (D_sign, D_even) per the task's normalized signed/symmetric metrics."""
    norm0 = np.linalg.norm(image_zero)
    d_sign = np.linalg.norm(image_plus - image_minus) / norm0
    d_even = np.linalg.norm(image_plus + image_minus - 2 * image_zero) / norm0
    return float(d_sign), float(d_even)
