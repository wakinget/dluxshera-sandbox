"""Unit tests for the even-mode observability shared helpers."""

from pathlib import Path
import sys

import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

jax.config.update("jax_enable_x64", True)


def test_ideal_single_plane_even_mode_null():
    """An ideal centrosymmetric pupil gives a near-zero D_sign for even Zernikes,
    far below the odd-mode (coma) control at matching amplitude."""
    optics0 = c.build_two_plane_optics(aperture="ideal", npix=64, noll_indices=(4, 7),
                                        coefficients=(0.0, 0.0))
    image0 = np.asarray(c.render_point_source_image(optics0, [550e-9], [1.0], 1e6))

    def sign_test(idx, amp_m):
        coeffs = [0.0, 0.0]
        coeffs[idx] = amp_m
        optics_plus = c.build_two_plane_optics(aperture="ideal", npix=64, noll_indices=(4, 7),
                                                 coefficients=coeffs)
        coeffs_minus = [0.0, 0.0]
        coeffs_minus[idx] = -amp_m
        optics_minus = c.build_two_plane_optics(aperture="ideal", npix=64, noll_indices=(4, 7),
                                                  coefficients=coeffs_minus)
        plus = np.asarray(c.render_point_source_image(optics_plus, [550e-9], [1.0], 1e6))
        minus = np.asarray(c.render_point_source_image(optics_minus, [550e-9], [1.0], 1e6))
        return c.signed_difference_metrics(plus, minus, image0)

    d_sign_even, _ = sign_test(0, 1e-7)
    d_sign_odd, _ = sign_test(1, 1e-7)
    assert d_sign_even < 1e-4 * d_sign_odd


def test_binary_additivity_three_plane():
    """I_binary == I_A + I_B and J_binary == J_A + J_B at matching spectra/flux."""
    from dluxshera.components.sources import compute_source_flux_diagnostics

    npix = 48
    separation_as, position_angle_deg = 9.765, 14.508
    a_xy, b_xy = c.alpha_cen_component_position_as(separation_as, position_angle_deg)

    _, binary_store, binary_binder = c.build_system_at(
        "binary_target", npix=npix, separation_as=separation_as, position_angle_deg=position_angle_deg)
    diag = compute_source_flux_diagnostics("binary_target", binary_store)
    flux_a, flux_b = float(diag["component_fluxes"]["primary"]), float(diag["component_fluxes"]["secondary"])
    wavelengths_m = np.asarray(binary_binder.source.wavelengths) * 1e-9
    weights_a = np.asarray(binary_binder.source.weights)[0]
    weights_b = np.asarray(binary_binder.source.weights)[1]

    _, _, binder_a = c.build_system_at("single_star", npix=npix, x_position_as=float(a_xy[0]),
                                        y_position_as=float(a_xy[1]), log_flux_total=np.log10(flux_a),
                                        wavelengths_m=wavelengths_m, weights=weights_a)
    _, _, binder_b = c.build_system_at("single_star", npix=npix, x_position_as=float(b_xy[0]),
                                        y_position_as=float(b_xy[1]), log_flux_total=np.log10(flux_b),
                                        wavelengths_m=wavelengths_m, weights=weights_b)

    image_binary = np.asarray(binary_binder.model())
    image_a = np.asarray(binder_a.model())
    image_b = np.asarray(binder_b.model())
    relative = np.linalg.norm(image_binary - (image_a + image_b)) / np.linalg.norm(image_binary)
    assert relative < 1e-9


def test_decompose_and_residualize_consistency():
    rng = np.random.default_rng(0)
    design = rng.normal(size=(200, 5))
    fisher = design.T @ design
    eigenvalues, vectors, keep, covariance = c.decompose(fisher)
    assert keep.all()
    np.testing.assert_allclose(covariance @ fisher, np.eye(5), atol=1e-6)

    residual = c.residualize(design[:, 0], design[:, 1:])
    # Residual should be orthogonal (approximately) to the nuisance columns.
    assert np.max(np.abs(residual @ design[:, 1:])) < 1e-6 * np.linalg.norm(design[:, 0])
