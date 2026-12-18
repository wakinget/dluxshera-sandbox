import jax
import numpy as np
import pytest

from followup import covariance_summary, local_free
from run import Projection, Renderer, evaluate, paired_maps, standardized_maps


def test_scaled_projection_sign_exposure_and_stationarity():
    rng = np.random.default_rng(9)
    jac = rng.normal(size=(200, 5))
    scales = np.array([.01, .4, .2, 8., 12.])
    known = rng.normal(size=5)
    variance = rng.uniform(.5, 8., size=200)
    design = jac*scales/np.sqrt(variance[:, None])
    truth = rng.normal(size=200)
    model = truth - jac@known
    mismatch = (truth-model)/np.sqrt(variance)
    projection = Projection(design)
    np.testing.assert_allclose(projection.solve(mismatch)*scales, known, atol=1e-12)
    np.testing.assert_array_equal(projection.solve(np.zeros_like(mismatch)), np.zeros(5))
    for multiplier in (2., 36000.):
        np.testing.assert_allclose(Projection(design*np.sqrt(multiplier)).solve(
            mismatch*np.sqrt(multiplier))*scales, known, atol=1e-12)


def test_rank_deficiency_checks_separation_direction():
    design = np.c_[np.eye(4)[:, :2], np.eye(4)[:, 1]]
    projection = Projection(design)
    assert projection.keep.sum() == 2
    assert np.isfinite(projection.sigma_frame)
    assert np.isinf(Projection(design[:, [1, 0, 2]]).sigma_frame)
    assert np.isinf(Projection(np.zeros_like(design)).sigma_frame)


def test_paired_maps_and_amplitudes():
    z = standardized_maps(12, (12, 10))
    np.testing.assert_array_equal(z, standardized_maps(12, (12, 10)))
    assert not np.array_equal(z, standardized_maps(13, (12, 10)))
    isolated = paired_maps(z, .001, 0.) + paired_maps(z, 0., .002)
    np.testing.assert_array_equal(isolated, paired_maps(z, .001, .002))
    np.testing.assert_array_equal(isolated/2, paired_maps(z, .0005, .001))


def test_renderer_keeps_gain_map_fixed_and_scales_small_position_errors():
    jax.config.update("jax_enable_x64", True)
    renderer = Renderer()
    original = renderer.point
    shifted = original.copy()
    shifted[1:3] += np.array([2., -1.])*original[6]
    maps = standardized_maps(3, renderer.physical.shape[1:])
    delta = paired_maps(maps, 0, .001)
    expected = []
    for theta in (original, shifted):
        illumination = renderer.illumination(theta)
        warped = np.asarray(renderer.warp(illumination, renderer.zeros))
        mu = warped*renderer.physical[2]
        expected.append(mu)
        changed = np.asarray(renderer.predict(theta, delta))
        np.testing.assert_allclose(changed-mu, warped*delta[2], rtol=1e-8, atol=1e-10)
    assert np.linalg.norm(expected[0]-expected[1]) > 1
    first = expected[0]-np.asarray(renderer.predict(original, paired_maps(maps, 1e-5, 0)))
    second = expected[0]-np.asarray(renderer.predict(original, paired_maps(maps, 2e-5, 0)))
    assert np.linalg.norm(second-2*first)/np.linalg.norm(second) < 1e-4


def test_covariance_and_shared_local_projection_match_direct_solves():
    rng = np.random.default_rng(4)
    biases = rng.normal(size=(50, 4))
    indices = [0, 0, 2, 3]
    var, count = covariance_summary(biases, indices)
    assert var == pytest.approx(biases[:, indices].mean(axis=1).var(ddof=1))
    assert count == pytest.approx(biases[:, indices].var(axis=0, ddof=1).mean()/var)
    design = [rng.normal(size=(50, 4)) for _ in range(2)]
    y = rng.normal(size=(2, 50))
    blocks = [local_free(d, shared=[0, 1], local=[2, 3]) for d in design]
    compact = Projection(np.concatenate([r for _, r in blocks])).solve(
        np.concatenate([q.T @ yi for (q, _), yi in zip(blocks, y)]))
    full = np.zeros((100, 6))
    for i, d in enumerate(design):
        full[i*50:(i+1)*50, :2] = d[:, :2]
        full[i*50:(i+1)*50, 2+i*2:4+i*2] = d[:, 2:]
    np.testing.assert_allclose(compact, np.linalg.lstsq(full, y.ravel(), rcond=None)[0][:2])


def test_nonfinite_mismatch_is_retained_in_inventory():
    row, correction = evaluate(5, .001, .001, np.array([[np.nan]]), np.ones((1, 1)),
                               np.ones((1, 1)), Projection(np.ones((1, 1))), None, None)
    assert correction is None
    assert row["status"] == "failed"
    assert row["map_id"] == 5 and row["position"] == row["gain"] == .001
    assert "Nonfinite" in row["error"]
