"""Tests for the standalone collaborator-facing ``apply_photon_noise`` utility.

The function samples exact ``Poisson(expected_counts)`` with NumPy.  Tests
assert statistical behavior and reproducibility contracts; they never require
bitwise agreement with the JAX reference or with seed-scheduled pair paths.
"""

from __future__ import annotations

import numpy as np
import pytest

from dluxshera.ml import NoiseConfig, apply_pair_noise_numpy, apply_photon_noise


@pytest.mark.parametrize("lam", [0.5, 5.0, 50.0, 5000.0])
def test_poisson_mean_and_variance(lam):
    rng = np.random.default_rng(1)
    draws = apply_photon_noise(np.full((200_000,), lam), rng=rng)
    tol = 5.0 * np.sqrt(lam / draws.size)
    assert abs(draws.mean() - lam) < tol
    assert abs(draws.var() / lam - 1.0) < 0.03


def test_values_are_nonnegative_integers():
    out = apply_photon_noise(np.full((50, 50), 7.0), seed=0)
    assert np.all(out >= 0) and np.array_equal(out, np.round(out))


def test_zero_expected_counts_stay_zero():
    image = np.zeros((16, 16))
    image[3, 3] = 10.0
    out = apply_photon_noise(image, seed=3)
    mask = image == 0.0
    assert np.all(out[mask] == 0.0)


def test_negative_raises_by_default_and_clip_is_explicit():
    image = np.array([[-1.0, 4.0], [0.0, 9.0]])
    with pytest.raises(ValueError, match="non-negative"):
        apply_photon_noise(image, seed=0)
    out = apply_photon_noise(image, seed=0, negative_policy="clip")
    assert out[0, 0] == 0.0 and out.dtype == np.float32


def test_invalid_negative_policy_rejected():
    with pytest.raises(ValueError, match="negative_policy"):
        apply_photon_noise(np.ones(3), negative_policy="abs")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("policy", ["raise", "clip"])
def test_nonfinite_rejected(bad, policy):
    image = np.ones((4, 4))
    image[1, 2] = bad
    with pytest.raises(ValueError, match="finite"):
        apply_photon_noise(image, seed=0, negative_policy=policy)


def test_fixed_seed_is_reproducible_and_seeds_differ():
    image = np.full((32, 32), 20.0)
    a = apply_photon_noise(image, seed=42)
    assert np.array_equal(a, apply_photon_noise(image, seed=42))
    assert not np.array_equal(a, apply_photon_noise(image, seed=43))


def test_equivalent_generators_reproduce_and_state_advances():
    image = np.full((32, 32), 20.0)
    g1, g2 = np.random.default_rng(9), np.random.default_rng(9)
    first1, second1 = apply_photon_noise(image, rng=g1), apply_photon_noise(image, rng=g1)
    first2, second2 = apply_photon_noise(image, rng=g2), apply_photon_noise(image, rng=g2)
    assert np.array_equal(first1, first2) and np.array_equal(second1, second2)
    assert not np.array_equal(first1, second1)


def test_seed_matches_pcg64_generator_with_same_seed():
    image = np.full((8, 8), 12.0)
    gen = np.random.Generator(np.random.PCG64(5))
    assert np.array_equal(apply_photon_noise(image, seed=5), apply_photon_noise(image, rng=gen))


def test_seed_and_rng_together_rejected():
    with pytest.raises(ValueError, match="either seed or rng"):
        apply_photon_noise(np.ones(3), seed=1, rng=np.random.default_rng(1))


def test_non_generator_rng_rejected():
    with pytest.raises(TypeError):
        apply_photon_noise(np.ones(3), rng=np.random.RandomState(0))


def test_no_arguments_gives_fresh_realizations():
    image = np.full((64, 64), 30.0)
    assert not np.array_equal(apply_photon_noise(image), apply_photon_noise(image))


def test_batch_elements_and_repeated_images_are_independent():
    image = np.full((4, 64, 64), 40.0)
    out = apply_photon_noise(image, seed=7)
    for i in range(1, 4):
        r = np.corrcoef(out[0].ravel(), out[i].ravel())[0, 1]
        assert abs(r) < 0.06


def test_input_array_preserved_including_integer_and_list_inputs():
    image = np.full((8, 8), 6.5)
    before = image.copy()
    apply_photon_noise(image, seed=0)
    assert np.array_equal(image, before)
    neg = np.array([-1.0, 2.0])
    apply_photon_noise(neg, seed=0, negative_policy="clip")
    assert neg[0] == -1.0
    assert apply_photon_noise([[1, 2], [3, 4]], seed=0).shape == (2, 2)


@pytest.mark.parametrize("shape", [(5,), (16, 16), (3, 16, 16), (2, 3, 8, 8)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shape_and_float32_dtype(shape, dtype):
    out = apply_photon_noise(np.full(shape, 3.0, dtype=dtype), seed=0)
    assert out.shape == shape and out.dtype == np.float32


def test_photon_budget_scaling_is_explicit_in_the_input():
    image = np.full((300, 300), 4.0)
    rng = np.random.default_rng(0)
    low = apply_photon_noise(image, rng=rng)
    high = apply_photon_noise(image * 25.0, rng=rng)
    assert abs(high.mean() / low.mean() - 25.0) < 0.2
    # Relative noise falls as 1/sqrt(counts).
    assert (high.std() / high.mean()) < (low.std() / low.mean()) / 4.0


def test_normalized_workflow_with_known_count_scale():
    count_scale = 1000.0
    normalized = np.full((300, 300), 0.02)
    noisy = apply_photon_noise(normalized * count_scale, seed=1) / count_scale
    assert abs(noisy.mean() - 0.02) < 5e-4
    assert abs(noisy.var() - 0.02 / count_scale) < 0.05 * 0.02 / count_scale


def test_statistically_consistent_with_existing_numpy_pair_strategy():
    """Same distribution as the S12 NumPy path; seed schedules differ by design."""
    lam = np.full((300, 300), 9.0, dtype=np.float32)
    cfg = NoiseConfig(
        enabled=True, apply_to="observation", noise_model="shera_observation", negative_policy="clip"
    )
    (_, ref_b), = apply_pair_noise_numpy([(lam, lam)], cfg, [("rec", 0)])
    new = apply_photon_noise(lam, seed=123)
    assert abs(new.mean() - ref_b.mean()) < 0.1
    assert abs(new.var() / ref_b.var() - 1.0) < 0.05
    assert new.dtype == ref_b.dtype


def test_does_not_use_bright_gaussian_approximation():
    """Every pixel above the legacy threshold must still be integer Poisson."""
    out = apply_photon_noise(np.full((64, 64), 500.0), seed=0)
    assert np.array_equal(out, np.round(out))
