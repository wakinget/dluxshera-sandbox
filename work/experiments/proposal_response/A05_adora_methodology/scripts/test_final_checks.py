"""Rank and preserved-state checks for the A05 complement."""

from pathlib import Path

import numpy as np
import pytest

from final_checks import STATES, diagnostics


def test_null_space_preserves_only_estimable_coordinates():
    fisher = np.array([[4., 0., 0.], [0., 1., 1.], [0., 1., 1.]])
    _, _, retained, covariance, projection, sigma = diagnostics(fisher)
    assert retained.sum() == 2 and covariance is None
    np.testing.assert_allclose(projection, [0., 2**-0.5, 2**-0.5])
    np.testing.assert_allclose(sigma[0], 0.5)
    assert np.isnan(sigma[1:]).all()


ROOT = Path("Results/proposal_response/A05_adora_methodology/final_checks")


@pytest.mark.skipif(not (ROOT / "observability.csv").exists(), reason="Final products not generated")
@pytest.mark.parametrize("name,norm,seed,count", STATES)
def test_paired_truth_and_rank_products(name, norm, seed, count):
    with np.load(ROOT / name / "dp/information.npz") as a, np.load(ROOT / name / "no_dp/information.npz") as b:
        np.testing.assert_array_equal(a["reference"], b["reference"])
        np.testing.assert_allclose([np.linalg.norm(a["reference"][i:i+8]) for i in (7, 15)], norm)
        for result in (a, b):
            eigen = result["eigenvalues"]
            np.testing.assert_array_equal(result["retained"], eigen > 1e-10*eigen[-1])
            assert ("covariance_scaled" in result) == result["retained"].all()
