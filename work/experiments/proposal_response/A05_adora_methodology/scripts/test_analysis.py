"""Focused numerical and optional saved-product checks for A05."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from analyze import FRAMES, RANK_RTOL, decompose, normalized, residualize

RESULTS = Path("Results/proposal_response/A05_adora_methodology")
C05 = Path("Results/binary_overlap_study")


def test_rank_deficiency_never_gets_finite_full_covariance():
    fisher = np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    _, vectors, keep, covariance = decompose(fisher)
    assert keep.sum() == 1
    assert covariance is None
    np.testing.assert_allclose(np.linalg.norm(vectors[0, ~keep]), 2**-0.5)
    np.testing.assert_allclose(normalized(fisher)[:2, :2], 1)
    assert np.isnan(normalized(fisher)[-1]).all()


def test_coupling_correlation_and_residualized_information():
    design = np.array([[1., -1.], [0., 1.]])
    fisher = design.T @ design
    _, vectors, _, covariance = decompose(fisher)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(covariance, np.linalg.inv(fisher))
    np.testing.assert_allclose(normalized(covariance)[0, 1], -normalized(fisher)[0, 1])
    projected = residualize(design[:, 0], design[:, 1:])
    np.testing.assert_allclose(projected @ projected, 1 / covariance[0, 0])
    prior = np.diag([0., 4.])
    _, _, _, posterior = decompose(10 * fisher + prior)
    assert posterior[0, 0] < covariance[0, 0] / 10


@pytest.mark.skipif(not (RESULTS / "fisher/no_dp.npz").exists(), reason="A05 products not generated")
def test_saved_pupil_pair_and_c05_reference():
    jac = RESULTS / "jacobians"
    manifest = json.loads((jac / "manifest.json").read_text())
    assert manifest["c05_nominal_psf_relative_l2"] < 1e-10
    assert manifest["cases"]["dp"]["dp_opd_abs_max_m"] > 0
    assert manifest["cases"]["no_dp"]["dp_opd_abs_max_m"] == 0
    np.testing.assert_equal(manifest["cases"]["dp"]["incident_photons"],
                            manifest["cases"]["no_dp"]["incident_photons"])
    resolved = []
    for name in ("dp", "no_dp"):
        check = manifest["cases"][name]
        assert max(x["relative_l2"] for x in check["finite_difference"].values()) < 1e-4
        assert check["public_fisher_a1_relative_error"] < 1e-12
        cfg = yaml.safe_load((jac / name / "resolved_config.yaml").read_text())
        for key in ("dp_path", "dp_override"):
            cfg["system"]["optics"].pop(key, None)
        resolved.append(cfg)
        with np.load(jac / name / "image_jacobian.npz") as image, np.load(RESULTS / f"fisher/{name}.npz") as fit:
            raw, scales = image["jacobian_raw"], image["scales"]
            white = image["jacobian_weighted"]
            np.testing.assert_allclose(white, raw / np.sqrt(image["variance"][..., None]))
            design = (white * scales).reshape(-1, scales.size)
            np.testing.assert_allclose(fit["fisher_scaled"], design.T @ design)
            np.testing.assert_allclose(fit["covariance_scaled"] @ fit["fisher_scaled"], np.eye(23), atol=1e-9)
            assert np.all(fit["eigenvalues_scaled"] > RANK_RTOL * fit["eigenvalues_scaled"][-1])
            np.testing.assert_allclose(fit["separation_variance_fraction_by_mode"].sum(), 1)
            assert np.isclose(np.sum(fit["marginalized_plate_scale_image_scaled"]**2),
                              1 / fit["covariance_scaled"][6, 6])
            if name == "dp":
                old = C05 / "target_ALPHA_CEN_noisy/case_000/fisher.npz"
                with np.load(old) as archived:
                    np.testing.assert_allclose(fit["fisher_scaled"], archived["scaled_fisher"], atol=1e-10)
    assert resolved[0] == resolved[1]


@pytest.mark.skipif(not (RESULTS / "retrieval/pilot_convergence.csv").exists(), reason="A05 pilots not imported")
def test_saved_pilot_join():
    with (RESULTS / "retrieval/pilot_convergence.csv").open(newline="") as stream:
        series = list(csv.DictReader(stream))
    with (RESULTS / "retrieval/pilot_actual_final.csv").open(newline="") as stream:
        endpoint = list(csv.DictReader(stream))
    assert len(series) == 31 + 61
    assert FRAMES == 36000
    for n, record in zip((30, 60), endpoint):
        end, = [row for row in series if row["run_root"] == record["run_root"] and int(row["window"]) == n]
        assert float(end["elapsed_min"]) == n / 2
        assert float(end["separation_error_uas"]) == float(record["final_sep_err_uas"])
