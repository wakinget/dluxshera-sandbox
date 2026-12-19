"""Regression checks for figures that do not require the local HPC archive."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"work/experiments/ml/analysis"))
from manuscript_panels import conditional_scores, dataset
from paper_figures import generate


def test_fisher_uses_named_physical_axes(tmp_path):
    names = [f"M{mirror} Z{n}" for n in reversed(range(4,12)) for mirror in [2,1]]
    matrix = pd.DataFrame(np.eye(16)*4, columns=names,index=names)
    for n in range(4,12):
        matrix.loc[f"M1 Z{n}",f"M2 Z{n}"] = (n-4)/2
    path = tmp_path/"matrix.csv"
    matrix.to_csv(path)
    np.testing.assert_array_equal(conditional_scores(path),np.arange(8)/8)


def test_dataset_requires_pair_plan(tmp_path):
    with pytest.raises(FileNotFoundError, match="pair_plan.csv"):
        dataset(tmp_path)


def test_standalone_classification_build(tmp_path):
    import shutil
    if not shutil.which("gs"):
        pytest.skip("Preview rasterization requires Ghostscript")
    output = tmp_path/"out"
    generate(tmp_path/"missing-synthesis",output,"classification",tmp_path)
    assert (output/"figures/ml_classification.pdf").is_file()
    manifest = json.loads((output/"classification_manifest.json").read_text())
    assert list(manifest) == ["ml_classification.pdf"]
    assert manifest["ml_classification.pdf"]["inputs"]


def test_difference_share_checks_complete_sum_and_difference_coordinates():
    from paper_figures import optical_difference_shares

    rows = pd.DataFrame([
        dict(model="Ordinary", metric="scaled", seed=seed, noll=noll,
             difference_share=.75/8, common_share=.25/8)
        for noll in range(4,12) for seed in [11,23,47]
    ])
    np.testing.assert_allclose(optical_difference_shares(rows),.75)
    with pytest.raises(AssertionError):
        optical_difference_shares(rows.iloc[:-1])


def test_photon_noise_connects_only_complete_seed_pairs(tmp_path):
    from matplotlib import pyplot as plt
    from paper_figures import photon_noise

    path = tmp_path/"ml_analysis/S12/scientific_followup/tables/frozen_metrics.csv"
    path.parent.mkdir(parents=True)
    data = pd.DataFrame([
        dict(cohort=cohort,seed=seed,global_rmse_z=150+offset,
             separation_rmse_mas=4+offset/10)
        for seed in [11,23,47] for offset,cohort in enumerate(["S12-E01","S12-E02"])
    ])
    data.to_csv(path,index=False)
    fig, _ = photon_noise(tmp_path)
    np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(),[4,4.1])
    plt.close(fig)
    data.iloc[:-1].to_csv(path,index=False)
    with pytest.raises(ValueError,match="all six"):
        photon_noise(tmp_path)
    plt.close("all")
