import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "work/experiments/ml/analysis/s12"))
from scientific_followup import project, qualify_predictions
from validation_inference import conditional_components, predict_shared_batch


def test_modal_projection_and_conditional_error():
    rng = np.random.default_rng(23)
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    predictions = rng.normal(size=(8, 12, 5))
    target = rng.normal(size=(8, 5))
    modes = project(predictions.reshape(-1, 5), q).reshape(predictions.shape)
    systematic, variance, total = conditional_components(modes, target @ q)
    np.testing.assert_allclose(systematic + variance, total)
    np.testing.assert_allclose(total.sum(1), ((predictions-target[:, None])**2).sum(2).mean(1))
    with pytest.raises(AssertionError):
        project(target, 2*q)


def test_reproduction_requires_order_and_precision():
    x = np.ones((2, 20))
    qualify_predictions([1, 2], [1, 2], x, x, atol=1e-6, rtol=0)
    for ids, pred in [([2, 1], x), ([1, 2], x+1)]:
        with pytest.raises(AssertionError):
            qualify_predictions([1, 2], ids, x, pred, atol=1e-6, rtol=0)


def test_same_inputs_and_validation_gate():
    class Difference(torch.nn.Module):
        def forward(self, a, b):
            assert not self.training and not torch.is_grad_enabled()
            return b-a
    a, b = torch.zeros(2, 20), torch.ones(2, 20)
    models = {k: Difference() for k in ("clean", "augmented")}
    result = predict_shared_batch(models, a, b, ["heldout_science_seen_nuisance"]*2)
    np.testing.assert_array_equal(result["clean"], result["augmented"])
    with pytest.raises(ValueError):
        predict_shared_batch(models, a, b, ["test"]*2)


def test_pilot_sampling_is_order_invariant():
    from scientific_followup import pilot_pairs
    ids = np.arange(100)
    bins = ids % 4
    a = pilot_pairs(ids, bins, 20)
    b = pilot_pairs(ids[::-1], bins[::-1], 20)
    assert a.equals(b)
    assert a.population_weight.sum() == 100


def test_checkpoint_requires_selected_epoch(tmp_path):
    from validation_inference import load_selected
    from dluxshera.ml.models import build_pairwise_correction_model, count_parameters
    config = dict(run_id="fixture", seed=11, evaluate_test=False, model={}, image_scaling_resolved={})
    model = build_pairwise_correction_model(20, {})
    manifest = dict(test_evaluated=False, best_epoch=5, training_identity={},
                    model=dict(parameter_count=count_parameters(model)))
    path = tmp_path/"checkpoint_best.pt"
    torch.save(dict(config=config, epoch=5, training_identity={}, model_state_dict=model.state_dict()), path)
    assert not load_selected(path, manifest, config).training
    manifest["best_epoch"] = 4
    with pytest.raises(ValueError):
        load_selected(path, manifest, config)
