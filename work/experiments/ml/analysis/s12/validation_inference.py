"""Checkpoint and batch steps for a qualified, validation-only reproduction."""
import torch

from dluxshera.ml.models import build_pairwise_correction_model, count_parameters
from dluxshera.ml.training import _load_training_checkpoint


def load_selected(path, manifest, config, device="cpu"):
    if config["evaluate_test"] or manifest["test_evaluated"]:
        raise ValueError("Expected a validation-only run")
    checkpoint = _load_training_checkpoint(path, map_location=device)
    for key in ("run_id", "seed", "model", "image_scaling_resolved"):
        if checkpoint["config"][key] != config[key]:
            raise ValueError(f"Checkpoint mismatch at {key}")
    if checkpoint["epoch"] != manifest["best_epoch"] or checkpoint["training_identity"] != manifest["training_identity"]:
        raise ValueError("Checkpoint selection or dataset identity mismatch")
    model = build_pairwise_correction_model(20, config["model"])
    if count_parameters(model) != manifest["model"]["parameter_count"]:
        raise ValueError("Model layout mismatch")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_shared_batch(models, current, observation, eval_slices):
    """Inputs are already scaled, common tensors for this validation batch."""
    if len(eval_slices) != len(current) or set(eval_slices) != {"heldout_science_seen_nuisance"}:
        raise ValueError("Expected S12 held-out science validation records")
    return {name: model.eval()(current, observation).cpu().numpy() for name, model in models.items()}


def conditional_components(predictions, target):
    """Inputs [pair, realization, coordinate], [pair, coordinate]. Outputs in squared units."""
    mean = predictions.mean(axis=1)
    systematic = (mean - target)**2
    variance = ((predictions - mean[:, None])**2).mean(axis=1)
    total = ((predictions - target[:, None])**2).mean(axis=1)
    return systematic, variance, total


def main():
    """Replay the first eight records through the original indexed dataset on CPU."""
    import argparse
    import json
    from pathlib import Path

    import numpy as np
    from dluxshera.ml.catalog import load_sample_catalog
    from dluxshera.ml.noisy_eval import load_noisy_eval_recipe, validate_noisy_eval_recipe
    from dluxshera.ml.pairs import load_pair_manifest
    from dluxshera.ml.scaling import load_intensity_scaler
    from dluxshera.ml.splits import load_split_registry
    from dluxshera.ml.torch_data import PairManifestDataset
    from scientific_followup import ROOT, audit, qualify_predictions, read

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--run-id", required=True, choices=audit.RUN_IDS)
    for name in ("checkpoint", "prepared", "registry", "scaler", "pairs", "recipe"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--atol", required=True, type=float)
    parser.add_argument("--rtol", required=True, type=float)
    args = parser.parse_args()
    audit.check_manifest(ROOT/"S12")
    run = ROOT/"S12"/args.run_id.rsplit("-R", 1)[0]/args.run_id
    manifest = read(run/"run_manifest.json")
    config = read(run/"run_config_resolved.json")
    catalog = load_sample_catalog(args.prepared)
    split = load_split_registry(args.registry, catalog=catalog)
    pairs = load_pair_manifest(args.pairs, catalog=catalog, split_registry=split)
    validate_noisy_eval_recipe(load_noisy_eval_recipe(args.recipe), study={"study_id":"S12"},
                               config=config, catalog=catalog, split_registry=split, validation_manifest=pairs,
                               expected=manifest["noisy_validation_recipe"])
    if any(row.eval_slice != "heldout_science_seen_nuisance" for row in pairs.records):
        raise ValueError("Unexpected evaluation population")
    scaler = load_intensity_scaler(args.scaler)
    if scaler.to_dict() != config["image_scaling_resolved"]:
        raise ValueError("Scaler differs from selected run")
    dataset = PairManifestDataset(catalog=catalog, pair_manifest=pairs, scaler=scaler, noise_config=config["validation_noise"],
                                  noise_implementation="reference")
    model = load_selected(args.checkpoint, manifest, config)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False)))
    result = predict_shared_batch({"selected":model}, batch["image_a"], batch["image_b"], batch["eval_slice"])
    with np.load(run/"evaluation_predictions.npz") as archive:
        np.testing.assert_array_equal(batch["target_delta_z"].numpy(), archive["y_true_z"][:8])
        stats = qualify_predictions(archive["pair_record_id"][:8], batch["pair_record_id"],
                                    archive["y_pred_z"][:8], result["selected"], atol=args.atol, rtol=args.rtol)
    print(json.dumps(dict(run_id=args.run_id, device="cpu", precision="float32", records=8,
                          atol=args.atol, rtol=args.rtol, **stats)))


if __name__ == "__main__":
    main()
