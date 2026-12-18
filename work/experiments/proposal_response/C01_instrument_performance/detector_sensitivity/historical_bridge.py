"""Apply the archived dry-run detector prescription and a representative WFE pair."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
import yaml

from dluxshera.builders.optics import build_shera_threeplane_optics
from dluxshera.utils.campaign_high_order_wfe import apply_high_order_wfe_campaign_config
from dluxshera.utils.detector_knowledge_error import apply_campaign_detector_calibration_knowledge_error
from dluxshera.utils.noise import apply_knowledge_error

from run import (FRAMES, OUTPUT, Projection, Renderer, array_hash, csv_write, design_matrix,
                 dump, git, paired_maps, standardized_maps)

TEMPLATE = Path("examples/recipes/full_fidelity_algorithm_campaign_template/"
                "full_fidelity_info_damped_detector_ke_projected_30min_v1.yaml")
DRYRUN = Path("Results/full_fidelity_info_damped_detector_ke_projected_30min_v1_dryrun/"
              "model_split/detector_knowledge_error/detector_knowledge_error_provenance.json")


def dry_map(renderer):
    archived = json.loads(DRYRUN.read_text())
    maps = {"dry_run_runtime_order": [], "dry_run_raw_gain_cropped": []}
    checks = []
    # The archived dry-run summaries match legacy float32 draws and the
    # unpartitioned Threefry stream. Render the resulting maps in float64.
    with jax.experimental.disable_x64():
        old_partitionable = jax.config.jax_threefry_partitionable
        jax.config.update("jax_threefry_partitionable", False)
        try:
            _, inference, actual, _ = apply_campaign_detector_calibration_knowledge_error(
                truth_system_cfg=renderer.system, inference_system_cfg=renderer.system,
                request=archived["request"], seed_context=archived["seed_context"])
            layers = {layer["name"]: layer for layer in inference["detector"]["layers"]}
            for nominal, layer, suffix, field in zip(renderer.physical,
                    ("pixel_offsets", "pixel_offsets", "pixel_response"), ("dx", "dy", "prf"),
                    ("dx_map", "dy_map", "pixel_response")):
                expected = archived["realized_map_summaries"]["inference"][layer][field]
                current = actual["realized_map_summaries"]["inference"][layer][field]
                hashes = {kind: current[kind]["sha256"] == expected[kind]["sha256"]
                          for kind in ("nominal", "realized", "delta")}
                if not all(hashes.values()):
                    raise ValueError(f"Archived dry-run source-grid hash mismatch: {field}")
                settings = layers[layer]["knowledge_error"]
                token = f"{layer}.{suffix}"
                builder_map, seed = apply_knowledge_error(jnp.asarray(nominal),
                    knowledge_cfg=settings, base_seed=None, token=token)
                builder_map = np.asarray(builder_map, dtype=float)
                src = np.asarray(fits.getdata(layers[layer][f"{suffix}_path"]), dtype=float)
                raw, _ = apply_knowledge_error(src, knowledge_cfg=settings, base_seed=None, token=token)
                raw = np.asarray(raw, dtype=float)
                assert array_hash(raw) == expected["realized"]["sha256"]
                start = (raw.shape[0]-nominal.shape[0])//2
                cropped = raw[start:start+nominal.shape[0], start:start+nominal.shape[1]]
                maps["dry_run_runtime_order"].append(builder_map-nominal)
                maps["dry_run_raw_gain_cropped"].append(cropped-nominal)
                checks.append(dict(field=field, seed=seed, same_seed=seed == expected["used_subseed"],
                                   raw_archive_hash_matches=hashes, raw_shape=list(raw.shape),
                                   runtime_shape=list(builder_map.shape),
                                   runtime_hash=array_hash(builder_map),
                                   runtime_equals_cropped_raw=np.array_equal(cropped, builder_map)))
        finally:
            jax.config.update("jax_threefry_partitionable", old_partitionable)
    return {key: np.stack(value) for key, value in maps.items()}, checks


def optical_model(renderer, system):
    optical = build_shera_threeplane_optics(system).set(
        ["wf_npixels", "psf_npixels"], [system["optics"]["pupil_npix"], system["optics"]["psf_npix"]])

    def predict(point):
        return renderer.illumination_with_optics(point, optical)

    @jax.jit
    def render(point):
        return predict(point)

    @jax.jit
    def derivative(point, direction):
        def detector(theta):
            return renderer.warp(predict(theta), renderer.zeros)*renderer.physical[2]
        return jax.jvp(detector, (point,), (direction,))[1]

    return render, derivative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT/"ensemble")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    started = perf_counter()
    out = args.root / "historical_bridge"
    out.mkdir(exist_ok=True)
    renderer = Renderer()
    map_pair, checks = dry_map(renderer)
    dump(out / "dry_run_hash_checks.json", checks)
    print("Dry run hashes", checks, flush=True)
    template = yaml.safe_load(TEMPLATE.read_text())["experiment"]
    context = dict(base_seed=template["seed"], wrapper="c01_detector_sensitivity",
                   run_name="representative_001nm")
    campaign = apply_high_order_wfe_campaign_config(
        system_cfg=renderer.system, high_order_wfe_cfg=template["high_order_wfe"],
        seed_context=context, write_artifacts=False)
    dump(out / "wfe_provenance.json", campaign.provenance)
    truth_render, derivative = optical_model(renderer, campaign.truth_system_cfg)
    inference_render, _ = optical_model(renderer, campaign.inference_system_cfg)
    true_illumination = truth_render(renderer.point)
    mismatch_illumination = inference_render(renderer.point)
    jac = np.stack([np.asarray(derivative(renderer.point, v)) for v in np.diag(renderer.scales)], axis=-1)
    common_truth = np.asarray(renderer.warp(true_illumination, renderer.zeros))*renderer.physical[2]
    common_variance = renderer.variance(common_truth)
    with np.load(args.root / "reference/reference.npz") as ref:
        configs = [("nominal", ref["image"], ref["variance"], ref["jacobian_scaled"],
                    renderer.illumination(renderer.point), None),
                   ("common_20nm_high_order", common_truth, common_variance, jac,
                    true_illumination, mismatch_illumination)]
    rows = []
    for name, truth, variance, jacobian, prepared, wfe_prepared in configs:
        solver = Projection(design_matrix(jacobian, variance))
        for kind, maps in [*map_pair.items(), *((f"ensemble_{index}",
                 paired_maps(standardized_maps(index, truth.shape), .001, .001)) for index in (0, 1, 2))]:
            for label, delta, inc in [("position", maps*np.array([1, 1, 0])[:, None, None], prepared),
                                      ("gain", maps*np.array([0, 0, 1])[:, None, None], prepared),
                                      ("detector", maps, prepared), ("wfe", renderer.zeros, wfe_prepared),
                                      ("joint", maps, wfe_prepared)]:
                if inc is None:
                    continue
                model = np.asarray(renderer.warp(inc, delta))*np.maximum(renderer.physical[2]+delta[2], 0.)
                white = ((truth-model)/np.sqrt(variance)).ravel()
                bias = solver.solve(white)[0]*renderer.scales[0]*1e6
                rows.append(dict(optics=name, map=kind, mismatch=label, separation_uas=bias,
                                 fisher_sigma_uas=solver.sigma_frame*renderer.scales[0]*1e6/np.sqrt(FRAMES),
                                 rank=int(solver.keep.sum())))
    csv_write(out / "bridge.csv", rows)
    np.savez_compressed(out / "dry_run_detector_delta.npz", **map_pair)
    dump(out / "manifest.json", dict(seconds=perf_counter()-started, command=[sys.executable, *sys.argv],
                                    source=git("hash-object", __file__), wfe_recipe=str(TEMPLATE),
                                    detector_source=str(DRYRUN), historical_launch_verified=False))
    print("Historical bridge", [r for r in rows if r["map"].startswith("dry_run")], flush=True)


if __name__ == "__main__":
    main()
