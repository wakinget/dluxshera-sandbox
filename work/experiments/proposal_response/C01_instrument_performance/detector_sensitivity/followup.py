"""Nonlinear retrieval and fixed-detector pointing checks for the C01 ensemble."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

from run import (FRAMES, LABELS, OUTPUT, Projection, Renderer, csv_write, design_matrix,
                 dump, git, metrics, paired_maps, standardized_maps)
from run_study import EigenThetaMap, LEARNING_RATE, run_simple_gd

OFFSETS = [(0., 0.), (.25, 0.), (.5, 0.), (1., 0.), (2., 0.), (5., 0.), (10., 0.),
           (20., 0.), (0., 2.), (0., 10.), (-10., 0.), *map(tuple, np.random.default_rng(1051).integers(-15, 16, size=(3, 2)).astype(float))]
STRATEGIES = {"fixed": [0, 0, 0, 0], "small": [0, 1, 2, 3],
              "large": [0, 6, 9, 10], "seeded_random": [0, 11, 12, 13]}
COMPONENTS = ["position", "gain", "combined"]
SHARED = np.r_[0, 3:23]


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def local_free(design, shared=SHARED, local=(1, 2)):
    """QR of shared design after projecting out pointing-local registration."""
    q, r = np.linalg.qr(design[:, local], mode="reduced")
    if np.linalg.matrix_rank(r) != len(local):
        raise ValueError("Registration is rank deficient.")
    shared_design = design[:, shared]
    return np.linalg.qr(shared_design - q @ (q.T @ shared_design), mode="reduced")


def covariance_summary(bias, indices):
    covariance = np.cov(bias, rowvar=False, ddof=1)
    weights = np.ones(len(indices))/len(indices)
    within = covariance[np.ix_(indices, indices)]
    variance = weights @ within @ weights
    effective = np.mean(within.diagonal()) / variance
    return variance, effective


def pointing(renderer, root, ref, count):
    start = perf_counter()
    folder = root / "pointing_diversity"
    folder.mkdir()
    rows, by_point, scoring, factors, edge_rows, jac_metadata = [], [], [], [], [], []
    conversion = renderer.scales[0]*1e6
    for location, (x, y) in enumerate(OFFSETS):
        point = renderer.point.copy()
        point[1:3] += np.array([x, y])*point[6]
        prepared = renderer.illumination(point)
        warped = np.asarray(renderer.warp(prepared, renderer.zeros))
        truth = warped * renderer.physical[2]
        variance = renderer.variance(truth)
        jac = renderer.jacobian(point, renderer.zeros) if location else ref["jacobian_scaled"]
        design = design_matrix(jac, variance)
        projection = Projection(design)
        q, r = local_free(design)
        factors.append(r)
        jac_metadata.append(dict(location=location, rank=int(projection.keep.sum()),
                                 singular_values=projection.s.tolist(), sep_discarded=float(projection.sep_discarded)))
        edge = np.ones_like(truth, dtype=bool)
        edge[5:-5, 5:-5] = False
        edge_rows.append(dict(location=location, x=x, y=y, captured_frame_e=truth.sum(),
                              edge_fraction_5pix=truth[edge].sum()/truth.sum(),
                              fisher_sigma_uas=projection.sigma_frame*conversion/np.sqrt(FRAMES)))
        bias = np.full((count, 3), np.nan)
        scores = np.full((count, 3, len(SHARED)), np.nan)
        for i in range(count):
            maps = standardized_maps(i, truth.shape)
            pos_model = np.asarray(renderer.warp(prepared, paired_maps(maps, .001, 0.)))
            gain = np.maximum(renderer.physical[2]+.001*maps[2], 0.)
            for c, model in enumerate([pos_model*renderer.physical[2], warped*gain, pos_model*gain]):
                row = dict(location=location, x=x, y=y, map_id=i, component=COMPONENTS[c])
                try:
                    white = ((truth-model)/np.sqrt(variance)).ravel()
                    bias[i, c] = projection.solve(white)[0]*conversion
                    scores[i, c] = q.T @ white
                    rows.append({**row, "status": "ok", "separation_uas": bias[i, c]})
                except ValueError as error:
                    rows.append({**row, "status": "failed", "error": str(error)})
        by_point.append(bias)
        scoring.append(scores)
        print("Pointing", location, (x, y), round(perf_counter()-start, 2), flush=True)
    csv_write(folder / "pointing_biases.csv", rows)
    csv_write(folder / "field_coverage.csv", edge_rows)
    dump(folder / "rank_by_pointing.json", jac_metadata)
    biases = np.moveaxis(np.array(by_point), 0, -1)  # (map, component, location)
    scores = np.array(scoring)
    valid = np.isfinite(biases).all(axis=(1, 2))
    covariance = np.array([np.cov(biases[valid, c], rowvar=False) for c in range(3)])
    correlation = np.array([np.corrcoef(biases[valid, c], rowvar=False) for c in range(3)])
    np.savez_compressed(folder / "bias_covariance.npz", covariance=covariance, correlation=correlation,
                        offsets=OFFSETS, components=COMPONENTS, biases=biases,
                        shared_triangular_factors=factors, reduced_scores=scores)
    strategies = []
    for name, indices in STRATEGIES.items():
        fraction = 1/len(indices)
        shared_solver = Projection(np.concatenate([factors[i]*np.sqrt(fraction) for i in indices]))
        for c, component in enumerate(COMPONENTS):
            independent = biases[valid, c][:, indices].mean(axis=1)
            concatenated = np.concatenate([scores[i, valid, c]*np.sqrt(fraction) for i in indices], axis=1)
            shared = np.array([shared_solver.solve(score)[0]*conversion for score in concatenated])
            variance, effective = covariance_summary(biases[valid, c], indices)
            np.testing.assert_allclose(independent.var(ddof=1), variance, rtol=1e-10)
            count_record = dict(strategy=name, locations=" ".join(map(str, indices)),
                                component=component, frames=FRAMES, valid_maps=int(valid.sum()),
                                excluded_maps=int((~valid).sum()))
            sigma = np.linalg.norm([edge_rows[i]["fisher_sigma_uas"] for i in indices])*np.sqrt(fraction)
            strategies.append(dict(**count_record, estimator="independent_mean", **metrics(independent),
                                   covariance_sd_uas=np.sqrt(variance), equivalent_count=effective,
                                   statistical_sigma_uas=sigma))
            strategies.append(dict(**count_record, estimator="shared_with_local_xy", **metrics(shared),
                                   statistical_sigma_uas=shared_solver.sigma_frame*conversion/np.sqrt(FRAMES)))
    csv_write(folder / "strategy_summary.csv", strategies)
    dump(folder / "manifest.json", dict(seconds=perf_counter()-start, command=[sys.executable, *sys.argv],
                                        source=git("hash-object", __file__), offsets=OFFSETS,
                                        offset_units="source sky-coordinate shifts in nominal detector pixels; image axes reverse",
                                        random_offsets_seed=1051, shared_labels=[LABELS[i] for i in SHARED],
                                        frame_s=.05, frames=FRAMES, shared_prior_precision=0,
                                        detector_maps="Same array indices and map_id at every pointing; no ROI recrop",
                                        map_pair_amplitudes=[.001, .001]))


def choose_cases(rows, interactions):
    chosen = []
    for p, g in ((.001, 0.), (0., .001), (.001, .001), (.0007, .001), (.001, .002)):
        group = [r for r in rows if (float(r["position"]), float(r["gain"]), r["status"]) == (p, g, "ok")]
        group.sort(key=lambda r: abs(float(r["separation_uas"])))
        chosen.append((group[len(group)//2], "typical", False))
        if (p, g) == (.001, .001):
            extreme = max((r for r in interactions if (float(r["position"]), float(r["gain"]), r["status"])
                           == (p, g, "ok")), key=lambda r: abs(float(r["interaction_uas"])))
            chosen.extend([(group[-1], "high_bias", False), (group[-1], "high_bias", True),
                           (next(r for r in group if r["map_id"] == extreme["map_id"]), "largest_interaction", False)])
    return chosen


def nonlinear(renderer, root, ref):
    started = perf_counter()
    folder = root / "nonlinear_verification"
    folder.mkdir()
    rows = read_csv(root / "sensitivity/individual_realizations.csv")
    interactions = read_csv(root / "sensitivity/additivity.csv")
    truth, variance = ref["image"], ref["variance"]
    conversion = renderer.scales[0]*1e6
    results = []
    for case, (row, role, perturbed) in enumerate(choose_cases(rows, interactions)):
        start = perf_counter()
        p, g, index = float(row["position"]), float(row["gain"]), int(row["map_id"])
        record = dict(case=case, map_id=index, position=p, gain=g, role=role, perturbed_init=perturbed,
                      matched_local_uas=float(row["separation_uas"]))
        try:
            maps = paired_maps(standardized_maps(index, truth.shape), p, g)
            model = np.asarray(renderer.predict(renderer.point, maps))
            mismatched_jac = renderer.jacobian(renderer.point, maps)
            mismatch_design = design_matrix(mismatched_jac, variance)
            beta = Projection(mismatch_design).solve(((truth-model)/np.sqrt(variance)).ravel())
            initial = renderer.point.copy()
            if perturbed:
                offsets = renderer.scales * np.tile([1., -1.], 12)[:23]
                offsets[4:6] *= 10.
                offsets[6] *= .1
                offsets[7:] *= .3/np.sqrt(8)
                initial += offsets
            design = design_matrix(renderer.jacobian(initial, maps), variance) if perturbed else mismatch_design
            basis = EigenThetaMap.from_fim(jnp.asarray(design.T @ design), jnp.zeros(23), whiten=True)

            def unpack(z):
                return initial + renderer.scales * basis.theta_from_z(z)

            def loss(z):
                prediction = renderer.predict(unpack(z), maps)
                return .5 * jnp.sum((prediction-truth)**2 / variance)

            z0 = jnp.zeros(23)
            final, history = run_simple_gd(loss, z0, num_steps=22, learning_rate=LEARNING_RATE,
                                           optimizer=optax.sgd(LEARNING_RATE))
            endpoint = np.asarray(unpack(final))
            residual = truth-np.asarray(renderer.predict(endpoint, maps))
            cost, gradient = renderer.gradient(endpoint, maps, truth, variance)
            scaled_gradient = np.asarray(gradient)*renderer.scales
            projection = Projection(design)
            score = float(np.linalg.norm((projection.vt @ scaled_gradient)/projection.s)*np.sqrt(FRAMES))
            states = np.asarray(jax.vmap(unpack)(history["theta"]))
            if len(states) != 22 or not np.isfinite(history["loss"]).all() or not np.isfinite(score):
                raise ValueError("Nonfinite or truncated iteration history.")
            last_step = abs(endpoint[0]-states[-2, 0])*1e6
            delta = endpoint-renderer.point
            result = dict(**record, status="ok", converged=score < .05 and last_step < .02,
                          mismatch_local_uas=beta[0]*conversion, nonlinear_uas=delta[0]*1e6,
                          nonlinear_minus_matched_uas=delta[0]*1e6-record["matched_local_uas"],
                          nonlinear_minus_mismatch_uas=delta[0]*1e6-beta[0]*conversion,
                          initial_uas=(initial[0]-renderer.point[0])*1e6, final_score_visit=score,
                          final_step_uas=last_step, initial_nll_frame=float(loss(z0)),
                          final_nll_frame=float(cost), residual_energy_frame=float(2*cost),
                          seconds=perf_counter()-start, **dict(zip(LABELS, delta)))
            np.savez_compressed(folder / f"case_{case:02d}.npz", scales=renderer.scales, states=states,
                                initial=initial, final=endpoint, maps=maps, mismatch=truth-model,
                                residual=residual, loss=np.r_[history["loss"], float(cost)],
                                initial_fisher=design.T @ design)
        except (ValueError, FloatingPointError) as error:
            result = dict(**record, status="failed", error=str(error), seconds=perf_counter()-start)
        results.append(result)
        csv_write(folder / "retrieval_results.csv", results)
        print("Nonlinear", case, {key: result.get(key) for key in (
            "status", "converged", "matched_local_uas", "nonlinear_uas", "seconds", "error")}, flush=True)
    dump(folder / "manifest.json", dict(seconds=perf_counter()-started, lr=LEARNING_RATE, iterations=22,
                                        command=[sys.executable, *sys.argv], source=git("hash-object", __file__),
                                        convergence="visit-normalized whitened score <0.05 and separation step <0.02 uas",
                                        fixed_weight=True, priors=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["nonlinear", "pointing"])
    parser.add_argument("--root", type=Path, default=OUTPUT/"ensemble")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    renderer = Renderer()
    with np.load(args.root / "reference/reference.npz") as ref:
        np.testing.assert_array_equal(ref["point"], renderer.point)
        np.testing.assert_array_equal(ref["physical"], renderer.physical)
        if args.mode == "nonlinear":
            nonlinear(renderer, args.root, ref)
        else:
            count = int(read_csv(args.root / "sensitivity/aggregate_statistics.csv")[0]["attempted"])
            pointing(renderer, args.root, ref, count)


if __name__ == "__main__":
    main()
