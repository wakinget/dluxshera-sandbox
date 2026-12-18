"""Controlled static detector calibration sensitivity on the C05 stack."""

import argparse
import csv
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter

import dLux
import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "C05_binary_overlap"))
from run_study import (DIMENSIONS, FRAME_S, KEYS, NOISE, WFE_SEED, ParameterStore,
                       bind_optics, bind_source, build_system, dump,
                       expected_noise_variance, git, resolve_detector_noise_spec)

OUTPUT = Path("Results/proposal_response/C01_instrument_performance/detector_sensitivity")
ARCHIVE = Path("Results/proposal_response/A05_adora_methodology/jacobians/dp")
FRAMES = 36000
SEED = 910827
RTOL = 1e-5  # Equivalent to the A05 Fisher eigenvalue cutoff of 1e-10.
POSITION = (0.0001, 0.0005, 0.0007, 0.001, 0.002)
GAIN = (0.0001, 0.0005, 0.001, 0.002, 0.005)
COMBINED = ((0.0007, 0.001), (0.001, 0.001), (0.001, 0.002))
CONDITIONS = ((0., 0.), *((p, 0.) for p in POSITION), *((0., g) for g in GAIN), *COMBINED)
LABELS = [*KEYS[:7], *(f"{key}[Z{noll}]" for key in KEYS[7:] for noll in range(4, 12))]


def csv_write(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def standardized_maps(index, shape):
    return np.random.default_rng([SEED, index]).normal(size=(3, *shape))


def paired_maps(maps, position, gain):
    return maps * np.array([position, position, gain])[:, None, None]


class Projection:
    """Weighted least squares in scaled physical coordinates via compact SVD."""

    def __init__(self, design):
        self.u, self.s, self.vt = np.linalg.svd(design, full_matrices=False)
        self.keep = self.s > RTOL * self.s[0]
        self.sep_discarded = np.linalg.norm(self.vt[~self.keep, 0])
        self.sigma_frame = (np.linalg.norm(self.vt[self.keep, 0] / self.s[self.keep])
                            if self.sep_discarded < 1e-8 else np.inf)

    def solve(self, white_mismatch):
        if not np.isfinite(white_mismatch).all():
            raise ValueError("Nonfinite weighted image mismatch")
        score = self.u[:, self.keep].T @ white_mismatch
        return self.vt[self.keep].T @ (score / self.s[self.keep])


class Renderer:
    def __init__(self):
        self.system, store, binder = build_system("ALPHA_CEN")
        self.binder = binder
        self.point = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])
        self.scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, self.point[5]*1e-4,
                                self.point[6]*1e-4, *([1.]*16)])
        self.noise = resolve_detector_noise_spec(self.system, NOISE, strict=True)
        optics = binder.optics.set("wf_npixels", int(binder.optics.wf_npixels)).set(
            "psf_npixels", int(binder.optics.psf_npixels))
        source_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[:6])
        optical_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[6:])
        layers = binder.detector.layers
        if tuple(layers) != ("pixel_mtf", "diffusion", "pixel_offsets", "pixel_response"):
            raise ValueError(f"Unexpected detector stack {tuple(layers)}")
        prefix = dLux.LayeredDetector(list(layers.items())[:2])
        offset, response = layers["pixel_offsets"], layers["pixel_response"]
        self.physical = np.stack([offset.dx_map, offset.dy_map, response.pixel_response])
        self.zeros = np.zeros_like(self.physical)
        if offset.detector_to_psf_scale != 3 or offset.clip_nonnegative:
            raise ValueError("Unexpected offset sampling")

        def illumination(theta, optical=optics):
            state = ParameterStore.from_dict(dict(zip(KEYS, (*theta[:7], theta[7:15], theta[15:]))))
            source = bind_source(binder.source, state, cfg=self.system, bindings=source_bindings)
            calibrated = bind_optics(optical, state, optical_bindings)
            return dLux.Telescope(calibrated, source, prefix).model(return_psf=True).data

        def warp(image, delta):
            displaced = offset.set(["dx_map", "dy_map"],
                                   [offset.dx_map + delta[0], offset.dy_map + delta[1]])
            return displaced.apply(dLux.PSF(image, jnp.asarray(1.))).data

        def predict(theta, delta):
            return warp(illumination(theta), delta) * jnp.maximum(self.physical[2] + delta[2], 0.)

        self.illumination = jax.jit(illumination)
        self.warp = jax.jit(warp)
        self.predict = jax.jit(predict)
        self.derivative = jax.jit(lambda theta, delta, direction:
                                  jax.jvp(predict, (theta, delta), (direction, self.zeros))[1])
        self.gradient = jax.jit(jax.value_and_grad(
            lambda theta, delta, data, variance: 0.5 * jnp.sum(
                (predict(theta, delta) - data)**2 / variance)))
        self.illumination_with_optics = illumination

    def jacobian(self, point, delta):
        return np.stack([np.asarray(self.derivative(point, delta, direction))
                         for direction in np.diag(self.scales)], axis=-1)

    def variance(self, image):
        return np.asarray(expected_noise_variance(image, noise_cfg=NOISE, detector_noise=self.noise,
                                                  variance_floor=0.5))


def design_matrix(jac, variance):
    return (jac / np.sqrt(variance[..., None])).reshape(-1, jac.shape[-1])


def metrics(bias):
    return dict(mean_uas=np.mean(bias), sd_uas=np.std(bias, ddof=1) if len(bias) > 1 else None,
                rmse_uas=np.sqrt(np.mean(bias**2)), median_abs_uas=np.median(abs(bias)),
                q90_abs_uas=np.quantile(abs(bias), .90), q95_abs_uas=np.quantile(abs(bias), .95),
                max_abs_uas=np.max(abs(bias)))


def reference(renderer, out):
    start = perf_counter()
    point, scales = renderer.point, renderer.scales
    image = np.asarray(renderer.predict(point, renderer.zeros))
    variance = renderer.variance(image)
    jac = renderer.jacobian(point, renderer.zeros)
    with np.load(ARCHIVE / "image_jacobian.npz") as old:
        np.testing.assert_array_equal(old["truth"], point)
        np.testing.assert_array_equal(old["scales"], scales)
        np.testing.assert_array_equal(old["labels"], LABELS)
        np.testing.assert_allclose(old["model"], image, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(old["variance"], variance, rtol=1e-9, atol=1e-9)
        checks = {"image_relative_l2": float(np.linalg.norm(image-old["model"])/np.linalg.norm(image)),
                  "jacobian_relative_l2": float(np.linalg.norm(jac-old["jacobian_raw"]*scales)/np.linalg.norm(jac))}
        assert checks["jacobian_relative_l2"] < 1e-7
        x_as, y_as = old["x_as"], old["y_as"]
    (out / "reference").mkdir()
    np.savez_compressed(out / "reference/reference.npz", image=image, variance=variance,
                        jacobian_scaled=jac, point=point, scales=scales, labels=LABELS,
                        x_as=x_as, y_as=y_as, physical=renderer.physical)
    design = design_matrix(jac, variance)
    projection = Projection(design)
    probe = np.asarray(renderer.predict(point + scales*np.eye(23)[0]*.5, renderer.zeros))
    probe = probe - np.asarray(renderer.predict(point - scales*np.eye(23)[0]*.5, renderer.zeros))
    checks.update(separation_fd_relative_l2=float(np.linalg.norm(probe-jac[..., 0])/np.linalg.norm(jac[..., 0])),
                  seconds=perf_counter()-start, rank=int(projection.keep.sum()),
                  singular_values=projection.s.tolist(), discarded_sep_norm=float(projection.sep_discarded),
                  fisher_sigma_uas=float(projection.sigma_frame*scales[0]*1e6/np.sqrt(FRAMES)))
    dump(out / "reference/checks.json", checks)
    print("Reference", checks, flush=True)
    return image, variance, jac


def evaluate(index, position, gain, mismatch, jac, variance, projection, scales, point):
    row = dict(map_id=index, position=position, gain=gain)
    try:
        white = (mismatch / np.sqrt(variance)).ravel()
        beta = projection.solve(white)
        correction = (jac.reshape(-1, len(beta)) @ beta).reshape(mismatch.shape)
        energy = float(white @ white)
        remaining = float(np.sum((mismatch - correction)**2 / variance))
        delta = beta * scales
        row.update(status="ok", separation_uas=delta[0]*1e6, plate_scale_ppm=delta[6]/point[6]*1e6,
                   weighted_energy=energy, residual_energy=remaining,
                   fraction_absorbed=(energy-remaining)/energy if energy else 0.,
                   fisher_sigma_uas=projection.sigma_frame * scales[0]*1e6/np.sqrt(FRAMES),
                   **dict(zip(LABELS, delta)))
        return row, correction
    except (ValueError, FloatingPointError) as error:
        return {**row, "status": "failed", "error": str(error)}, None


def sweep(renderer, out, count, image, variance, jac):
    start = perf_counter()
    folder = out / "sensitivity"
    folder.mkdir()
    prepared = renderer.illumination(renderer.point)
    warped = np.asarray(renderer.warp(prepared, renderer.zeros))
    design = design_matrix(jac, variance)
    projections = {name: Projection(design[:, :dim]) for name, dim in DIMENSIONS.items()}
    projection = projections["A4"]
    if projection.keep.sum() != len(renderer.point):
        raise ValueError("A4 design is rank deficient")
    rows, map_rows, interactions, subsets = [], [], [], []
    for index in range(count):
        maps = standardized_maps(index, image.shape)
        for label, z in zip(("dx", "dy", "gain"), maps):
            map_rows.append(dict(map_id=index, seed=SEED, field=label, ny=z.shape[0], nx=z.shape[1],
                                 sha256=array_hash(z), mean=z.mean(), sd=z.std(),
                                 rms=np.sqrt(np.mean(z*z)), min=z.min(), max=z.max()))
        map_rows.append(dict(map_id=index, seed=SEED, field="dx_dy_vector", ny=image.shape[0],
                             nx=image.shape[1], rms=np.sqrt(np.mean(np.sum(maps[:2]**2, axis=0)))))
        differences, biases = {}, {}
        positions = {p: np.asarray(renderer.warp(prepared, paired_maps(maps, p, 0)))
                     for p in POSITION}
        positions[0.] = warped
        for position, gain in CONDITIONS:
            model = positions[position] * np.maximum(renderer.physical[2] + gain*maps[2], 0.)
            mismatch = image - model
            row, correction = evaluate(index, position, gain, mismatch, jac, variance, projection,
                                       renderer.scales, renderer.point)
            rows.append(row)
            if correction is None:
                continue
            biases[position, gain] = row["separation_uas"]
            differences[position, gain] = mismatch
            if (position, gain) in ((.001, .001), (.001, 0), (0, .001)):
                for name, solver in projections.items():
                    beta = solver.solve((mismatch/np.sqrt(variance)).ravel())
                    subsets.append(dict(map_id=index, position=position, gain=gain, parameters=name,
                                        separation_uas=beta[0]*renderer.scales[0]*1e6,
                                        rank=solver.keep.sum(), fraction_absorbed=(
                                            np.linalg.norm(design[:, :len(beta)]@beta)**2/row["weighted_energy"]),
                                        **dict(zip(LABELS, beta*renderer.scales[:len(beta)]))))
                if index == 0:
                    np.savez_compressed(folder / f"example_{position}_{gain}.npz", mismatch=mismatch,
                                        fitted=correction, residual=mismatch-correction,
                                        residual_maps=paired_maps(maps, position, gain))
        for p, g in COMBINED:
            keys = ((p, g), (p, 0.), (0., g), (0., 0.))
            if not all(key in biases for key in keys):
                interactions.append(dict(map_id=index, position=p, gain=g, status="failed"))
                continue
            combined, position, gain, zero = (biases[key] for key in keys)
            interaction = differences[p, g]-differences[p, 0.]-differences[0., g]+differences[0., 0.]
            interactions.append(dict(map_id=index, position=p, gain=g, status="ok",
                                     position_uas=position-zero, gain_uas=gain-zero,
                                     isolated_sum_uas=position+gain-2*zero, combined_uas=combined-zero,
                                     interaction_uas=combined-position-gain+zero,
                                     weighted_interaction_l2=np.linalg.norm(interaction/np.sqrt(variance))))
    csv_write(folder / "individual_realizations.csv", rows)
    csv_write(folder / "additivity.csv", interactions)
    csv_write(folder / "parameter_subsets.csv", subsets)
    csv_write(out / "map_manifest.csv", map_rows)
    summary = []
    for p, g in CONDITIONS:
        valid = [row for row in rows if (row["position"], row["gain"], row["status"]) == (p, g, "ok")]
        bias = np.array([row["separation_uas"] for row in valid])
        aggregate = metrics(bias) if len(bias) else {}
        for col in ["plate_scale_ppm", "fraction_absorbed", "weighted_energy", "residual_energy", *LABELS[1:]]:
            if valid:
                values = np.array([row[col] for row in valid])
                aggregate[f"{col}_mean"] = values.mean()
                aggregate[f"{col}_rms"] = np.sqrt(np.mean(values**2))
        summary.append(dict(position=p, gain=g, attempted=count, valid=len(valid), failed=count-len(valid),
                            fisher_sigma_uas=projection.sigma_frame*renderer.scales[0]*1e6/np.sqrt(FRAMES),
                            **aggregate))
    csv_write(folder / "aggregate_statistics.csv", summary)
    checks = dict(seconds=perf_counter()-start, max_zero_bias_uas=max(
        abs(row["separation_uas"]) for row in rows if row["position"] == row["gain"] == 0),
        max_exposure_scaling_error_uas=float(np.max(abs(
            projection.solve((differences[.001, .001]/np.sqrt(variance)).ravel()) -
            Projection(design*np.sqrt(FRAMES)).solve(
                (differences[.001, .001]/np.sqrt(variance)*np.sqrt(FRAMES)).ravel())
        ) * renderer.scales[0]*1e6)))
    dump(folder / "checks.json", checks)
    print("Sweep", count, checks, flush=True)
    return rows, interactions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--maps", type=int, default=48)
    args = parser.parse_args()
    if args.maps < 2:
        parser.error("At least two maps are required.")
    jax.config.update("jax_enable_x64", True)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    renderer = Renderer()
    config = dict(system=renderer.system, reference=dict(zip(LABELS, renderer.point.tolist())),
                  scales=dict(zip(LABELS, renderer.scales.tolist())), expected_noise=renderer.noise,
                  wavelengths_nm=np.asarray(renderer.binder.source.wavelengths).tolist(),
                  spectral_weights=np.asarray(renderer.binder.source.norm_weights).tolist(),
                  frame_s=FRAME_S, frames=FRAMES, optical_seed=WFE_SEED, variance_floor_e2=.5,
                  rank_relative_singular_cutoff=RTOL, prior_precision=0,
                  mismatch="truth minus inference; inference map = nominal + residual (gain clipped at zero)",
                  map_ensemble="PCG64 SeedSequence([910827, map_id]); three IID standard normal ROI arrays; amplitudes are input SDs",
                  pupil="Packaged 2048-square OPD resampled to 256 pupil samples; unresolved carrier",
                  detector_coordinates="Fixed 256x256 (row y, column x) ROI; pixel-center offsets in detector pixels")
    (out / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = dict(revision=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                    tracked_status=git("status", "--porcelain=v1", "--untracked-files=no"),
                    staged_diff_sha256=hashlib.sha256(__import__("subprocess").check_output(
                        ["git", "diff", "--cached", "--binary"])).hexdigest(),
                    command=[sys.executable, *sys.argv], device=str(jax.devices()[0]), dtype="float64",
                    versions={name: version(name) for name in ("jax", "numpy", "dLux", "interpax")},
                    input_sha256={path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in [
                        renderer.system["optics"]["dp_path"], *(value for layer in
                        renderer.system["detector"]["layers"] for key, value in layer.items()
                        if key.endswith("_path"))]},
                    physical_hashes=dict(zip(("dx", "dy", "gain"), map(array_hash, renderer.physical))),
                    source_hashes={str(path): git("hash-object", str(path)) for path in (
                        Path(__file__), Path(sys.path[0])/"run_study.py")})
    dump(out / "manifest.json", manifest)
    image, variance, jac = reference(renderer, out)
    sweep(renderer, out, args.maps, image, variance, jac)
    dump(out / "manifest.json", {**manifest, "seconds": perf_counter()-start})


if __name__ == "__main__":
    main()
