"""Static, matched-model binary separation experiment using the SHERA binder."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import shutil
import sys
from time import perf_counter

import dLux
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from dluxshera.builders.optics import apply_runtime_bindings as bind_optics
from dluxshera.builders.source import apply_runtime_bindings as bind_source
from dluxshera.components.sources import get_target_spec
from dluxshera.config.io import load_user_config
from dluxshera.config.resolver import resolve_config
from dluxshera.inference.optimization import EigenThetaMap, fim_theta, run_simple_gd
from dluxshera.params.store import ParameterStore
from dluxshera.systems.base import SheraBinder, compose_forward_spec
from dluxshera.utils.noise import expected_noise_variance, resolve_detector_noise_spec

PRESET = "SHERA_FLIGHT_3P_CONV"
KEYS = (
    "source.separation_as", "source.x_position_as", "source.y_position_as",
    "source.position_angle_deg", "source.log_flux_total", "source.contrast",
    "optics.plate_scale_as_per_pix", "optics.primary.zernike_coeffs_nm",
    "optics.secondary.zernike_coeffs_nm",
)
DIMENSIONS = {"A1": 1, "A2": 6, "A3": 7, "A4": 23}
NOISE = {"enabled": True, "shot_noise": True, "read_noise": True, "dark_current": False}
FRAME_S = 0.05
ARCSEC_PER_RADIAN = 180 * 3600 / np.pi
RANK_RTOL = 1e-10
LEARNING_RATE = 0.7
WFE_SEED = 5201


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def git(*args):
    return subprocess.check_output(("git", *args), text=True).strip()


def build_system(target, wavelength_count=None):
    system = resolve_config(load_user_config(
        config_path=None, system_preset=PRESET, experiment_preset=None,
    ))["system"]
    system["source"].update(kind="binary_target", target=target, exposure_time_s=FRAME_S)
    system["detector"]["layers"] = [
        layer for layer in system["detector"]["layers"]
        if layer["name"] not in {"jitter", "smear"}
    ]
    rng = np.random.default_rng(WFE_SEED)
    wfe = {}
    for mirror in ("primary", "secondary"):
        coefficients = rng.normal(size=8)
        wfe[f"optics.{mirror}.zernike_coeffs_nm"] = (
            0.3 * coefficients / np.linalg.norm(coefficients)
        )
    spec = compose_forward_spec(system)
    store = ParameterStore.from_spec_defaults(spec).refresh_derived(spec)
    if wavelength_count is not None:
        photometry = {key: store.get(key) for key in KEYS[4:6]}
        system["source"]["n_lambda"] = wavelength_count
        spec = compose_forward_spec(system)
        store = ParameterStore.from_spec_defaults(spec).refresh_derived(spec).replace(photometry)
    store = store.replace(wfe)
    return system, store, SheraBinder(system, spec, store)


def information_summary(fisher, scale_sep, labels, frames):
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    keep = eigenvalues > RANK_RTOL * eigenvalues[-1]
    rank = int(keep.sum())
    full_rank = rank == len(labels)
    covariance = None
    if full_rank:
        covariance = (eigenvectors / eigenvalues) @ eigenvectors.T
    # Independent unit-width Gaussian priors in the explicitly scaled coordinates.
    # Eigenspace evaluation avoids cancellation in weak directions.
    def posterior_sigma(count):
        return scale_sep * np.linalg.norm(
            eigenvectors[0] / np.sqrt(1.0 + count * np.maximum(eigenvalues, 0))
        )

    weakest = eigenvectors[:, 0]
    return {
        "parameters": labels,
        "rank": rank,
        "fisher_eigenvalues_ascending": eigenvalues.tolist(),
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]) if full_rank else None,
        "weakest_mode": dict(zip(labels, weakest.tolist())),
        "discarded_separation_projection_norm": float(np.linalg.norm(eigenvectors[0, ~keep])),
        "conditional_sigma_uas": float(scale_sep / np.sqrt(fisher[0, 0])),
        "marginal_sigma_uas": float(scale_sep * np.sqrt(covariance[0, 0])) if full_rank else None,
        "posterior_sigma_uas": float(posterior_sigma(1)),
        "repeated_marginal_sigma_uas": (
            float(scale_sep * np.sqrt(covariance[0, 0] / frames)) if full_rank else None
        ),
        "repeated_posterior_sigma_uas": float(posterior_sigma(frames)),
        "separation_correlations": (
            dict(zip(labels, (covariance[0] / np.sqrt(covariance[0, 0] * covariance.diagonal())).tolist()))
            if full_rank else None
        ),
    }


def static_average_variance(mu, frames, read_noise):
    """Variance of the average of independent static compound-noise frames."""
    return (mu + read_noise**2) / frames


def draw_static_average(mu, frames, read_noise, rng):
    """Sample the sum of independent exposures directly, then divide by N."""
    return (rng.poisson(mu * frames) + rng.normal(0, read_noise * np.sqrt(frames), mu.shape)) / frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["forward", "fisher", "retrieval_noiseless", "retrieval_noisy"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--separations", type=float, nargs="+", default=[16., 8., 4.])
    parser.add_argument("--angles", type=float, nargs="+", default=[90.])
    parser.add_argument("--target", default="ALPHA_CEN")
    parser.add_argument("--registry-geometry", action="store_true")
    parser.add_argument("--wavelength-count", type=int, choices=(7, 11))
    parser.add_argument("--parameters", choices=DIMENSIONS, default=None)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--frames", type=int, default=36000)
    parser.add_argument("--optical-field-check", action="store_true",
                        help="Also measure optical flux outside the nominal field on a 384-pixel grid.")
    parser.add_argument("--reuse-fisher", type=Path)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--trial-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5202)
    parser.add_argument("--diagnostics", action="store_true",
                        help="Export model images and Jacobians, derivative checks and linearized eager bias.")
    args = parser.parse_args()
    if args.reuse_fisher and (args.mode != "fisher" or args.diagnostics):
        parser.error("--reuse-fisher requires Fisher mode without new diagnostics.")
    if args.trials < 1 or min(args.trial_start, args.seed) < 0:
        parser.error("Trial count must be positive and seed and start index nonnegative.")
    target_spec = get_target_spec(args.target)
    if args.registry_geometry:
        args.separations = [target_spec.nominal_separation_as]
        args.angles = [target_spec.nominal_position_angle_deg]
    noisy = args.mode == "retrieval_noisy"
    if noisy and args.parameters not in (None, "A4"):
        parser.error("Noisy retrieval uses all 23 parameters.")
    conditions = list(itertools.product(args.angles, args.separations))
    if args.optical_field_check and args.mode != "forward":
        parser.error("--optical-field-check requires forward mode.")
    if (not all(np.isfinite([v for condition in conditions for v in condition]))
            or min(args.separations) <= 0 or len(conditions) != len(set(conditions))
            or min(args.iterations, args.frames) < 1):
        parser.error("Use unique finite conditions, positive separations and positive counts.")
    jax.config.update("jax_enable_x64", True)
    output = args.output
    status = git("status", "--porcelain=v1", "--untracked-files=normal")
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "manifest.json", {
        "revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "git_status": status, "runner_git_blob": git("hash-object", __file__),
        "command_argv": [sys.executable, *sys.argv], "jax": jax.__version__,
        "device": str(jax.devices()[0]), "float64": True, "system_preset": PRESET,
        "wfe_seed": WFE_SEED, "rank_relative_threshold": RANK_RTOL,
        "expected_noise": NOISE, "learning_rate": LEARNING_RATE,
        "repeated_static_frames": args.frames, "registration_in_repetition": "shared",
        "conditions": conditions,
        "target": target_spec.key, "registry_reference_epoch": target_spec.reference_epoch,
        "registry_geometry": args.registry_geometry,
        "noise_seed": args.seed if noisy else None,
        "trial_indices": list(range(args.trial_start, args.trial_start + args.trials)) if noisy else [],
        "noise_seed_policy": "[seed, 1, condition_index, trial]; init [seed, 0, trial]" if noisy else None, "condition_field_order": ["pa_deg", "separation_as"],
    })
    shutil.copyfile(__file__, output / "runner_snapshot.py")
    started = perf_counter()
    system, store, binder = build_system(args.target, args.wavelength_count)
    noise = resolve_detector_noise_spec(system, NOISE, strict=True)
    size = DIMENSIONS[args.parameters or ("A2" if args.mode == "retrieval_noiseless" else "A4")]
    labels = [*KEYS[:7], *(f"{key}[Z{noll}]" for key in KEYS[7:] for noll in range(4, 12))]
    reference = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])
    if reference.size != 23:
        raise ValueError("Expected eight Noll coefficients per mirror.")
    # The scales serve as numerical coordinates and as illustrative Gaussian
    # prior widths. They are not used as a penalty in the retrieval.
    scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, reference[5]*1e-4,
                       reference[6]*1e-4, *([1.0]*16)])
    (output / "resolved_config.yaml").write_text(yaml.safe_dump({
        "system": system, "runtime_reference": dict(zip(labels, reference.tolist())),
        "scales_and_prior_widths": dict(zip(labels, scales.tolist())),
        "detector_noise": noise, "wavelengths_nm": np.asarray(binder.source.wavelengths).tolist(),
        "normalized_component_weights": np.asarray(binder.source.norm_weights).tolist(),
        "incident_component_photons": np.asarray(binder.source.raw_fluxes).tolist(),
        "build_s": perf_counter() - started,
    }, sort_keys=False))

    reused_cases = {}
    if args.reuse_fisher:
        old_manifest = json.loads((args.reuse_fisher / "manifest.json").read_text())
        new_manifest = json.loads((output / "manifest.json").read_text())
        for key in ("revision", "jax", "device", "float64", "system_preset", "wfe_seed",
                    "rank_relative_threshold", "expected_noise", "repeated_static_frames",
                    "registration_in_repetition"):
            if old_manifest[key] != new_manifest[key]:
                raise ValueError(f"Fisher reuse mismatch in {key}.")
        old_cfg = yaml.safe_load((args.reuse_fisher / "resolved_config.yaml").read_text())
        new_cfg = yaml.safe_load((output / "resolved_config.yaml").read_text())
        old_cfg.pop("build_s")
        new_cfg.pop("build_s")
        if old_cfg != new_cfg:
            raise ValueError("Fisher reuse requires an identical resolved model.")
        target_sets = {name for name, dim in DIMENSIONS.items() if dim <= size}
        for path in sorted(args.reuse_fisher.glob("case_*/summary.json")):
            record = json.loads(path.read_text())
            if record["status"] == "ok" and set(record["information"]) == target_sets:
                reused_cases[record["pa_deg"], record["separation_as"]] = (path, record)

    # Binder construction stores dimensions as JAX scalars. dLux uses them
    # as static interpolation sizes, so bind only the fitted optics parameters.
    optics = binder.optics.set("wf_npixels", int(binder.optics.wf_npixels)).set(
        "psf_npixels", int(binder.optics.psf_npixels),
    )
    source_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[:6])
    optical_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[6:])

    def values(theta):
        return dict(zip(KEYS, (*theta[:7], theta[7:15], theta[15:23])))

    def predict(theta):
        delta = ParameterStore.from_dict(values(theta))
        source = bind_source(binder.source, delta, cfg=system, bindings=source_bindings)
        calibrated_optics = bind_optics(optics, delta, optical_bindings)
        return dLux.Telescope(calibrated_optics, source, binder.detector).model()

    def components(separation, angle):
        source = bind_source(binder.source, ParameterStore.from_dict({
            KEYS[0]: separation, KEYS[3]: angle,
        }), cfg=system, bindings=source_bindings)
        positions = source.xy_positions
        wavelengths = source.wavelengths * 1e-9
        images = []
        for index in range(2):
            psf = optics.propagate(
                wavelengths, positions[index],
                source.norm_weights[index] * source.raw_fluxes[index], return_psf=True,
            )
            images.append(binder.detector.model(dLux.PSF(psf.data, psf.pixel_scale)))
        return jnp.stack(images), positions, source.raw_fluxes

    @jax.jit
    def wide_field(separation, angle):
        source = bind_source(binder.source, ParameterStore.from_dict({
            KEYS[0]: separation, KEYS[3]: angle,
        }), cfg=system, bindings=source_bindings)
        return source.model(optics.set("psf_npixels", 384))

    render = jax.jit(predict)
    render_components = jax.jit(components)

    @jax.jit
    def derivative(theta, direction):
        return jax.jvp(predict, (theta,), (direction,))[1]

    def jacobian(point):
        # One direction per execution bounds peak optical workspace and reuses
        # the same compiled executable for every column and condition.
        eye = np.eye(reference.size)[:size] * scales
        return np.stack([np.asarray(derivative(point, direction)) for direction in eye], axis=-1)

    @jax.jit
    def loss(theta, data, variance):
        # Fixed-variance Gaussian NLL relative to an exact fit.
        return 0.5 * jnp.sum((render(theta) - data)**2 / variance)

    failures = 0
    for index, (angle, separation) in enumerate(conditions):
        case = output / f"case_{index:03d}"
        case.mkdir()
        if (angle, separation) in reused_cases:
            old_path, record = reused_cases[angle, separation]
            shutil.copyfile(old_path.parent / "fisher.npz", case / "fisher.npz")
            dump(case / "summary.json", {**record, "reused_from": str(old_path)})
            print(case.name, separation, angle, "reused", flush=True)
            continue
        result = {"separation_as": separation, "pa_deg": angle}
        started = perf_counter()
        try:
            point = reference.copy()
            point[0], point[3] = separation, angle
            render_start = perf_counter()
            mu = np.asarray(render(point))
            if mu.dtype != np.float64 or not np.all(np.isfinite(mu)) or np.min(mu) < 0:
                raise ValueError("Expected a finite, nonnegative float64 detector image.")
            result.update(render_s=perf_counter() - render_start, captured_frame_e=float(mu.sum()))
            if args.mode == "forward":
                comp, positions, fluxes = map(np.asarray, render_components(separation, angle))
                positions = positions * ARCSEC_PER_RADIAN
                delta = positions[0] - positions[1]
                actual_sep = np.linalg.norm(delta)
                actual_pa = np.degrees(np.arctan2(*delta)) % 360
                if (not np.isclose(actual_sep, separation, atol=1e-12, rtol=0)
                        or abs((actual_pa - angle + 180) % 360 - 180) > 1e-10
                        or not np.allclose(positions.mean(axis=0), 0, atol=1e-12)):
                    raise ValueError("Unexpected realized binary geometry.")
                if not np.allclose(comp.sum(axis=0), mu, atol=1e-8, rtol=1e-10):
                    raise ValueError(f"Components fail additivity: {np.max(np.abs(comp.sum(0)-mu))}")
                totals = comp.sum(axis=(1, 2))
                edge = np.ones(mu.shape, dtype=bool)
                edge[5:-5, 5:-5] = False
                normalized = comp / totals[:, None, None]
                result.update(
                    realized_separation_as=float(actual_sep), realized_pa_deg=float(actual_pa),
                    positions_as=positions.tolist(), shape=list(mu.shape), pixel_scale_as=reference[6],
                    incident_component_photons=fluxes.tolist(), contrast_a_to_b=float(fluxes[0]/fluxes[1]),
                    captured_component_e=totals.tolist(), edge_fraction_5pix=normalized[:, edge].sum(1).tolist(),
                    overlap_coefficient=float(np.minimum(*normalized).sum()),
                )
                if args.optical_field_check:
                    wide = np.asarray(wide_field(separation, angle))
                    margin = (wide.shape[0] - mu.shape[0] * system["optics"]["oversample"]) // 2
                    central = wide[margin:-margin, margin:-margin]
                    result["optical_fraction_outside_nominal_within_384"] = float(1 - central.sum()/wide.sum())
                np.savez_compressed(case / "images.npz", joint=mu, components=comp)
            else:
                variance = np.asarray(expected_noise_variance(
                    jnp.asarray(mu), noise_cfg=NOISE, detector_noise=noise, variance_floor=0.5,
                ))
                if noisy:
                    # Use exact compound-noise variance for the fixed Gaussian
                    # approximation to the likelihood of the frame average.
                    read = noise["read_noise_electrons"]
                    variance = static_average_variance(mu, 1, read)
                if not np.all(np.isfinite(variance) & (variance > 0)):
                    raise ValueError("Expected positive finite variance.")
                result["variance_min_median_max_e2"] = [float(np.min(variance)), float(np.median(variance)), float(np.max(variance))]
                jac_start = perf_counter()
                jac = jacobian(point)
                white = (jac / np.sqrt(variance)[..., None]).reshape(-1, size)
                fisher = white.T @ white
                if not np.all(np.isfinite(fisher)) or fisher[0, 0] <= 0:
                    raise ValueError("Non-finite Fisher or invalid separation information.")
                result["truth_jacobian_s"] = perf_counter() - jac_start
                result["information"] = {
                    name: information_summary(fisher[:dim, :dim], scales[0] * 1e6, labels[:dim], args.frames)
                    for name, dim in DIMENSIONS.items() if dim <= size
                }
                step = scales[0] * 0.5
                delta = np.eye(reference.size)[0] * step
                finite_difference = (np.asarray(render(point + delta)) - np.asarray(render(point - delta)))
                finite_difference *= scales[0] / (2 * step)
                relative_error = np.linalg.norm(finite_difference - jac[..., 0]) / np.linalg.norm(jac[..., 0])
                # Pass the cached local separation derivative through the public
                # summed Fisher API to cross-check weighting and reduction.
                check = fim_theta(lambda q: jnp.asarray(mu) + q[0] * jac[..., 0], jnp.zeros(1), variance)
                result.update(separation_fd_relative_error=float(relative_error),
                              fisher_api_a1_relative_error=float(abs(float(check[0, 0]) / fisher[0, 0] - 1)))
                np.savez_compressed(case / "fisher.npz", scaled_fisher=fisher, scales=scales[:size],
                                    labels=labels[:size])
                if args.diagnostics:
                    eager = np.asarray(predict(point))
                    difference = eager - mu
                    beta, _, _, _ = np.linalg.lstsq(white, (difference / np.sqrt(variance)).ravel(),
                                                   rcond=np.sqrt(RANK_RTOL))
                    derivative_errors = {}
                    for column, step_scaled in ((6, 0.01), (7, 0.01), (15, 0.01)):
                        if column >= size:
                            continue
                        shift = np.eye(reference.size)[column] * scales[column] * step_scaled
                        finite = (np.asarray(render(point + shift)) - np.asarray(render(point - shift))) / (2 * step_scaled)
                        derivative_errors[labels[column]] = float(
                            np.linalg.norm(finite - jac[..., column]) / np.linalg.norm(jac[..., column])
                        )
                    result.update(eager_relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(mu)),
                                  eager_linearized_fit_bias=dict(zip(labels[:size], (beta * scales[:size]).tolist())),
                                  derivative_fd_relative_errors=derivative_errors)
                    np.savez_compressed(
                        case / "image_jacobian.npz", model=mu, eager_model=eager, variance=variance,
                        jacobian_scaled=jac, noise_weighted_jacobian_scaled=white.reshape(jac.shape),
                        scales=scales[:size], labels=labels[:size], truth=point[:size],
                    )
                if args.mode.startswith("retrieval"):
                    trial_ids = range(args.trial_start, args.trial_start + args.trials) if noisy else (None,)
                    for trial in trial_ids:
                        trial_path = case / f"trial_{trial:03d}" if noisy else case
                        trial_path.mkdir(exist_ok=True)
                        try:
                            retrieve_start = perf_counter()
                            offsets = scales[:size] * np.tile([1., -1.], (size + 1)//2)[:size]
                            offsets[4:6] *= 10.0
                            if size > 6:
                                offsets[6] *= 0.1
                                offsets[7:] *= 0.3 / np.sqrt(8)
                            if noisy:
                                offsets *= np.random.default_rng([args.seed, 0, trial]).normal(size=size)
                            data = draw_static_average(mu, args.frames, read, np.random.default_rng(
                                [args.seed, 1, index, trial],
                            )) if noisy else mu
                            fit_variance = variance / args.frames if noisy else variance
                            initial = point.copy()
                            initial[:size] += offsets
                            white_initial = (jacobian(initial) / np.sqrt(fit_variance)[..., None]).reshape(-1, size)
                            basis = EigenThetaMap.from_fim(
                                jnp.asarray(white_initial.T @ white_initial), jnp.zeros(size), whiten=True,
                            )
                            def unpack(z):
                                return jnp.asarray(initial).at[:size].add(scales[:size] * basis.theta_from_z(z))
                            def objective(z):
                                return loss(unpack(z), data, fit_variance)
                            z0 = jnp.zeros(size)
                            z_final, history = run_simple_gd(
                                objective, z0, num_steps=args.iterations, learning_rate=LEARNING_RATE,
                                optimizer=optax.sgd(LEARNING_RATE),
                            )
                            if (len(history["loss"]) != args.iterations
                                    or not np.all(np.isfinite(history["loss"]))
                                    or not np.all(np.isfinite(history["theta"]))):
                                raise ValueError("Optimizer stopped with a truncated or nonfinite trace.")
                            initial_error = initial[:size] - point[:size]
                            final_error = (np.asarray(unpack(z_final)) - point)[:size]
                            residual = np.asarray(render(unpack(z_final))) - data
                            final_chi2 = float(np.sum(residual**2 / fit_variance))
                            if not np.isfinite(final_chi2):
                                raise ValueError("Nonfinite retrieval residual.")
                            converged = bool(abs(final_error[0]) < 0.01e-6 and final_chi2 < 1e-8)
                            record = {}
                            if noisy:
                                score_norm = float(jnp.linalg.norm(jax.grad(objective)(z_final)))
                                delta_sigma = abs(float(
                                    (unpack(z_final)[0] - unpack(history["theta"][-2] if args.iterations > 1 else z0)[0]) * 1e6
                                )) / result["information"]["A4"]["repeated_marginal_sigma_uas"]
                                converged = score_norm < 0.05 and delta_sigma < 0.02
                                record.update(whitened_score_norm=score_norm, last_sep_step_in_sigma=delta_sigma,
                                              reduced_chi2=final_chi2 / (mu.size - size),
                                              predicted_sigma_uas=result["information"]["A4"]["repeated_marginal_sigma_uas"],
                                              trial=trial)
                            record.update(initial_sep_error_uas=float(initial_error[0] * 1e6),
                                          final_abs_sep_error_uas=float(abs(final_error[0]) * 1e6),
                                          iterations_completed=args.iterations,
                                          final_sep_error_uas=float(final_error[0] * 1e6),
                                          initial_delta_nll=float(objective(z0)),
                                          final_delta_nll=0.5 * final_chi2,
                                          convergence_criterion_met=converged, termination="iteration_budget",
                                          final_parameter_errors=dict(zip(labels[:size], final_error.tolist())),
                                          retrieval_s=perf_counter() - retrieve_start)
                            states = np.asarray(jax.vmap(unpack)(history["theta"]))
                            np.savez_compressed(
                                trial_path / "retrieval.npz", residual=residual, data=data,
                                expected_frame=mu, fit_variance=fit_variance,
                                separation_error_uas=np.r_[initial_error[0], states[:, 0] - point[0]] * 1e6,
                                delta_nll=np.r_[np.asarray(history["loss"]), 0.5 * final_chi2],
                                initial=initial, final=np.asarray(unpack(z_final)), truth=point,
                                scaled_initial_fisher=white_initial.T @ white_initial,
                            )
                            if noisy:
                                dump(trial_path / "summary.json", {**record, "status": "ok"})
                                print(case.name, trial_path.name, record["final_sep_error_uas"],
                                      record["convergence_criterion_met"], flush=True)
                            else:
                                result.update(record)
                        except Exception as exc:
                            if not noisy:
                                raise
                            failures += 1
                            dump(trial_path / "summary.json", {"trial": trial, "status": "failed",
                                 "error": f"{type(exc).__name__}: {exc}"})
                            print(case.name, trial_path.name, "failed", str(exc), flush=True)
            result["status"] = "ok"
        except Exception as exc:
            failures += 1
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        result["wall_s"] = perf_counter() - started
        dump(case / "summary.json", result)
        print(case.name, separation, angle, result["status"], result["wall_s"], result.get("error", ""), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
