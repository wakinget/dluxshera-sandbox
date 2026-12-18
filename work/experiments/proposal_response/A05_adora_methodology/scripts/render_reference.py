"""Render a matched pupil pair using the C05 static SHERA model."""

import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

import dLux
import dLux.utils as dlu
import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "C05_binary_overlap"))
from run_study import (  # noqa: E402
    ARCSEC_PER_RADIAN, FRAME_S, KEYS, NOISE, PRESET, WFE_SEED, ParameterStore,
    bind_optics, bind_source, build_system,
    dump, expected_noise_variance, fim_theta, get_target_spec, git,
    resolve_detector_noise_spec,
)

C05 = Path("Results/binary_overlap_study")


def render_case(system, binder, optics, point, scales, labels, output):
    started = perf_counter()
    optics = optics.set("wf_npixels", int(optics.wf_npixels)).set(
        "psf_npixels", int(optics.psf_npixels)
    )
    source_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[:6])
    optical_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[6:])

    def predict(theta):
        state = ParameterStore.from_dict(dict(zip(KEYS, (*theta[:7], theta[7:15], theta[15:23]))))
        source = bind_source(binder.source, state, cfg=system, bindings=source_bindings)
        optical = bind_optics(optics, state, optical_bindings)
        return dLux.Telescope(optical, source, binder.detector).model()

    render = jax.jit(predict)

    @jax.jit
    def derivative(theta, direction):
        return jax.jvp(predict, (theta,), (direction,))[1]

    @jax.jit
    def optical_sums(wavelength, position):
        # Match the installed dLux ThreePlaneOpticalSystem propagation at M2.
        wave = dLux.Wavefront(optics.wf_npixels, optics.p1_diameter, wavelength).tilt(position)
        for layer in optics.p1_layers.values():
            wave *= layer
        wave = wave.propagate_fresnel_AS(
            optics.plane_separation * optics.magnification, pad=optics.pad_factor,
        )
        before = wave.psf.sum()
        transmitted = before
        for layer in optics.p2_layers.values():
            scaled = dlu.scale_layer(
                layer, optics.p2_diameter * optics.magnification / optics.wf_npixels,
                optics.p1_diameter / optics.wf_npixels, optics.pad_factor * optics.wf_npixels,
            )
            if hasattr(scaled, "transmission"):
                transmitted = (wave.psf * scaled.transmission**2).sum()
            wave *= scaled
        return jnp.array([before, transmitted, wave.psf.sum(),
                          optics.propagate_mono(wavelength, position).sum()])

    mu = np.asarray(render(point))
    if mu.dtype != np.float64 or np.min(mu) < 0 or not np.isfinite(mu).all():
        raise ValueError("Expected finite nonnegative float64 counts.")
    render_seconds = perf_counter() - started
    noise = resolve_detector_noise_spec(system, NOISE, strict=True)
    variance = np.asarray(expected_noise_variance(mu, noise_cfg=NOISE, detector_noise=noise,
                                                 variance_floor=0.5))
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError("Expected finite positive variance.")
    jac_started = perf_counter()
    directions = np.diag(scales)
    jac = np.stack([np.asarray(derivative(point, direction)) for direction in directions], axis=-1)
    jac_seconds = perf_counter() - jac_started
    raw = jac / scales
    white = raw / np.sqrt(variance[..., None])
    checks = {}
    for i, fraction in ((0, 0.5), (6, 0.01), (7, 0.01), (15, 0.01)):
        shift = fraction * directions[i]
        finite = np.asarray(render(point + shift) - render(point - shift)) / (2 * fraction)
        relative = np.linalg.norm(finite - jac[..., i]) / np.linalg.norm(jac[..., i])
        checks[labels[i]] = {"physical_half_step": float(shift[i]), "relative_l2": float(relative)}
    white_sep = white[..., 0] * scales[0]
    check = fim_theta(lambda q: jnp.asarray(mu) + q[0] * jac[..., 0], jnp.zeros(1), variance)
    api_relative = float(abs(float(check[0, 0]) / np.sum(white_sep**2) - 1))
    source = binder.source
    wavelengths = np.asarray(source.wavelengths)
    positions = np.asarray(source.xy_positions)
    weights = np.asarray(source.norm_weights)
    incident = np.asarray(source.raw_fluxes)
    propagated = np.array([
        [np.asarray(optical_sums(wavelength * 1e-9, position)) for wavelength in wavelengths]
        for position in positions
    ])
    plane_counts = np.einsum("s,sw,swp->p", incident, weights, propagated)
    axes = [(np.arange(n) - (n - 1) / 2) * point[6] for n in mu.shape]
    np.savez_compressed(output / "image_jacobian.npz", model=mu, variance=variance,
                        jacobian_raw=raw, jacobian_weighted=white, scales=scales, labels=labels,
                        truth=point, x_as=axes[1], y_as=axes[0], source_positions_as=positions * ARCSEC_PER_RADIAN,
                        positions_as=-positions * ARCSEC_PER_RADIAN)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump({
        "system": system, "runtime_reference": dict(zip(labels, point.tolist())),
        "scale_by_parameter": dict(zip(labels, scales.tolist())), "detector_noise": noise,
        "wavelengths_nm": wavelengths.tolist(), "normalized_component_weights": weights.tolist(),
        "incident_component_photons": incident.tolist(),
    }, sort_keys=False))
    return {
        "finite_difference": checks, "public_fisher_a1_relative_error": api_relative,
        "incident_photons": float(incident.sum()), "pre_m2_model_photons": float(plane_counts[0]),
        "m2_energy_after_aperture_before_normalization_in_incident_units": float(plane_counts[1]),
        "post_m2_model_photons": float(plane_counts[2]),
        "pre_detector_field_model_photons": float(plane_counts[3]),
        "captured_detector_e": float(mu.sum()), "dp_opd_abs_max_m": float(np.max(np.abs(optics.dp.opd))),
        "render_s": render_seconds, "jacobian_s": jac_seconds, "case_wall_s": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    target = get_target_spec("ALPHA_CEN")
    system, store, binder = build_system(target.key)
    controls = deepcopy(system)
    # Replace the constructed phase layer directly. The binder's default
    # resolution can restore the packaged map from a null path.
    controls["optics"].update(dp_path=None, dp_override="zero M1 DP OPD at runtime")
    nominal_optics = binder.optics
    neutral_optics = nominal_optics.set("p1_layers.dp.opd", jnp.zeros_like(nominal_optics.dp.opd))
    point = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])
    if not np.allclose(point[[0, 3]], [target.nominal_separation_as, target.nominal_position_angle_deg]):
        raise ValueError("Expected the registry geometry at the runtime reference.")
    scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, point[5]*1e-4, point[6]*1e-4, *([1.0]*16)])
    labels = [*KEYS[:7], *(f"{key}[Z{noll}]" for key in KEYS[7:] for noll in range(4, 12))]
    manifest = {
        "revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "runner_git_blob": git("hash-object", __file__),
        "c05_runner_git_blob": git("hash-object", str(Path(sys.path[0]) / "run_study.py")),
        "command_argv": [sys.executable, *sys.argv], "jax": jax.__version__,
        "device": str(jax.devices()[0]), "float64": True, "system_preset": PRESET,
        "packages": {package: version(package) for package in ("dLux", "dLuxToliman", "numpy")},
        "working_tree_tracked_status": git("status", "--porcelain=v1", "--untracked-files=no"),
        "input_sha256": {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in [system["optics"]["dp_path"], *(
                value for layer in system["detector"]["layers"]
                for key, value in layer.items() if key.endswith("_path")
            )]
        },
        "wfe_seed": WFE_SEED, "frame_s": FRAME_S, "expected_noise": NOISE, "variance_floor_e2": 0.5,
        "target": target.key, "registry_epoch": target.reference_epoch,
        "separation_as": point[0], "pa_deg": point[3], "cases": {},
        "coordinates": "Pixel centers in array-positive arcsec. Detector centers reverse both input sky axes.",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, config, optics in (("dp", system, nominal_optics), ("no_dp", controls, neutral_optics)):
        output = args.output / name
        output.mkdir()
        case = render_case(config, binder, optics, point, scales, labels, output)
        manifest["cases"][name] = case
        print(name, json.dumps(case), flush=True)

    nominal = manifest["cases"]["dp"]
    control = manifest["cases"]["no_dp"]
    if not (nominal["dp_opd_abs_max_m"] > 0 == control["dp_opd_abs_max_m"]):
        raise ValueError("The pupil phase toggle did not take effect.")
    archived_case = C05 / "target_ALPHA_CEN_forward/case_000/images.npz"
    with np.load(archived_case) as old, np.load(args.output / "dp/image_jacobian.npz") as new:
        diff = new["model"] - old["joint"]
        manifest["c05_nominal_psf_relative_l2"] = float(np.linalg.norm(diff) / np.linalg.norm(old["joint"]))
    manifest["c05_nominal_psf_source"] = str(archived_case)
    manifest["wall_s"] = perf_counter() - started
    dump(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
