"""Matched DP/no-DP pupil sampling convergence study at the Alpha Cen registry geometry.

Holds detector sampling, field of view, incident photon budget, optical state
(seeded WFE, source SEDs, registry geometry) and the 23-parameter inference
definition fixed. Only ``optics.pupil_npix`` (and ``wf_npixels`` downstream)
varies. Reuses the C05/A05 render path so the matched pair is numerically
identical to the existing A05 baseline at 256 samples.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

import dLux
import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "C05_binary_overlap"))
from run_study import (  # noqa: E402
    ARCSEC_PER_RADIAN, FRAME_S, KEYS, NOISE, PRESET, WFE_SEED, ParameterStore,
    bind_optics, bind_source, dump, expected_noise_variance, fim_theta, get_target_spec, git,
    resolve_detector_noise_spec,
)
from dluxshera.config.io import load_user_config  # noqa: E402
from dluxshera.config.resolver import resolve_config  # noqa: E402
from dluxshera.systems.base import SheraBinder, compose_forward_spec  # noqa: E402

REFERENCE_NPIX = 256


def build_system_at(target_key, npix, detector_npix=None):
    """Build the matched reference, with an optional detector field override."""
    system = resolve_config(load_user_config(
        config_path=None, system_preset=PRESET, experiment_preset=None,
    ))["system"]
    system["optics"]["pupil_npix"] = npix
    if detector_npix is not None:
        system["optics"]["psf_npix"] = detector_npix
    system["source"].update(kind="binary_target", target=target_key, exposure_time_s=FRAME_S)
    system["detector"]["layers"] = [
        layer for layer in system["detector"]["layers"]
        if layer["name"] not in {"jitter", "smear"}
    ]
    rng = np.random.default_rng(WFE_SEED)
    wfe = {}
    for mirror in ("primary", "secondary"):
        coefficients = rng.normal(size=8)
        wfe[f"optics.{mirror}.zernike_coeffs_nm"] = 0.3 * coefficients / np.linalg.norm(coefficients)
    spec = compose_forward_spec(system)
    store = ParameterStore.from_spec_defaults(spec).refresh_derived(spec).replace(wfe)
    return system, store, SheraBinder(system, spec, store)


def forward_case(system, binder, optics, point, scales, labels):
    """Model, captured flux and incident-photon accounting only. No Jacobian."""
    started = perf_counter()
    optics = optics.set("wf_npixels", int(optics.wf_npixels)).set(
        "psf_npixels", int(optics.psf_npixels))
    source_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[:6])
    optical_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[6:])

    def predict(theta):
        state = ParameterStore.from_dict(dict(zip(KEYS, (*theta[:7], theta[7:15], theta[15:23]))))
        source = bind_source(binder.source, state, cfg=system, bindings=source_bindings)
        optical = bind_optics(optics, state, optical_bindings)
        return dLux.Telescope(optical, source, binder.detector).model()

    render = jax.jit(predict)
    mu = np.asarray(render(point))
    if mu.dtype != np.float64 or np.min(mu) < 0 or not np.isfinite(mu).all():
        raise ValueError("Expected finite nonnegative float64 counts.")
    incident = float(np.asarray(binder.source.raw_fluxes).sum())
    return {
        "render_s": perf_counter() - started, "captured_detector_e": float(mu.sum()),
        "incident_photons": incident, "dp_opd_abs_max_m": float(np.max(np.abs(optics.dp.opd))),
        "wf_npixels": int(optics.wf_npixels),
    }, mu


def fisher_case(system, binder, optics, point, scales, labels, output):
    """Full 23-column serial-JVP Jacobian, matching render_reference.render_case."""
    started = perf_counter()
    optics = optics.set("wf_npixels", int(optics.wf_npixels)).set(
        "psf_npixels", int(optics.psf_npixels))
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
    white_sep = white[..., 0] * scales[0]
    check = fim_theta(lambda q: jnp.asarray(mu) + q[0] * jac[..., 0], jnp.zeros(1), variance)
    api_relative = float(abs(float(check[0, 0]) / np.sum(white_sep**2) - 1))
    axes = [(np.arange(n) - (n - 1) / 2) * point[6] for n in mu.shape]
    np.savez_compressed(output / "image_jacobian.npz", model=mu, variance=variance,
                        jacobian_raw=raw, jacobian_weighted=white, scales=scales, labels=labels,
                        truth=point, x_as=axes[1], y_as=axes[0])
    incident = float(np.asarray(binder.source.raw_fluxes).sum())
    return {
        "public_fisher_a1_relative_error": api_relative, "incident_photons": incident,
        "captured_detector_e": float(mu.sum()), "dp_opd_abs_max_m": float(np.max(np.abs(optics.dp.opd))),
        "render_s": render_seconds, "jacobian_s": jac_seconds, "case_wall_s": perf_counter() - started,
        "wf_npixels": int(optics.wf_npixels),
    }


def optics_pair(system, binder):
    """Nominal (dp) and phase-neutral (no_dp) optics, matching render_reference.main."""
    controls = deepcopy(system)
    controls["optics"].update(dp_path=None, dp_override="zero M1 DP OPD at runtime")
    nominal_optics = binder.optics
    neutral_optics = nominal_optics.set("p1_layers.dp.opd", jnp.zeros_like(nominal_optics.dp.opd))
    return {"dp": (system, nominal_optics), "no_dp": (controls, neutral_optics)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--npix", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--stage", choices=("forward", "fisher"), default="forward")
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    target = get_target_spec("ALPHA_CEN")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "command_argv": [sys.executable, *sys.argv], "jax": jax.__version__,
        "device": str(jax.devices()[0]), "float64": True, "system_preset": PRESET,
        "wfe_seed": WFE_SEED, "frame_s": FRAME_S, "target": target.key,
        "registry_epoch": target.reference_epoch, "stage": args.stage,
        "npix": args.npix, "cases": {},
    }
    for npix in args.npix:
        system, store, binder = build_system_at(target.key, npix)
        point = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])
        if not np.allclose(point[[0, 3]], [target.nominal_separation_as, target.nominal_position_angle_deg]):
            raise ValueError("Expected the registry geometry at the runtime reference.")
        scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, point[5] * 1e-4, point[6] * 1e-4, *([1.0] * 16)])
        labels = [*KEYS[:7], *(f"{key}[Z{noll}]" for key in KEYS[7:] for noll in range(4, 12))]
        for name, (config, optics) in optics_pair(system, binder).items():
            case_dir = args.output / f"npix_{npix}" / name
            case_dir.mkdir(parents=True, exist_ok=True)
            if args.stage == "forward":
                case, mu = forward_case(config, binder, optics, point, scales, labels)
                np.savez_compressed(case_dir / "forward.npz", model=mu, truth=point,
                                    scales=scales, labels=labels)
            else:
                case = fisher_case(config, binder, optics, point, scales, labels, case_dir)
            (case_dir / "resolved_config.yaml").write_text(yaml.safe_dump({
                "system_preset": PRESET, "pupil_npix": npix,
                "wavelengths_nm": np.asarray(binder.source.wavelengths).tolist(),
            }, sort_keys=False))
            manifest["cases"][f"npix_{npix}/{name}"] = case
            print(npix, name, args.stage, json.dumps(case), flush=True)
    manifest["wall_s"] = perf_counter() - started
    dump(args.output / f"manifest_{args.stage}.json", manifest)


if __name__ == "__main__":
    main()
