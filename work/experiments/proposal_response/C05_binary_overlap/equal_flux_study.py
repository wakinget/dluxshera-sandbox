"""Seven-target native-flux vs. equal-incident-flux Fisher comparison (Task 3).

For each curated target, evaluates two photometric states at the registry
geometry (native separation, PA, and A:B contrast unchanged):

- native: the target registry's own total incident in-band photon flux.
- equal_flux: total incident in-band photon flux normalized to Alpha Cen's,
  holding contrast, separation, PA and each component's SED shape fixed.

Both states share identical optics, detector and inference configuration.
Reports A1-A4 static Fisher forecasts at 30 s and 1,800 s equivalent
exposure, and the captured (post-clipping) detector flux for each case.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import dLux
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_study import (  # noqa: E402
    ARCSEC_PER_RADIAN, DIMENSIONS, FRAME_S, KEYS, NOISE, ParameterStore,
    bind_optics, bind_source, build_system, dump, expected_noise_variance,
    fim_theta, get_target_spec, git, information_summary, resolve_detector_noise_spec,
)
from dluxshera.systems.base import SheraBinder  # noqa: E402

TARGETS = ("XI_BOO", "36_OPH", "70_OPH", "ALPHA_CEN", "HR_2667_2668", "P_ERI", "61_CYG")
FRAMES_30S = round(30.0 / FRAME_S)
FRAMES_1800S = round(1800.0 / FRAME_S)


def photometric_states(target_key, alpha_cen_log_flux):
    """Native and equal-flux (store, binder) pairs for one target."""
    system, store, binder = build_system(target_key)
    states = {"native": (system, store, binder)}
    equal_store = store.replace({"source.log_flux_total": alpha_cen_log_flux})
    equal_binder = SheraBinder(system, binder.forward_spec, equal_store)
    states["equal_flux"] = (system, equal_store, equal_binder)
    return states


def evaluate_case(system, store, binder, scales, labels):
    """Forward image, flux accounting and A1-A4 Fisher at this photometric state."""
    optics = binder.optics.set("wf_npixels", int(binder.optics.wf_npixels)).set(
        "psf_npixels", int(binder.optics.psf_npixels))
    source_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[:6])
    optical_bindings = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[6:])
    point = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])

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
    incident = np.asarray(binder.source.raw_fluxes)
    noise = resolve_detector_noise_spec(system, NOISE, strict=True)
    variance = np.asarray(expected_noise_variance(mu, noise_cfg=NOISE, detector_noise=noise,
                                                 variance_floor=0.5))
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError("Expected finite positive variance.")
    directions = np.diag(scales)
    jac = np.stack([np.asarray(derivative(point, direction)) for direction in directions], axis=-1)
    white = (jac / np.sqrt(variance[..., None])).reshape(-1, len(scales))
    fisher = white.T @ white
    if not np.all(np.isfinite(fisher)) or fisher[0, 0] <= 0:
        raise ValueError("Non-finite Fisher or invalid separation information.")
    check = fim_theta(lambda q: jnp.asarray(mu) + q[0] * jac[..., 0], jnp.zeros(1), variance)
    api_relative = float(abs(float(check[0, 0]) / fisher[0, 0] - 1))
    information = {}
    for frames_label, frames in (("30s", FRAMES_30S), ("1800s", FRAMES_1800S)):
        information[frames_label] = {
            name: information_summary(fisher[:dim, :dim], scales[0] * 1e6, labels[:dim], frames)
            for name, dim in DIMENSIONS.items()
        }
    return {
        "separation_as": float(point[0]), "pa_deg": float(point[3]),
        "incident_component_photons": incident.tolist(), "incident_total_photons": float(incident.sum()),
        "contrast_a_to_b": float(point[5]), "captured_detector_e": float(mu.sum()),
        "captured_fraction": float(mu.sum() / incident.sum()),
        "fisher_api_a1_relative_error": api_relative,
        "information": information,
    }, mu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)
    scales = None
    labels = [*KEYS[:7], *(f"{key}[Z{noll}]" for key in KEYS[7:] for noll in range(4, 12))]

    alpha_system, alpha_store, _ = build_system("ALPHA_CEN")
    alpha_log_flux = float(alpha_store.get("source.log_flux_total"))

    manifest = {
        "revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "command_argv": [sys.executable, *sys.argv], "jax": jax.__version__,
        "device": str(jax.devices()[0]), "float64": True,
        "frames_30s": FRAMES_30S, "frames_1800s": FRAMES_1800S,
        "alpha_cen_log_flux_total": alpha_log_flux,
        "alpha_cen_incident_total_photons": 10 ** alpha_log_flux,
        "targets": TARGETS, "cases": {},
    }
    for target_key in TARGETS:
        spec = get_target_spec(target_key)
        states = photometric_states(target_key, alpha_log_flux)
        for state_name, (system, store, binder) in states.items():
            point6 = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])
            if scales is None or True:
                scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, point6[5] * 1e-4, point6[6] * 1e-4,
                                   *([1.0] * 16)])
            if not np.allclose(point6[[0, 3]], [spec.nominal_separation_as, spec.nominal_position_angle_deg]):
                raise ValueError(f"Expected registry geometry for {target_key}.")
            case, mu = evaluate_case(system, store, binder, scales, labels)
            case_dir = args.output / target_key / state_name
            case_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(case_dir / "image.npz", model=mu)
            manifest["cases"][f"{target_key}/{state_name}"] = case
            print(target_key, state_name, "sep", case["separation_as"], "captured_frac",
                  round(case["captured_fraction"], 4),
                  "A4 1800s marginal uas", case["information"]["1800s"]["A4"]["repeated_marginal_sigma_uas"],
                  flush=True)
    manifest["wall_s"] = perf_counter() - started
    dump(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
