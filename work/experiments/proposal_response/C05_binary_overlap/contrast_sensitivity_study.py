"""Controlled separation × flux-ratio Fisher sensitivity sweep (Task 4).

Holds total incident in-band photon flux fixed at the Alpha Cen value and
holds each component's SED shape fixed at the Alpha Cen A/B spectra, while
varying only ``source.contrast`` (A:B flux ratio) and ``source.separation_as``
at one representative position angle (90 deg). Optics, detector and the
23-parameter inference definition match the existing A05/C05 static study.
"""

import argparse
import itertools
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
    DIMENSIONS, FRAME_S, KEYS, NOISE, ParameterStore, bind_optics, bind_source,
    build_system, dump, expected_noise_variance, fim_theta, git,
    information_summary, resolve_detector_noise_spec,
)

FRAMES_1800S = round(1800.0 / FRAME_S)
SEPARATIONS_AS = (4.69, 6.714, 8.0, 9.765, 12.7, 16.0)
CONTRASTS = (0.991, 2.148, 3.366, 7.015)
PA_DEG = 90.0


def evaluate(system, binder, point, scales, labels):
    optics = binder.optics.set("wf_npixels", int(binder.optics.wf_npixels)).set(
        "psf_npixels", int(binder.optics.psf_npixels))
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
    information = {
        name: information_summary(fisher[:dim, :dim], scales[0] * 1e6, labels[:dim], FRAMES_1800S)
        for name, dim in DIMENSIONS.items() if dim in (DIMENSIONS["A2"], DIMENSIONS["A4"], DIMENSIONS["A3"])
    }
    scale_ppm = 1e6 / point[6]
    for name in ("A3", "A4"):
        n = DIMENSIONS[name]
        corr = information[name]["separation_correlations"]
        information[name]["sep_scale_correlation"] = corr["optics.plate_scale_as_per_pix"] if corr else None
    return {
        "separation_as": float(point[0]), "pa_deg": float(point[3]), "contrast": float(point[5]),
        "incident_total_photons": float(incident.sum()), "captured_detector_e": float(mu.sum()),
        "captured_fraction": float(mu.sum() / incident.sum()),
        "fisher_api_a1_relative_error": api_relative, "information": information,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)

    system, store, binder = build_system("ALPHA_CEN")
    alpha_log_flux = float(store.get("source.log_flux_total"))
    labels = [*KEYS[:7], *(f"{key}[Z{noll}]" for key in KEYS[7:] for noll in range(4, 12))]

    manifest = {
        "revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "command_argv": [sys.executable, *sys.argv], "jax": jax.__version__,
        "device": str(jax.devices()[0]), "float64": True,
        "frames_1800s": FRAMES_1800S, "pa_deg": PA_DEG,
        "separations_as": SEPARATIONS_AS, "contrasts": CONTRASTS,
        "fixed_total_incident_photons": 10 ** alpha_log_flux,
        "fixed_sed_source": "ALPHA_CEN A/B component spectra (unchanged across the sweep)",
        "cases": {},
    }
    for separation, contrast in itertools.product(SEPARATIONS_AS, CONTRASTS):
        store_i = store.replace({
            "source.separation_as": separation, "source.position_angle_deg": PA_DEG,
            "source.contrast": contrast, "source.log_flux_total": alpha_log_flux,
        })
        from dluxshera.systems.base import SheraBinder
        binder_i = SheraBinder(system, binder.forward_spec, store_i)
        point = np.concatenate([np.atleast_1d(store_i.get(key)) for key in KEYS])
        scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, point[5] * 1e-4, point[6] * 1e-4, *([1.0] * 16)])
        case = evaluate(system, binder_i, point, scales, labels)
        manifest["cases"][f"sep_{separation}/contrast_{contrast}"] = case
        print(separation, contrast, "A4 1800s marginal uas",
              case["information"]["A4"]["repeated_marginal_sigma_uas"],
              "captured_frac", round(case["captured_fraction"], 4), flush=True)
    manifest["wall_s"] = perf_counter() - started
    dump(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
