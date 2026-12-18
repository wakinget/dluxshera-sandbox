"""Static C05 photon-label experiment and seven-target photometry comparison."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import dLux
import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "A05_adora_methodology/scripts")]
from pupil_sampling_study import build_system_at
from equal_flux_study import FRAMES_1800S, TARGETS
from run_study import (DIMENSIONS, FRAME_S, KEYS, NOISE, PRESET, RANK_RTOL, WFE_SEED,
                       ParameterStore, bind_optics, bind_source, dump,
                       expected_noise_variance, git, information_summary,
                       resolve_detector_noise_spec)

GRID = (0.4, 1, 2, 3, 4.5, 4.69, 6.1, 8.1, 9.765, 10.2, 12.3, 12.7, 16)
CONTRAST_GRID = (0.4, 2, 4.69, 9.765, 12.7, 16)
RATIOS = (1., 2.15, 1 / 0.3, 5.44, 7.02)
ROI = 384
LABELS = [*KEYS[:7], *(f"{key}[Z{n}]" for key in KEYS[7:] for n in range(4, 12))]


def point_for(store):
    return np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])


def steps(point):
    return np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4,
                     point[5] * 1e-4, point[6] * 1e-4, *([1.] * 16)])


def renderers(system, binder):
    optical = binder.optics
    for key in ("wf_npixels", "psf_npixels"):
        optical = optical.set(key, int(getattr(optical, key)))
    sb = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[:6])
    ob = tuple((key, binder.forward_spec.get(key).binding) for key in KEYS[6:])

    def bind(theta):
        state = ParameterStore.from_dict(dict(zip(KEYS, (*theta[:7], theta[7:15], theta[15:23]))))
        return bind_source(binder.source, state, cfg=system, bindings=sb), bind_optics(optical, state, ob)

    def predict(theta, split):
        source, optics = bind(theta)
        if not split:
            return dLux.Telescope(optics, source, binder.detector).model()
        weights = source.norm_weights * source.raw_fluxes[:, None]

        def propagate(position, weight):
            return optics.propagate(source.wavelengths * 1e-9, position, weight, return_psf=True)

        psfs = jax.vmap(propagate)(source.xy_positions, weights)
        detect = binder.detector.model
        a, b = (detect(dLux.PSF(psfs.data[i], psfs.pixel_scale[i])) for i in range(2))
        joint = detect(dLux.PSF(psfs.data.sum(0), psfs.pixel_scale.mean()))
        return jnp.stack((a, b, joint))

    return (jax.jit(predict, static_argnums=1),
            jax.jit(lambda p, d, split: jax.jvp(lambda q: predict(q, split), (p,), (d,))[1],
                    static_argnums=2))


def evaluate(render, jvp, point, split):
    image = np.asarray(render(point, split))
    jac = np.stack([np.asarray(jvp(point, direction, split))
                    for direction in np.diag(steps(point))], axis=-1)
    assert image.dtype == np.float64 and image.shape[-2:] == (ROI, ROI)
    assert np.all(image >= 0) and np.isfinite(jac).all()
    return image, jac


def relative_error(actual, expected):
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def fisher(image, jac, variance=None):
    variance = image if variance is None else variance
    positive = variance > 0
    assert np.all(jac[~positive] == 0)
    white = jac[positive] / np.sqrt(variance[positive, None])
    return white.T @ white


def marginal(matrix, point):
    result = {}
    for mode, n in DIMENSIONS.items():
        info = information_summary(matrix[:n, :n], steps(point)[0] * 1e6, LABELS[:n], FRAMES_1800S)
        eig = info["fisher_eigenvalues_ascending"]
        corr = info["separation_correlations"]
        result[mode] = dict(
            sigma_uas=info["repeated_marginal_sigma_uas"], rank=info["rank"],
            condition=info["condition_number"], min_eigenvalue=eig[0], max_eigenvalue=eig[-1],
            null_sep_projection=info["discarded_separation_projection_norm"],
            sep_scale_corr=corr.get(KEYS[6]) if corr else None,
        )
    return result


def component_photometry(point):
    r = point[5]
    return 10 ** point[4] * np.array([r, 1.]) / (1 + r)


def sweep_case(point, image, jac, ratio, errors):
    changed = point.copy()
    changed[5] = ratio
    photons = component_photometry(changed)
    assert np.isclose(photons.sum(), 10 ** point[4], rtol=1e-14)
    assert np.isclose(photons[0] / photons[1], ratio, rtol=1e-14)
    factor = photons / component_photometry(point)
    mu = image[:2] * factor[:, None, None]
    derivative = jac[:2] * factor[:, None, None, None]
    # Differentiate the A/B partition at fixed total flux and in the new scaled contrast coordinate.
    derivative[..., 5] = mu * (1e-4 / (1 + ratio)) * np.array([1., -ratio])[:, None, None]
    overlap = fisher(mu.sum(0), derivative.sum(0))
    isolated = fisher(mu[0], derivative[0]) + fisher(mu[1], derivative[1])
    psd = np.linalg.eigvalsh(isolated - overlap)[0] / np.linalg.eigvalsh(isolated)[-1]
    assert psd >= -1e-12
    row = dict(separation_as=changed[0], pa_deg=changed[3], contrast_a_to_b=ratio,
               incident_A=photons[0], incident_B=photons[1], captured_A=mu[0].sum(),
               captured_B=mu[1].sum(), captured_fraction=mu.sum()/photons.sum(),
               psd_min_relative=psd, **errors)
    for prefix, matrix in (("overlap", overlap), ("isolated", isolated)):
        for mode, values in marginal(matrix, changed).items():
            row.update({f"{prefix}_{mode}_{name}": value for name, value in values.items()})
    for mode in DIMENSIONS:
        a, b = (row[f"{prefix}_{mode}_sigma_uas"] for prefix in ("overlap", "isolated"))
        row[f"gamma_{mode}"] = a / b if a is not None and b is not None else None
        assert row[f"gamma_{mode}"] is None or row[f"gamma_{mode}"] >= 1 - 1e-8
    for prefix in ("overlap", "isolated"):
        a, b = (row[f"{prefix}_{mode}_sigma_uas"] for mode in ("A3", "A2"))
        row[f"{prefix}_scale_penalty_A3_over_A2"] = a / b if a is not None and b is not None else None
    return row, overlap, isolated


def target_case(output, target, alpha_log, reference):
    system, store, binder = build_system_at(target, 256, ROI)
    native = point_for(store)
    equal = native.copy()
    equal[4] = alpha_log
    render, jvp = renderers(system, binder)
    # Direct JVPs at both fluxes by stacking them as sequential compiled calls.
    native_mu, native_jac = evaluate(render, jvp, native, False)
    if native[4] == equal[4]:
        equal_mu, equal_jac = native_mu, native_jac
    else:
        equal_mu, equal_jac = evaluate(render, jvp, equal, False)
    fn, fe = fisher(native_mu, native_jac), fisher(equal_mu, equal_jac)
    factor = 10 ** (alpha_log - native[4])
    errors = dict(image_scaling_error=relative_error(equal_mu, native_mu * factor),
                  jacobian_scaling_error=relative_error(equal_jac, native_jac * factor),
                  fisher_scaling_error=relative_error(fe, fn * factor))
    assert max(errors.values()) < 1e-11
    row = dict(target=target, separation_as=native[0], pa_deg=native[3],
               contrast_a_to_b=native[5], **errors)
    noise = resolve_detector_noise_spec(system, NOISE, strict=True)
    for name, point, mu, jac, matrix in (("native", native, native_mu, native_jac, fn),
                                         ("equal", equal, equal_mu, equal_jac, fe)):
        incident = component_photometry(point).sum()
        row.update({f"{name}_incident": incident, f"{name}_captured": mu.sum(),
                    f"{name}_captured_fraction": mu.sum() / incident})
        old_name = "equal_flux" if name == "equal" or native[4] == equal[4] else name
        old = reference["cases"].get(f"{target}/{old_name}")
        if old:
            path = output.parent / "response_roi" / target / old_name / "image.npz"
            with np.load(path) as data:
                assert relative_error(mu, data["model"]) < 1e-11
            row[f"{name}_shot_read_source"] = str(path.parent.relative_to(output.parent))
            for mode in DIMENSIONS:
                row[f"{name}_shot_read_{mode}_uas"] = old["information"]["1800s"][mode]["repeated_marginal_sigma_uas"]
        else:
            variance = np.asarray(expected_noise_variance(mu, noise_cfg=NOISE, detector_noise=noise,
                                                          variance_floor=0.5))
            row[f"{name}_shot_read_source"] = "computed in reconciliation"
            for mode, info in marginal(fisher(mu, jac, variance), point).items():
                row[f"{name}_shot_read_{mode}_uas"] = info["sigma_uas"]
        for mode, info in marginal(matrix, point).items():
            row[f"{name}_{mode}_uas"] = info["sigma_uas"]
    for mode in DIMENSIONS:
        scaled = row[f"native_{mode}_uas"] / np.sqrt(factor)
        direct = row[f"equal_{mode}_uas"]
        row[f"scaled_native_{mode}_uas"] = scaled
        row[f"scaled_minus_equal_{mode}_uas"] = scaled - direct
        assert np.isclose(scaled, direct, atol=0, rtol=1e-7)
    np.savez(output / f"target_{target}_fisher.npz", native=fn, equal=fe, scales=steps(native))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sweep", "targets", "check"))
    parser.add_argument("--pupil", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("Results/binary_overlap_study/reconciliation"))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    start = perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pupil = 256 if args.mode == "targets" else args.pupil
    system, store, binder = build_system_at("ALPHA_CEN", pupil, ROI)
    point = point_for(store)
    native_flux = 10 ** point[4]
    np.testing.assert_allclose(binder.source.raw_fluxes, component_photometry(point), rtol=1e-14)
    np.testing.assert_allclose(np.sum(binder.source.norm_weights, axis=1), 1, rtol=1e-14)
    assert abs(native_flux - 10366968.335123662) < 1e-6
    prefix = args.mode if args.mode == "targets" else f"{args.mode}_{pupil}"
    metadata = dict(revision=git("rev-parse", "HEAD"), argv=sys.argv, pupil=pupil, roi=ROI,
                    frame_s=FRAME_S, equivalent_frames=FRAMES_1800S, equivalent_s=FRAMES_1800S * FRAME_S,
                    alpha_incident_frame=native_flux, alpha_incident_equivalent=native_flux * FRAMES_1800S,
                    scale_as_per_pixel=point[6], field_width_as=ROI * point[6], preset=PRESET,
                    resolved_system=system, wfe_seed=WFE_SEED, alpha_point=point.tolist(), labels=LABELS,
                    parameter_scales=steps(point).tolist(), dimensions=DIMENSIONS, rank_rtol=RANK_RTOL,
                    device=str(jax.devices()[0]), jax=jax.__version__, float64=True,
                    dp_opd_abs_max_m=float(np.max(np.abs(binder.optics.dp.opd))),
                    alpha_component_photons=np.asarray(binder.source.raw_fluxes).tolist(),
                    wavelengths_nm=np.asarray(binder.source.wavelengths).tolist(),
                    alpha_normalized_sed_weights=np.asarray(binder.source.norm_weights).tolist())
    # Resolved config may contain Path or array values.
    metadata["resolved_system"] = json.loads(json.dumps(system, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    rows = []
    if args.mode == "targets":
        ref = json.loads((output.parent / "response_roi/manifest.json").read_text())
        assert (ref["pupil_npix"], ref["detector_npix"]) == (256, ROI)
        for target in TARGETS:
            path = output / f"target_{target}.json"
            if not path.exists():
                dump(path, target_case(output, target, point[4], ref))
            rows.append(json.loads(path.read_text()))
            print(target, rows[-1]["equal_A4_uas"], round(perf_counter()-start, 1), flush=True)
    else:
        render, jvp = renderers(system, binder)
        grid = GRID if args.mode == "sweep" else (0.4, 4.69, 16)
        for separation in grid:
            path = output / f"{prefix}_{separation:g}.json"
            if not path.exists():
                case = point.copy()
                case[[0, 3]] = separation, 90.
                img, jac = evaluate(render, jvp, case, True)
                independent = np.asarray(render(case, False))
                direction = steps(case) * np.linspace(-1., 1., len(LABELS))
                check = np.asarray(jvp(case, direction, False))
                errors = dict(image_additivity_error=relative_error(img[2], img[:2].sum(0)),
                              jacobian_additivity_error=relative_error(jac[2], jac[:2].sum(0)),
                              telescope_image_error=relative_error(img[2], independent),
                              telescope_direction_error=relative_error(
                                  (jac[2] @ (direction / steps(case))), check))
                assert max(errors.values()) < 1e-10
                ratios = [("alpha", point[5]), ("historical_ratio", RATIOS[2])]
                if separation in CONTRAST_GRID:
                    ratios += [("contrast", r) for r in RATIOS]
                results, matrices = [], {}
                for group, ratio in ratios:
                    row, fo, fi = sweep_case(case, img, jac, ratio, errors)
                    row.update(group=group, pupil=pupil)
                    results.append(row)
                    matrices[f"{group}_{ratio:.12g}_overlap"] = fo
                    matrices[f"{group}_{ratio:.12g}_isolated"] = fi
                np.savez(output / f"{prefix}_{separation:g}_fisher.npz", **matrices)
                dump(path, results)
            rows.extend(json.loads(path.read_text()))
            print(prefix, separation, rows[-1]["overlap_A4_sigma_uas"], round(perf_counter()-start, 1), flush=True)
    metadata.update(rows=rows, wall_s=perf_counter()-start)
    dump(output / f"{prefix}_manifest.json", metadata)


if __name__ == "__main__":
    main()
