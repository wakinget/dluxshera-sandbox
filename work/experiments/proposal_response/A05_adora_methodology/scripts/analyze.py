"""Analyze saved Jacobians in scaled coordinates without importing the optics stack."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

DIMENSIONS = {"A1": 1, "A2": 6, "A3": 7, "A4": 23}
RANK_RTOL = 1e-10
FRAMES = 36000
DISPLAY_ORDER = [0, 3, 1, 2, *range(4, 23)]
SHORT = ["Separation", "X reg.", "Y reg.", "PA", "Log flux", "Contrast", "Plate scale",
         *[f"M{mirror} Z{noll}" for mirror in (1, 2) for noll in range(4, 12)]]
UNITS = ["arcsec", "arcsec", "arcsec", "deg", "dex", "ratio", "arcsec/pix", *(["nm OPD"] * 16)]
GROUPS = ["Astrophysics", "Registration", "Registration", "Astrophysics", "Photometry",
          "Photometry", "Geometry", *(["M1 WFE"] * 8), *(["M2 WFE"] * 8)]
ZERNIKE = ["Defocus", "Astig X", "Astig Y", "Coma X", "Coma Y", "Trefoil X", "Trefoil Y", "Spherical"]
PRIOR_DIAGONAL = np.array([1., 0., 0., 0., *([1.] * 19)])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def normalized(matrix):
    diagonal = np.diag(matrix)
    norms = np.sqrt(np.maximum(diagonal, 0))
    denominator = np.outer(norms, norms)
    return np.divide(matrix, denominator, out=np.full_like(matrix, np.nan), where=denominator > 0)


def decompose(matrix, rtol=RANK_RTOL):
    eigenvalues, vectors = np.linalg.eigh(matrix)
    keep = eigenvalues > rtol * max(eigenvalues[-1], 0)
    # Keep mode signs reproducible up to rotations within an eigenspace.
    dominant = np.argmax(np.abs(vectors), axis=0)
    vectors *= np.sign(vectors[dominant, np.arange(len(dominant))])
    covariance = (vectors / eigenvalues) @ vectors.T if keep.all() else None
    return eigenvalues, vectors, keep, covariance


def residualize(column, nuisance):
    """Remove the identifiable nuisance image subspace with the same rank criterion."""
    coefficients = np.linalg.lstsq(nuisance, column, rcond=np.sqrt(RANK_RTOL))[0]
    return column - nuisance @ coefficients


def summarize_case(data, name, output):
    scales = data["scales"]
    scaled_weighted = data["jacobian_weighted"] * scales
    design = scaled_weighted.reshape(-1, len(scales))
    fisher = design.T @ design
    coupling = normalized(fisher)
    prior = np.diag(PRIOR_DIAGONAL)
    values, vectors, keep, covariance = decompose(fisher)
    cond = np.divide(scales, np.sqrt(np.diag(fisher)), out=np.full_like(scales, np.inf),
                     where=np.diag(fisher) > 0)
    rows, parameter_rows = [], []
    arrays = dict(labels=data["labels"], scales=scales, units=UNITS,
                  fisher_scaled=fisher, fisher_physical=fisher / np.outer(scales, scales),
                  coupling=coupling, prior_precision_scaled=prior,
                  prior_precision_physical=prior / np.outer(scales, scales),
                  eigenvalues_scaled=values, eigenvectors_scaled=vectors, retained=keep)
    if covariance is not None:
        arrays.update(covariance_scaled=covariance, covariance_physical=covariance * np.outer(scales, scales),
                      correlation=normalized(covariance),
                      separation_variance_fraction_by_mode=vectors[0]**2 / (values * covariance[0, 0]))
    scale_ppm = 1e6 / data["truth"][6]
    for active_set, n in DIMENSIONS.items():
        eig, vec, retained, cov = decompose(fisher[:n, :n])
        post_precision = FRAMES * fisher[:n, :n] + prior[:n, :n]
        _, _, _, post = decompose(post_precision)
        _, _, _, post_frame = decompose(fisher[:n, :n] + prior[:n, :n])
        null_proj = float(np.linalg.norm(vec[0, ~retained]))
        row = dict(pupil=name, active_set=active_set, size=n, rank=int(retained.sum()),
                   separation_identifiable=bool(retained.all() or null_proj < 1e-8),
                   separation_projection_into_excluded_modes=null_proj,
                   condition_number=float(eig[-1] / eig[0]) if retained.all() else None,
                   sep_cond_frame_uas=cond[0] * 1e6, sep_cond_static_1800s_uas=cond[0] * 1e6 / np.sqrt(FRAMES),
                   sep_marg_frame_uas=scales[0] * 1e6 * np.sqrt(cov[0, 0]) if cov is not None else None,
                   sep_marg_static_1800s_uas=scales[0] * 1e6 * np.sqrt(cov[0, 0] / FRAMES) if cov is not None else None,
                   sep_prior_frame_uas=scales[0] * 1e6 * np.sqrt(post_frame[0, 0]) if post_frame is not None else None,
                   sep_prior_static_1800s_uas=scales[0] * 1e6 * np.sqrt(post[0, 0]) if post is not None else None,
                   scale_cond_frame_ppm=cond[6] * scale_ppm if n >= 7 else None,
                   scale_cond_static_1800s_ppm=cond[6] * scale_ppm / np.sqrt(FRAMES) if n >= 7 else None,
                   scale_marg_frame_ppm=scales[6] * scale_ppm * np.sqrt(cov[6, 6]) if n >= 7 and cov is not None else None,
                   scale_marg_static_1800s_ppm=scales[6] * scale_ppm * np.sqrt(cov[6, 6] / FRAMES) if n >= 7 and cov is not None else None,
                   scale_prior_static_1800s_ppm=scales[6] * scale_ppm * np.sqrt(post[6, 6]) if n >= 7 and post is not None else None,
                   sep_scale_coupling=coupling[0, 6] if n >= 7 else None,
                   sep_scale_marg_corr=normalized(cov)[0, 6] if n >= 7 and cov is not None else None,
                   sep_scale_prior_corr=normalized(post)[0, 6] if n >= 7 and post is not None else None)
        rows.append(row)
        arrays[f"{active_set}_eigenvalues_scaled"] = eig
        arrays[f"{active_set}_prior_posterior_precision_scaled_1800s"] = post_precision
        if post is not None:
            arrays[f"{active_set}_prior_covariance_scaled_1800s"] = post
            arrays[f"{active_set}_prior_covariance_physical_1800s"] = post * np.outer(scales[:n], scales[:n])
            arrays[f"{active_set}_prior_correlation_1800s"] = normalized(post)
        if active_set == "A4":
            for i, label in enumerate(data["labels"]):
                parameter_rows.append(dict(pupil=name, label=str(label), unit=UNITS[i],
                                           conditional_sigma_frame=cond[i],
                                           marginalized_sigma_frame=scales[i] * np.sqrt(cov[i, i]) if cov is not None else None,
                                           marginalized_sigma_static_1800s=scales[i] * np.sqrt(cov[i, i] / FRAMES) if cov is not None else None,
                                           prior_sigma_static_1800s=scales[i] * np.sqrt(post[i, i]) if post is not None else None))
    xx, yy = np.meshgrid(data["x_as"], data["y_as"])
    radii = np.minimum.reduce([np.hypot(xx - x, yy - y) for x, y in data["positions_as"]])
    regions = []
    for i, label in enumerate(data["labels"]):
        unique = residualize(design[:, i], np.delete(design, i, axis=1)).reshape(xx.shape)
        if i in (0, 6):
            arrays[f"marginalized_{'separation' if i == 0 else 'plate_scale'}_image_scaled"] = unique
        for kind, image in (("conditional", scaled_weighted[..., i]), ("A4_residualized", unique)):
            power = image**2
            norm = power.sum()
            regions.append(dict(pupil=name, label=str(label), kind=kind,
                                squared_weighted_norm=norm,
                                fraction_inside_0p6as=power[radii <= 0.6].sum() / norm if norm > 0 else None,
                                fraction_outside_2as=power[radii > 2].sum() / norm if norm > 0 else None))
    # Omitted plate scale bias for a true scale error while fitting all other A4 columns.
    nuisance = [i for i in range(1, len(scales)) if i != 6]
    sep = residualize(design[:, 0], design[:, nuisance])
    slope = float(sep @ design[:, 6] / (sep @ sep) * scales[0] / scales[6] * data["truth"][6])
    arrays["fixed_scale_bias_uas_per_ppm"] = np.array(slope)
    np.savez_compressed(output / f"{name}.npz", **arrays)
    return rows, parameter_rows, regions


def inventory(data):
    observables = ["Opposed radial shifts of both diffraction patterns",
                   "Common horizontal translation of both patterns",
                   "Common vertical translation of both patterns",
                   "Opposed transverse shifts of both stellar patterns",
                   "Brightens or dims both stars together",
                   "Reallocates light between both stars at fixed total",
                   "Dilates or contracts the entire angular image in pixel coordinates"]
    degeneracies = ["Plate scale; Y registration", "PA; odd WFE", "Separation; odd WFE",
                    "Transverse registration; frame roll", "Contrast under cropping or unequal weighting",
                    "Flux; overlapping wings", "Separation; PSF shape and WFE"]
    rows = []
    for i in DISPLAY_ORDER:
        wfe = i >= 7
        interpretation = ZERNIKE[(i - 7) % 8] if wfe else SHORT[i]
        rows.append(dict(
            label=str(data["labels"][i]), short_name=SHORT[i], category=GROUPS[i], unit=UNITS[i],
            interpretation=interpretation, reference_value=data["truth"][i], scale=data["scales"][i],
            image_observable=(f"{interpretation} redistributes core and order intensities via mirror-plane OPD"
                              if wfe else observables[i]),
            static_baseline="fitted; shared over static repetitions",
            observation_role=("frame-local registration" if i in (1, 2, 3) else "shared slow state"),
            historical_calibration_prior=("campaign prior width uses this scale; no flight prior verified"
                                          if PRIOR_DIAGONAL[i] else "none in A05"),
            degeneracies=("Corresponding M1/M2 mode; other shape modes" if wfe else degeneracies[i]),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A05 results root with jacobians/")
    args = parser.parse_args()
    started = perf_counter()
    output = args.output
    fisher_root = output / "fisher"
    fisher_root.mkdir(exist_ok=True)
    rows, params, regions = [], [], []
    for pupil in ("dp", "no_dp"):
        with np.load(output / f"jacobians/{pupil}/image_jacobian.npz") as data:
            if pupil == "dp":
                write_csv(output / "parameter_inventory.csv", inventory(data))
            this, par, reg = summarize_case(data, pupil, fisher_root)
            rows.extend(this)
            params.extend(par)
            regions.extend(reg)
    write_csv(fisher_root / "nested_uncertainties.csv", rows)
    write_csv(fisher_root / "parameter_uncertainties.csv", params)
    write_csv(fisher_root / "regional_information.csv", regions)
    write_json(fisher_root / "manifest.json", {
        "rank_relative_eigenvalue_cutoff": RANK_RTOL, "static_frames": FRAMES,
        "variance": "max(model electrons + read noise variance, 0.5 e^2)",
        "prior": "Independent widths equal study scales for historical shared state; no X/Y/PA prior.",
        "prior_reference": "examples/recipes/full_fidelity_algorithm_campaign_template/target_registry_no_ke_hardloworder/ff_targetreg_no_ke_hardlo_ALPHA_CEN_n10_w10x30_v1.yaml",
        "command_argv": [sys.executable, *sys.argv], "wall_s": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
