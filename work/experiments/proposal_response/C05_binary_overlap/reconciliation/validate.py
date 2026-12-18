"""Validate the saved C05 dataset and write a quantitative findings summary."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run import (CONTRAST_GRID, DIMENSIONS, GRID, RATIOS, ROI, TARGETS, build_system_at,
                 component_photometry, evaluate, fisher, jax, marginal, point_for, renderers)


def load(path):
    return json.loads(path.read_text())


def verify_sweep(out, manifest_path):
    manifest = load(manifest_path)
    rows = pd.DataFrame(manifest["rows"])
    pupil = manifest["pupil"]
    grid = GRID if manifest_path.name.startswith("sweep") else (0.4, 4.69, 16)
    np.testing.assert_allclose(rows.separation_as.unique(), grid)
    assert manifest["roi"] == ROI
    assert np.isclose(manifest["field_width_as"], 47.31144961073628, rtol=1e-12)
    assert np.isclose(manifest["resolved_system"]["optics"]["pixel_pitch_m"], 4.6e-6)
    np.testing.assert_allclose(manifest["dp_opd_abs_max_m"], 2.75e-7, rtol=1e-6)
    assert manifest["equivalent_frames"] == 36_000 and manifest["frame_s"] == .05
    point = np.asarray(manifest["alpha_point"])
    np.testing.assert_allclose(point[[1, 2, 3]], [0., 0., 14.508], rtol=1e-12)
    np.testing.assert_allclose(manifest["alpha_component_photons"], component_photometry(point))
    np.testing.assert_allclose(np.sum(manifest["alpha_normalized_sed_weights"], axis=1), 1)
    for coefficients in (point[7:15], point[15:23]):
        np.testing.assert_allclose(np.linalg.norm(coefficients), .3, atol=1e-14)
    np.testing.assert_allclose(rows.pa_deg, 90.)
    np.testing.assert_allclose(rows.incident_A + rows.incident_B, manifest["alpha_incident_frame"], rtol=1e-14)
    np.testing.assert_allclose(rows.incident_A / rows.incident_B, rows.contrast_a_to_b, rtol=1e-14)
    np.testing.assert_allclose(rows[rows.group.eq("historical_ratio")].incident_B /
                               rows[rows.group.eq("historical_ratio")].incident_A, .3, rtol=1e-14)
    assert rows.captured_fraction.between(0, 1).all()
    errors = rows[["image_additivity_error", "jacobian_additivity_error", "telescope_image_error",
                   "telescope_direction_error"]].max()
    assert errors.max() < 1e-10
    for prefix in ("overlap", "isolated"):
        correlation = rows[f"{prefix}_A3_sep_scale_corr"]
        penalty = rows[f"{prefix}_scale_penalty_A3_over_A2"]
        np.testing.assert_allclose(penalty, 1 / np.sqrt(1 - correlation**2), rtol=1e-8)
    for sep, cases in rows.groupby("separation_as"):
        contrast = cases[cases.group.eq("contrast")]
        if sep in CONTRAST_GRID:
            np.testing.assert_allclose(contrast.contrast_a_to_b, RATIOS)
        path = out / f"{manifest_path.stem.removesuffix('_manifest')}_{sep:g}_fisher.npz"
        with np.load(path) as matrices:
            for row in cases.itertuples():
                key = f"{row.group}_{row.contrast_a_to_b:.12g}"
                overlap, isolated = (matrices[f"{key}_{name}"] for name in ("overlap", "isolated"))
                psd = np.linalg.eigvalsh(isolated - overlap)[0] / np.linalg.eigvalsh(isolated)[-1]
                assert psd >= -1e-12
                point[5] = row.contrast_a_to_b
                for mode in DIMENSIONS:
                    for name, matrix in (("overlap", overlap), ("isolated", isolated)):
                        expected = marginal(matrix, point)[mode]
                        actual = getattr(row, f"{name}_{mode}_sigma_uas")
                        if expected["sigma_uas"] is None:
                            assert pd.isna(actual)
                        else:
                            np.testing.assert_allclose(actual, expected["sigma_uas"], rtol=1e-8)
                    gamma = getattr(row, f"gamma_{mode}")
                    assert pd.isna(gamma) or gamma >= 1 - 1e-8
    return rows, dict(pupil=pupil, rows=len(rows), errors=errors.to_dict(),
                      min_difference_eigenvalue_scaled=float(rows.psd_min_relative.min()),
                      unresolved_blocks={col: int(rows[col].isna().sum()) for col in rows
                                         if col.endswith("_sigma_uas")})


def verify_targets(out, targets):
    assert tuple(targets.target) == TARGETS
    np.testing.assert_allclose(targets.native_captured_fraction, targets.equal_captured_fraction, rtol=1e-13)
    metadata = {}
    for row in targets.itertuples():
        system, store, binder = build_system_at(row.target, 256, ROI)
        point = point_for(store)
        np.testing.assert_allclose(point[[0, 3, 5]], [row.separation_as, row.pa_deg, row.contrast_a_to_b])
        np.testing.assert_allclose(binder.source.raw_fluxes, component_photometry(point), rtol=1e-14)
        np.testing.assert_allclose(np.sum(binder.source.norm_weights, axis=1), 1, rtol=1e-14)
        np.testing.assert_allclose(10 ** point[4], row.native_incident, rtol=1e-14)
        metadata[row.target] = dict(native_point=point.tolist(),
                                    wavelengths_nm=np.asarray(binder.source.wavelengths).tolist(),
                                    normalized_sed_weights=np.asarray(binder.source.norm_weights).tolist(),
                                    incident_components_native=component_photometry(point).tolist(),
                                    incident_components_equal=(component_photometry(point) *
                                                               row.equal_incident / row.native_incident).tolist())
        with np.load(out / f"target_{row.target}_fisher.npz") as data:
            np.testing.assert_allclose(data["equal"], data["native"] * row.equal_incident /
                                       row.native_incident, rtol=0, atol=np.max(data["equal"]) * 1e-11)
    return metadata



def verify_exact_contrast(out):
    path = out / "exact_contrast_validation.json"
    result = load(path) if path.exists() else {}
    if "isolated_sigma_relative_error" not in result:
        system, store, binder = build_system_at("ALPHA_CEN", 256, ROI)
        point = point_for(store)
        point[[0, 3, 5]] = 4.69, 90., 1 / .3
        render, jvp = renderers(system, binder)
        image, jac = evaluate(render, jvp, point, True)
        direct = dict(overlap=fisher(image[2], jac[2]),
                      isolated=fisher(image[0], jac[0]) + fisher(image[1], jac[1]))
        result = dict(pupil=256, separation_as=point[0], pa_deg=point[3], f_b_over_f_a=1 / point[5])
        with np.load(out / "check_256_4.69_fisher.npz") as data:
            for name, matrix in direct.items():
                reference = data[f"historical_ratio_{point[5]:.12g}_{name}"]
                result[f"{name}_max_relative_error"] = float(np.max(np.abs(reference - matrix)) /
                                                              np.max(np.abs(matrix)))
                direct_sigma, reweighted_sigma = (marginal(f, point) for f in (matrix, reference))
                result[f"{name}_sigma_relative_error"] = {
                    mode: abs(reweighted_sigma[mode]["sigma_uas"] / direct_sigma[mode]["sigma_uas"] - 1)
                    for mode in DIMENSIONS
                }
        path.write_text(json.dumps(result, indent=2) + "\n")
    for name in ("overlap", "isolated"):
        assert result[f"{name}_max_relative_error"] < 1e-8
        assert max(result[f"{name}_sigma_relative_error"].values()) < 2e-6
    return result


def findings(out, rows, targets, verification):
    alpha = rows[rows.group.eq("alpha")].set_index("separation_as")
    near, wide = alpha.loc[4.69], alpha.loc[16.]
    historical = pd.read_csv(out / "historical_comparison.csv")
    target = targets.set_index("target")
    contrasts = rows[rows.group.eq("contrast")].set_index(["separation_as", "contrast_a_to_b"])
    max_scale_error = verification["target_max_absolute_sigma_scaling_uas"]
    alpha_target = target.loc["ALPHA_CEN"]
    close_native = [target.loc[t, "archived_median_abs_final_sep_err_uas"]
                    for t in ("XI_BOO", "36_OPH", "ALPHA_CEN")] if "archived_median_abs_final_sep_err_uas" in target else None
    archived = ""
    if close_native:
        archived = (f"In the archived 300 s synthetic campaign, ten endpoint draws per target gave median "
                    f"absolute errors of {close_native[0]:.2f}, {close_native[1]:.2f}, and "
                    f"{close_native[2]:.2f} µas for Xi Boo, 36 Oph, and Alpha Cen. The campaign uses "
                    f"a different WFE and temporal model with truth-conditioned registration in the prescription. "
                    f"The archive columns retain the realized duration and endpoint statistics for all seven targets.")

    close = alpha.loc[0.4]
    boundary = alpha.loc[12.7]
    refinement = pd.read_csv(out / "pupil_checks.csv")
    matched_alpha = refinement[refinement.group.eq("alpha")].set_index("separation_as")
    pupil_ratios = (matched_alpha.overlap_A4_sigma_uas_principal /
                    matched_alpha.overlap_A4_sigma_uas_256)
    table = "\n".join(
        f"| {r.target.replace('_', ' ')} | {r.separation_as:.3f} | {r.native_incident:,.0f} | "
        f"{r.native_captured_fraction:.1%} | {r.native_A4_uas:.3f} | "
        f"{r.equal_A4_uas:.3f} | {r.equal_A4_relative_alpha:.3f} |"
        for r in targets.itertuples()
    )
    history_table = "\n".join(
        f"| {r.separation_as:.3f} | {r.penalty:.3f} | {r.model_separation_as:g} | "
        f"{r.gamma_A1:.3f} | {r.gamma_A2:.3f} | {r.gamma_A3:.3f} | {r.gamma_A4:.3f} |"
        for r in historical.itertuples()
    )
    near_penalties = [near[f"gamma_{m}"] for m in DIMENSIONS]
    lines = f"""# C05 numerical findings

All uncertainties are likelihood-only photon-noise forecasts for 30 min equivalent static exposure. The controlled sequence uses {int(near.pupil)} pupil samples, with PA 90° and fixed Alpha Cen in-band flux, SEDs and native contrast. The science-target sequence uses 256 samples. Both use the 384 × 384 detector ROI.

## Recommended quantitative claims

- At 4.69″, preserving the geometry and the shared instrument state, the loss of photon labels increases separation σ by factors of {near_penalties[0]:.3f}, {near_penalties[1]:.3f}, {near_penalties[2]:.3f}, and {near_penalties[3]:.3f} for A1–A4. At 16″ the corresponding A4 factor is {wide.gamma_A4:.3f}. The wide images retain finite intrinsic overlap loss.
- Adding plate scale raises overlapping-image σ by {near.overlap_scale_penalty_A3_over_A2:.3f}× at 4.69″ and {wide.overlap_scale_penalty_A3_over_A2:.3f}× at 16″. The overlapping A3 separation–scale correlation rises from {near.overlap_A3_sep_scale_corr:+.3f} to {wide.overlap_A3_sep_scale_corr:+.3f}. A4 σ is {near.overlap_A4_sigma_uas:.3f} µas at 4.69″ and {wide.overlap_A4_sigma_uas:.3f} µas at 16″. Even with ideal photon labels, A4 σ rises from {near.isolated_A4_sigma_uas:.3f} to {wide.isolated_A4_sigma_uas:.3f} µas across those geometries. This explains how the closer binary can have smaller total uncertainty while incurring a larger intrinsic overlap penalty. The earlier 256-pixel shot-plus-read study found 1.48 and 2.83 µas at the same two separations, with the same ordering under its different sampling and noise model.
- At 4.69″, changing A:B contrast from 1 to 7.02 at fixed incident flux changes A4 σ from {contrasts.loc[(4.69, 1.), 'overlap_A4_sigma_uas']:.3f} to {contrasts.loc[(4.69, 7.02), 'overlap_A4_sigma_uas']:.3f} µas. The A4 overlap factor changes from {contrasts.loc[(4.69, 1.), 'gamma_A4']:.3f} to {contrasts.loc[(4.69, 7.02), 'gamma_A4']:.3f}. In A1 at the same separation, σ changes from {contrasts.loc[(4.69, 1.), 'overlap_A1_sigma_uas']:.3f} to {contrasts.loc[(4.69, 7.02), 'overlap_A1_sigma_uas']:.3f} µas because a fixed midpoint gives the brighter star a direct constraint on separation. The full contrast table separates the change in the isolated reference from the change in Γ.
- At native flux, Xi Boo and 36 Oph have A4 forecasts of {target.loc['XI_BOO','native_A4_uas']:.2f} and {target.loc['36_OPH','native_A4_uas']:.2f} µas. At Alpha Cen incident flux they reach {target.loc['XI_BOO','equal_A4_uas']:.2f} and {target.loc['36_OPH','equal_A4_uas']:.2f} µas, with geometry, contrast and SED preserved. Exact Poisson square-root scaling agrees with the direct equal-flux forecast to within {max_scale_error:.2e} µas across all seven targets and four fit sets.

## Historical Monte Carlo at F_B/F_A = 0.3

| Digitized separation (″) | Approx. historical Γ | Fisher grid (″) | A1 Γ | A2 Γ | A3 Γ | A4 Γ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{history_table}

The historical curve declines from about {historical.penalty.iloc[0]:.2f} at 0.4″ to about unity beyond 10″. At the closest point the new A1 and A2 forecasts give Γ of {historical.gamma_A1.iloc[0]:.2f} and {historical.gamma_A2.iloc[0]:.2f}, respectively. Close to 2″ the A2 value of {historical.gamma_A2.iloc[1]:.2f} is near the historical {historical.penalty.iloc[1]:.2f}. At 12.3″ the A1/A2 values approach unity while A4 retains a penalty of {historical.gamma_A4.iloc[-1]:.2f}. The signed differences at specific separations can reflect field, detector orientation, joint fit and isolated-reference details. The historical fit configuration and trial statistics are unavailable.

## Seven science targets

| Target | Separation (″) | Native incident / 50 ms | Captured fraction | Native A4 (µas) | Equal-flux A4 (µas) | Equal-flux A4 / Alpha Cen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

The captured fraction is the same at both fluxes to floating-point precision. At its nominal registry PA of {alpha_target.pa_deg:.3f}°, Alpha Cen captures {alpha_target.native_captured:,.0f} e⁻ per frame. The comprehensive CSV gives both counts, PA, contrast, A1–A4, both Alpha Cen normalizations and direct versus photon-scaled differences.

{archived}

## Numerical validation

The controlled incident budget is {near.incident_A + near.incident_B:,.3f} photons per frame. At 4.69″ the detector captures {near.captured_A + near.captured_B:,.0f} e⁻ per frame, versus {wide.captured_A + wide.captured_B:,.0f} e⁻ at 16″. The A4 scaled condition number at 0.4″ is {close.overlap_A4_condition:.2e} with rank {int(close.overlap_A4_rank)}/23. Its identifiable σ is a local result for a poorly conditioned joint fit. At 12.7″, A4 Γ is {boundary.gamma_A4:.3f} and the total A4 uncertainty is {boundary.overlap_A4_sigma_uas:.3f} µas.

Refining the pupil grid from 256 to 512 at the same ROI changes overlapping A4 σ by {pupil_ratios.loc[0.4]-1:+.1%}, {pupil_ratios.loc[4.69]-1:+.1%}, and {pupil_ratios.loc[16.]-1:+.1%} at 0.4″, 4.69″, and 16″ respectively. These are refinement checks at selected geometries. See the validation JSON for image and Jacobian additivity, independent telescope agreement, scaled PSD and rank diagnostics, and exact photon scaling. Important limitations include finite field, numerical PSF sampling and the difference between a static Fisher forecast and a mission trajectory.
"""
    (out / "findings.md").write_text(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("Results/binary_overlap_study/reconciliation"))
    args = parser.parse_args()
    out = args.output
    jax.config.update("jax_enable_x64", True)
    index = load(out / "manifest.json")
    sweep, validation = verify_sweep(out, out / index["sweep"])
    _, checks = verify_sweep(out, out / index["pupil_check"])
    targets = pd.read_csv(out / "science_targets.csv")
    metadata = verify_targets(out, targets)
    sigma_error = targets.filter(regex="^scaled_minus_equal_").abs().max().max()
    assert sigma_error < 1e-6
    verification = dict(sweep=validation, pupil_check=checks, targets=len(targets),
                        target_max_absolute_sigma_scaling_uas=float(sigma_error),
                        target_max_relative_fisher_scaling=float(targets.fisher_scaling_error.max()),
                        target_photometry=metadata, exact_contrast_direct=verify_exact_contrast(out),
                        historical_source_png_sha256=sha256((out / "historical_source.png").read_bytes()).hexdigest())
    (out / "validation.json").write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n")
    findings(out, sweep, targets, verification)
    print(f"Validated {len(sweep)} principal rows, {checks['rows']} pupil-check rows and {len(targets)} targets.")


if __name__ == "__main__":
    main()
