"""Read and verify saved likelihood products without loading the optical model."""

import json

import numpy as np
import pandas as pd

from style import RESULTS

A05 = RESULTS / "proposal_response/A05_adora_methodology"
C01 = RESULTS / "proposal_response/C01_instrument_performance"
C05 = RESULTS / "binary_overlap_study"
PUPIL = A05 / "pupil_sampling"
RETRIEVAL = A05 / "retrieval"
DETECTOR = C01 / "detector_sensitivity/ensemble"
FRAMES = 36000
SHORT = ["Sep.", "X", "Y", "PA", "Log flux", "A:B", "Scale"]
LABELS = SHORT + [f"{mirror} Z{n}" for mirror in ("M1", "M2") for n in range(4, 12)]


def read_json(path):
    return json.loads(path.read_text())


def native_observability(output):
    """Load the verified 2048-sample figure inputs without rebuilding comparisons."""
    with np.load(PUPIL / "native_fisher/npix_2048/dp/image_jacobian.npz") as archive:
        dp = {name: archive[name] for name in ("model", "jacobian_raw", "x_as", "y_as", "labels")}
    with np.load(output / "A05_2048_dp_likelihood.npz") as archive:
        np.testing.assert_array_equal(archive["labels"], dp["labels"])
        dp.update(sigma=archive["sigma"], correlation=archive["correlation"])
    with np.load(output / "A05_2048_no_dp_likelihood.npz") as archive:
        np.testing.assert_array_equal(archive["labels"], dp["labels"])
        neutral = {"sigma": archive["sigma"]}
    return dp, neutral


def retrieval_histories():
    paths = [path for run in ("noisy_pilot", "noisy_expansion")
             for path in sorted((C05 / run / "case_000").glob("trial_*/retrieval.npz"))]
    curves = []
    for path in paths:
        with np.load(path) as trial:
            assert np.isclose(trial["truth"][0], 4.69)
            curves.append(trial["separation_error_uas"])
    curves = np.stack(curves)
    assert curves.shape[0] == 10
    return paths, curves


def pupil_results():
    """Return the matched images and full Fisher products for complete samplings."""
    rows, products = [], {}
    for npix in (256, 512, 1024, 2048):
        folder = PUPIL / ("native_fisher" if npix == 2048 else "fisher")
        manifest = folder / "manifest_fisher.json"
        if not manifest.exists():
            continue
        metadata = read_json(manifest)
        for pupil in ("dp", "no_dp"):
            key = f"npix_{npix}/{pupil}"
            with np.load(folder / key / "image_jacobian.npz") as archive:
                image = dict(archive)
            assert image["model"].shape == (256, 256)
            assert np.isfinite(image["model"]).all() and np.all(image["variance"] > 0)
            scales = image["scales"]
            white = image["jacobian_weighted"].reshape(-1, 23) * scales
            fisher = white.T @ white
            case = metadata["cases"][key]
            assert case["public_fisher_a1_relative_error"] < 1e-10
            np.testing.assert_allclose(image["model"].sum(), case["captured_detector_e"], rtol=1e-12)
            if npix == 2048:
                with np.load(PUPIL / "forward" / key / "forward.npz") as forward:
                    np.testing.assert_allclose(image["model"], forward["model"], rtol=1e-7, atol=1e-7)
            for name, dim in zip(("A1", "A2", "A3", "A4"), (1, 6, 7, 23)):
                sub = fisher[:dim, :dim]
                eigenvalues, vectors = np.linalg.eigh(sub)
                assert eigenvalues[0] / eigenvalues[-1] > 1e-10
                scaled_cov = np.linalg.solve(sub, np.eye(dim))
                np.testing.assert_allclose(scaled_cov, (vectors / eigenvalues) @ vectors.T,
                                           rtol=3e-6, atol=1e-8 * np.max(abs(scaled_cov)))
                physical_cov = scaled_cov * np.outer(scales[:dim], scales[:dim]) / FRAMES
                sigma = np.sqrt(physical_cov.diagonal())
                corr = physical_cov / np.outer(sigma, sigma)
                rows.append(dict(pupil_npix=npix, pupil=pupil, active_set=name, rank=dim,
                                 sigma_sep_uas=sigma[0] * 1e6,
                                 sigma_scale_ppm=sigma[6] / image["truth"][6] * 1e6 if dim >= 7 else np.nan,
                                 condition=eigenvalues[-1] / eigenvalues[0],
                                 fisher_defocus_cosine=sub[7, 15] / np.sqrt(sub[7, 7] * sub[15, 15])
                                 if dim == 23 else np.nan,
                                 defocus_correlation=corr[7, 15] if dim == 23 else np.nan,
                                 sep_scale_correlation=corr[0, 6] if dim >= 7 else np.nan,
                                 captured_e=case["captured_detector_e"],
                                 incident_photons=case["incident_photons"],
                                 case_wall_s=case["case_wall_s"]))
                if dim == 23:
                    singular_values = np.linalg.svd(white, compute_uv=False)
                    np.testing.assert_allclose(eigenvalues, singular_values[::-1]**2, rtol=2e-6)
                    products[npix, pupil] = dict(image, covariance=physical_cov, fisher_scaled=fisher,
                                                  sigma=sigma, correlation=corr, eigenvalues=eigenvalues)
        dp, neutral = (products[npix, pupil] for pupil in ("dp", "no_dp"))
        for name in ("labels", "truth", "x_as", "y_as", "scales"):
            np.testing.assert_array_equal(dp[name], neutral[name])
    table = pd.DataFrame(rows)
    for active, group in table.groupby("active_set"):
        values = group.pivot(index="pupil_npix", columns="pupil", values="sigma_sep_uas")
        assert ((values.dp > values.no_dp) == (active in ("A1", "A2"))).all()
    return table, products


def save_pupil_comparison(output, table, products):
    table.to_csv(output / "A05_sampling_summary.csv", index=False)
    rows = []
    central = []
    units = pd.read_csv(A05 / "parameter_inventory.csv").set_index("label").unit
    highest = table.pupil_npix.max()
    for (npix, pupil), data in products.items():
        if pupil == "dp":
            neutral = products[npix, "no_dp"]
            for label, dp_sigma, neutral_sigma in zip(data["labels"], data["sigma"], neutral["sigma"]):
                rows.append((npix, label, units[label], dp_sigma, neutral_sigma, neutral_sigma / dp_sigma))
        np.savez_compressed(output / f"A05_{npix}_{pupil}_likelihood.npz",
                            **{k: data[k] for k in ("covariance", "fisher_scaled", "correlation",
                                                   "eigenvalues", "sigma", "labels", "scales", "truth")})
        ref = products[highest, pupil]["model"]
        img = data["model"]
        # Central 24 arcsec square also omits the outer detector border.
        crop = np.abs(data["x_as"]) <= 12
        region = np.ix_(crop, crop)
        paired = products[npix, "no_dp" if pupil == "dp" else "dp"]["model"]
        central.append((npix, pupil, highest, np.linalg.norm(img-ref)/np.linalg.norm(ref),
                        np.linalg.norm((img-ref)[region])/np.linalg.norm(ref[region]),
                        img[region].sum(), img.sum(),
                        np.linalg.norm((img-paired)[region])/np.linalg.norm(paired[region])))
    pd.DataFrame(rows, columns=["pupil_npix", "parameter", "unit", "sigma_dp", "sigma_no_dp",
                                "gain_no_dp_over_dp"]).to_csv(output / "A05_parameter_ratios.csv", index=False)
    pd.DataFrame(central, columns=["pupil_npix", "pupil", "reference_npix", "full_relative_l2",
                                  "central_relative_l2", "central_e", "captured_e", "central_l2_relative_to_other_pupil"]
                 ).to_csv(output / "A05_psf_comparison.csv", index=False)


def sigma_a4(case, controlled=False):
    fit = case["information"] if controlled else case["information"]["1800s"]
    assert fit["A4"]["rank"] == 23
    return fit["A4"]["repeated_marginal_sigma_uas"]


def comparison_tables():
    equal = read_json(C05 / "equal_flux/manifest.json")
    sweep = read_json(C05 / "separation_contrast/manifest.json")
    flux = equal["alpha_cen_incident_total_photons"]
    for name, case in equal["cases"].items():
        a, b = case["incident_component_photons"]
        assert np.isclose(a / b, case["contrast_a_to_b"])
        if name.endswith("/equal_flux"):
            assert np.isclose(a + b, flux, rtol=1e-12)
    assert all(np.isclose(case["incident_total_photons"], flux, rtol=1e-12)
               and case["pa_deg"] == sweep["pa_deg"] for case in sweep["cases"].values())
    for run in ("response_pupil", "response_roi"):
        path = C05 / run / "manifest.json"
        if not path.exists():
            continue
        check = read_json(path)
        rows = []
        assert np.isclose(check["detector_scale_as_per_pixel"], .1232069, rtol=1e-6)
        for name, case in check["cases"].items():
            controlled = name.startswith("sep_")
            old = (sweep if controlled else equal)["cases"][name]
            rows.append(dict(case=name, pupil_npix=check["pupil_npix"], roi=check["detector_npix"],
                             separation_as=case["separation_as"], pa_deg=case["pa_deg"],
                             contrast_a_to_b=case["contrast_a_to_b"],
                             incident_photons_per_frame=case["incident_total_photons"],
                             baseline_sigma_uas=sigma_a4(old, controlled),
                             check_sigma_uas=sigma_a4(case), baseline_capture=old["captured_fraction"],
                             check_capture=case["captured_fraction"], edge_fraction=case["outer_five_pixel_fraction"],
                             wall_s=case["wall_s"]))
        table = pd.DataFrame(rows)
        table["check_over_baseline_sigma"] = table.check_sigma_uas / table.baseline_sigma_uas
        reference = table.set_index("case").loc["ALPHA_CEN/equal_flux"]
        for configuration in ("baseline", "check"):
            table[f"{configuration}_sigma_over_alpha"] = np.where(
                table.case.str.endswith("/equal_flux"),
                table[f"{configuration}_sigma_uas"] / reference[f"{configuration}_sigma_uas"], np.nan)
        if run == "response_pupil":
            controlled = table.case.str.startswith("sep_")
            for configuration in ("baseline", "check"):
                metric = f"{configuration}_sigma_uas"
                wide = table.loc[controlled & table.separation_as.eq(16)].set_index("contrast_a_to_b")[metric]
                subset = table.loc[controlled]
                table.loc[controlled, f"{configuration}_sigma_over_16as"] = (
                    subset[metric] / subset.contrast_a_to_b.map(wide))
        yield run, table


def field_coverage():
    """Measure 61 Cyg peak-to-peak separation and edge clearance in both fields."""
    records = []
    scale = .1232069
    for folder in ("equal_flux", "response_roi"):
        for state in ("native", "equal_flux"):
            path = C05 / folder / "61_CYG" / state / "image.npz"
            if not path.exists():
                continue
            with np.load(path) as archive:
                img = archive["model"]
            bright = np.unravel_index(img.argmax(), img.shape)
            y, x = np.indices(img.shape)
            outside_bright = (y-bright[0])**2 + (x-bright[1])**2 > (20/scale)**2
            faint = np.unravel_index(np.where(outside_bright, img, -1).argmax(), img.shape)
            peaks = np.array([bright, faint])
            clearance = np.minimum(peaks+.5, np.asarray(img.shape)-peaks-.5).min(axis=1) * scale
            measured = np.linalg.norm(peaks[0]-peaks[1])*scale
            if folder == "response_roi":
                assert abs(measured-32.185) < 2*scale
                assert min(clearance) > 7
            records.append(dict(roi=img.shape[0], state=state, field_width_as=img.shape[0]*scale,
                                peak_separation_as=measured, bright_edge_as=clearance[0],
                                faint_edge_as=clearance[1]))
    return pd.DataFrame(records)
