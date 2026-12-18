"""Evidence register joins and cross-checks for the consolidated notebook."""

from IPython.display import Image, Markdown, display
import numpy as np
import pandas as pd

from load_artifacts import ArtifactError

JACOBIAN_FIELDS = ("model", "variance", "jacobian_raw", "jacobian_weighted",
                   "scales", "labels", "x_as", "y_as", "truth")
FISHER_FIELDS = ("labels", "units", "scales", "fisher_scaled", "fisher_physical", "coupling",
                 "prior_precision_scaled", "retained", "eigenvalues_scaled", "eigenvectors_scaled",
                 "A4_prior_posterior_precision_scaled_1800s")
CLASSES = {
    1: "Analytical prediction", 2: "Expected Fisher information",
    3: "Numerical sensitivity analysis", 4: "Individual synthetic retrieval demonstration",
    5: "Replicated numerical retrieval", 6: "Experimental component characterization",
    7: "End-to-end physical validation", 8: "Engineering assumption",
    9: "Planned development or verification", 10: "Unverified or unresolved claim",
}
C01_CLASSES = {1: 1, 2: 3, 3: 5, 4: 6, 5: 7, 6: 8, 7: 10}


def available(review, group):
    return any(name == group and not file.endswith("review_manifest.json") for name, file in review.paths)


def investigation_status(review):
    return pd.DataFrame([
        ("A05", "Baseline and final checks available" if available(review, "a05_checks") else "Awaiting baseline/check files",
         "Matched DP control, derivatives and eigenspectra", "Native pupil fidelity and joint spectral/scale validation", "03–08"),
        ("C01", "Audit and same-stack detector snapshot available" if available(review, "c01_detector") else "Detector follow-up pending",
         "Archive, calibration sensitivity and arithmetic audit", "Original budget, flight residual statistics and cadence", "10–13"),
        ("C02", "Initial evidence audit", "Synthetic retrieval and component metrology",
         "Independent representative images, verification milestones and cost basis", "15"),
        ("C05", "Archive and static geometry/noise comparisons", "Seven targets, PA grid and noisy trials",
         "Equal-flux and contrast sweeps, flight geometry and target requirements", "09"),
        ("A07", "Optional", "Spectrophotometric calibration rationale", "Sensitivity to activity and photocenter shifts", "14"),
        ("A06", "Deprioritized", "", "", "00"),
        ("B02", "Project management lead", "", "", "00"),
    ], columns=["weakness", "status", "principal evidence", "open gap", "section"])


def concerns():
    return pd.DataFrame([
        ("A05", "How joint pixel inference works and which directions are degenerate",
         "ADORA §§2–4; proposal E.3.1.1 and E-7", "A05-E01–E11",
         "Full flight calibration and dynamic registration", "A05-F01/F02/F03/F04"),
        ("C01", "Basis and margin of predicted instrument error",
         "FO D-1/E-1; E.2.2, E.2.8, E.3.2", "C01-E01–E21; C01-D07",
         "Budget workbook, residual spatial and temporal covariance", "C01-F01/F02/F04; C01-D02/D05"),
        ("C02", "Credibility of ADORA precision and physical validation",
         "E.2.8, E.3.1.1, J.6; ADORA methods/experiments", "A05-E06; C01-D07; C02 maturity",
         "Independent PSFs and astrometric metrology; development and cost basis", "C02-ARCH; A05-F05; C02-MATURITY"),
        ("C05", "Astrometric retrieval with overlapping binary patterns",
         "Proposal E.3.1.1/E.3.2; ADORA model and local C05 retrospective",
         "C05-R01–R04; A05-E04/E09", "Target-specific requirement and mission geometry; equal flux and contrast",
         "C05-PSF; C05-PA; C05-NOISE"),
        ("A07", "Stellar activity diagnostics from low-resolution spectra",
         "Proposal D/E spectral description; Langker 2025 Chs. 2–4", "SPECTRAL-R01",
         "Activity feature precision and connection to photocenter signal", "A05-PUPIL"),
    ], columns=["weakness", "question", "source", "evidence", "remaining", "candidates"])


def requirements(totals):
    performance = pd.DataFrame([
        ("Required instrument contribution", "Alpha Cen, 30-minute visit", totals["visit_requirement_uas"]),
        ("Required integrated total", "Alpha Cen mission, instrument and astrophysical", totals["mission_requirement_uas"]),
        ("Published integrated allocation", "Alpha Cen mission, budget prediction", totals["allocated_uas"]),
        ("Published integrated CBE", "Alpha Cen mission, budget prediction", totals["cbe_uas"]),
    ], columns=["quantity", "scope", "rms_uas"]).assign(source=totals["source"])
    counts = pd.DataFrame([(label, totals[key]) for label, key in [
        ("Required", "required_visits"), ("Margin", "schedule_margin_visits"),
        ("Assessment", "assessment_visits"), ("Reserve", "reserve_visits"), ("Opportunities", "available_visits"),
    ]], columns=["Foldout count type", "observations"]).assign(source=totals["source"])
    return performance, counts


def evidence_register(review):
    fields = ["evidence_id", "weaknesses", "claim", "source", "artifact", "result",
              "configuration", "method", "assumptions", "limitations",
              "original_class", "classification", "validation"]
    rows = []
    source_a05 = review.read("a05_register", "evidence_register.md")
    if source_a05:
        metadata = [
            ((8,), "Parameter role inventory", "23 static columns; 20 shared + 3 frame-local"),
            ((3,), "Saved raw and noise-weighted derivatives", "23 derivatives"),
            ((2,), "Likelihood Gram matrix and marginalized covariance", "Separation–scale cosine −0.895 / −0.977"),
            ((2,), "Matched static Fisher comparison", "3.49 → 1.95 µas (A4)"),
            ((2,), "Eigendecomposition in study-scaled basis", "A4 rank 23/23 in each pupil"),
            ((4,), "Individual synthetic endpoints", "−8.225, −0.025, −1.11 µas"),
            ((3, 5), "Local projection and historical retrievals", "−8.89 µas/ppm fixed-scale slope"),
            ((8,), "Requirement and decorrelation assumption", "0.526 µas integrated requirement"),
            ((2, 5), "Matched Fisher and replicated trials", "100 grid geometries; 30 controlled draws; 70 archive draws"),
            ((2, 3), "Scaled Fisher and signed defocus image test", "±1 nm defocus"),
            ((3,), "Fourier carrier and sampling audit", "132 arcsec at 550 nm"),
            ((3,), "Matched pupil Fisher sampling sensitivity", "Native 2048 A4 σ 2.243/5.229 µas (DP/phase-neutral)"),
        ]
        entries = [line.strip().strip("|").split("|") for line in source_a05.splitlines()
                   if line.startswith("| A05-E")]
        if len(entries) != len(metadata):
            raise ArtifactError("A05 register entries changed. Review the classification mapping in evidence.py.")
        for items, (classes, method, result) in zip(entries, metadata):
            key, claim, artifact, limits, weaknesses = (item.strip() for item in items)
            rows.append((key, weaknesses, claim, "A05 evidence register and findings", artifact, result,
                         artifact, method, limits, limits, "A05 narrative",
                         " / ".join(CLASSES[i] for i in classes), "Local A05 investigation evidence"))
    c01 = review.read("c01_register", "evidence_register.csv")
    if c01 is not None:
        for row in c01.itertuples(index=False):
            classification = CLASSES[C01_CLASSES[row.evidence_class]]
            rows.append((row.evidence_id, row.reviewer_weaknesses, row.supported_claim,
                         "C01 evidence register / audit and cited source", row.source_artifact,
                         row.numerical_result, row.configuration, row.validation_status,
                         row.assumptions, row.limitations, f"C01 {row.evidence_class}",
                         classification, row.validation_status))
    detector = review.read("c01_detector", "figures/C01-D07_evidence.csv")
    if detector is not None:
        classes = [5, 5, 5, 5, 2, 3, 3, 3, 3, 5, 3, 3, 8, 6, 10]
        ids = ["archive-matched", "archive-position", "archive-gain", "archive-joint",
               "fisher", "position", "gain", "joint", "bridge", "nonlinear", "pointing",
               "structure", "proposal", "fringes", "flight"]
        source_files = [
            "C01-T02_historical_groups.csv", "early_detector_summary.csv; C01-T02_historical_groups.csv",
            "early_detector_summary.csv", "C01-T02_historical_groups.csv",
            "sensitivity/aggregate_statistics.csv", "sensitivity/aggregate_statistics.csv",
            "sensitivity/aggregate_statistics.csv", "sensitivity/additivity.csv",
            "historical_bridge/bridge.csv", "nonlinear_verification/retrieval_results.csv",
            "pointing_diversity/strategy_summary.csv", "spatial_structure/summary.csv",
            "C01-T01_budget_traceability.csv", "Proposal Fig. E-6", "C01-D07 evidence register",
        ]
        if len(detector) != len(classes):
            raise ArtifactError("D07 register entries changed. Review the classification mapping in evidence.py.")
        for row, kind, ident, artifact in zip(detector.itertuples(index=False), classes, ids, source_files):
            rows.append((f"C01-D07-{ident}", "C01/C02", row.evidence, "C01-D07 and follow-up findings",
                         artifact, row.result, row.configuration, row.method, row.configuration,
                         row.scope_or_gap, row.method, CLASSES[kind], row.scope_or_gap))
    summaries = [
        ("C05-R01", "C05/C02", "Relative astrometry recovered in historical target cases",
         "C05 evidence audit § Seven-target results", "review/historical_draws.csv; review/historical_retrieval_summary.csv",
         "70 archive draws over seven targets", "Native photometries and local geometries", "Sample SD, signed error and RMSE",
         "Truth-conditioned registration", "Exposure, photometry and estimator differ from controlled static runs", 5,
         "Archived numerical ensemble", "c05_history"),
        ("C05-R02", "C05/A05", "Separation sensitivity depends on PA and fitted directions",
         "C05 follow-up § Multi-angle Fisher sweep", "followup_review/fisher_grid.csv",
         "A4 range about 1.423–2.840 µas", "Alpha Cen photometry, 100 static geometries", "Expected Gaussian likelihood Fisher",
         "Independent frames; shared registration", "16 arcsec reference retains wings and has different crop losses", 2,
         "Numerically checked static bound", "c05_grid"),
        ("C05-R03", "C05/C02", "Empirical scatter is of the order of the model forecast in tested configurations",
         "C05 follow-up § Controlled noisy retrieval", "followup_review/noisy_trials.csv; followup_review/noisy_aggregate.csv",
         "30 controlled draws plus 3 native single trials", "Static A4 1,800 s equivalent", "Sample SD and Fisher comparison",
         "Matched calibration and synthetic noise", "10 independent noise realizations per controlled geometry", 5,
         "Replicated numerical retrieval", "c05_noisy"),
        ("C05-R05", "C05/A05", "Relative A4 ordering survives the sampled pupil-grid refinement",
         "Response numerical checks § C05 pupil sampling", "response_pupil/manifest.json",
         "4.69/16 arcsec σ ratios: 0.465 (near equal), 0.615 (high contrast) at 512 points",
         "512 pupil samples, 256² detector; equal incident flux",
         "Matched likelihood Fisher at 1,800 s equivalent",
         "Fixed spectra and 90° PA in the controlled subset",
         "Sampling sensitivity persists and only selected cases were refined", 2,
         "Matched comparison to the 256-point baseline", "c05_response_pupil"),
        ("C05-R06", "C05", "A wider modeled field captures both 61 Cyg stellar cores",
         "Response numerical checks § C05 expanded detector", "response_roi/manifest.json",
         "61 Cyg: 91.3% captured, 4.769 µas equal-flux σ, 2.692× Alpha Cen",
         "384² detector pixels at 0.1232069 arcsec/pixel and 256 pupil samples",
         "Registry-geometry A4 likelihood Fisher at 1,800 s equivalent",
         "Equal flux for all seven targets, same ROI for Alpha Cen normalization",
         "Finite field and synthetic conditioned detector maps", 2,
         "Matched comparison to the 256² detector ROI", "c05_response_roi"),
        ("C05-R04", "C05", "Native-flux examples differ strongly with target",
         "C05 follow-up § Actual registry cases", "followup_review/target_forward.csv; followup_review/noisy_aggregate.csv",
         "A4 forecasts 1.95, 12.02 and 17.40 µas", "Alpha Cen, 36 Oph and Xi Boo at registry geometries",
         "Fisher forecasts with one retrieval draw each", "Matched static model", "No target-specific flight compliance test",
         2, "Predicted uncertainty with individual synthetic examples", "c05_noisy"),
        ("SPECTRAL-R01", "A05/C02/A07", "Dispersed spectral features can help constrain scale",
         "Langker (2025) Ch. 3 Fig. 3.3; A05 final checks", "final_checks/pupil_audit.json",
         "TOLIMAN conditional ~1 ppm at ~3 s; A05 native peak ~132 arcsec",
         "TOLIMAN sidelobe model and separate SHERA packaged pupil audit", "Fisher forecast and Fourier map inspection",
         "Simulated spectra, known wavelength features", "Transfer to SHERA and joint inference unverified", 2,
         "Thesis result checked locally; A05 tests fixed spectra", "a05_checks"),
    ]
    for *content, kind, validation, group in summaries:
        rows.append((*content, "Narrative", CLASSES[kind],
                     validation if available(review, group) else "Review artifact unavailable"))
    for index, row in enumerate(maturity().itertuples(index=False), start=1):
        rows.append((f"C02-M{index:02}", "C02", row.evidence, row.source, row.artifact, row.result,
                     row.stage, row.approach, row.assumptions, row.remaining, "C02 initial audit",
                     row.classification, row.status))
    result = pd.DataFrame(rows, columns=fields)
    if result.evidence_id.duplicated().any():
        raise ArtifactError("Duplicate consolidated evidence identifiers.")
    return result


def maturity():
    cols = ["stage", "evidence", "source", "artifact", "result", "approach", "assumptions",
            "remaining", "classification", "status"]
    return pd.DataFrame([
        ("Mathematical/numerical verification", "dLux prototype and derivative/Fisher verification",
         "ADORA §§2–4; proposal J.6", "A05 fisher/ and C05 followup_review/", "Finite-difference and rank checks",
         "Differentiable Fresnel and focal-plane inference", "Local model checks", "Independent physical image comparison",
         CLASSES[3], "Available numerical evidence"),
        ("Matched synthetic retrieval", "Joint inference under model-matched conditions",
         "ADORA experiments; A05-E06; C05-R03", "pilot_actual_final.csv; noisy_trials.csv",
         "Actual-duration pilots and controlled static trials", "Synthetic pixel likelihood",
         "Known simulated truth", "Flight-like recovered registration and end-to-end precision", CLASSES[5],
         "Available ensembles and separate single examples"),
        ("Knowledge-error sensitivity", "Injected optical and detector residuals bias separation",
         "C01 audit and C01-D07", "C01-T02 and detector ensemble", "Model-conditioned sensitivity",
         "Projected bias and nonlinear retrieval", "Synthetic residuals", "As-calibrated flight residual covariance",
         CLASSES[3], "Available numerical evidence"),
        ("Independent modeling / heritage", "JWST and Roman focal-plane wavefront sensing are analogous heritage",
         "Proposal §J.13.6 and Table J.13-6", "Proposal references",
         "Image-based optical-state estimation at instrument-specific tolerances", "Focal-plane sensing and control",
         "Different optical systems and performance metrics", "Identify exact heritage evidence and effect on SHERA risk",
         CLASSES[6], "Proposal-cited analogous component/algorithm heritage"),
        ("Component characterization", "Fizeau pixel-position characterization",
         "Proposal E.2.8.2 Fig. E-6", "C01-T04; C01-D07-fringes", "~0.001 pixel on GSENS2020",
         "Phase-stepped interferometry over a 100×100 region; two epochs", "Component-level measurement",
         "HWK4123 flight-candidate residual maps and independent checks", CLASSES[6], "Proposal-reported measurement"),
        ("Representative physical images", "Photonic-chip calibration source and lab PSF program",
         "Proposal E.2.8.1", "Optional C02 evidence path", "Stimulus for single/binary and field sampling",
         "Compare lab pixels and fitted state against independent metrology", "Representative hardware and conditions",
         "Lab PSFs, matched configs, metrology and residual datasets", CLASSES[9], "Planned SHERA verification"),
        ("End-to-end physical validation", "Ground calibration and TVAC",
         "Proposal E.2.8.1 and J.6", "Optional C02 evidence path", "Verification under thermal and pointing variation",
         "Lab stimulus plus ADORA inference", "As-built optics and calibrated detector",
         "Observed closed-loop astrometric performance and acceptance criteria", CLASSES[9], "Work remains open"),
        ("Flight verification", "Calibration stars and predictable velocity aberration",
         "Proposal D.2.5, E.2.2 and J.6", "Optional C02 evidence path",
         "Celestial calibration and commissioning concept", "Telemetry and known astrometric signals",
         "Orbit/cadence and calibration repeatability", "Traceable milestones, software scope and cost basis",
         CLASSES[9], "Planned development and calibration"),
    ], columns=cols)


def require(condition, context):
    if not condition:
        raise ArtifactError(f"Numerical validation failed: {context}")


def same(actual, expected, context, rtol=1e-6, atol=1e-9):
    require(np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True), context)


def validate_image(data, inventory, pupil):
    require(len(inventory) == 23 and inventory.label.is_unique, "23 unique A05 labels")
    require(set(data["labels"]) == set(inventory.label) and len(data["labels"]) == 23,
            f"{pupil} image/inventory labels")
    ordered = inventory.set_index("label").loc[data["labels"]]
    same(data["scales"], ordered.scale, f"{pupil} image scales")
    require(data["model"].shape == data["variance"].shape == (len(data["y_as"]), len(data["x_as"])),
            f"{pupil} detector axes")
    require(np.all(data["variance"] > 0) and np.isfinite(data["model"]).all(), f"{pupil} variance and model")
    require(data["jacobian_raw"].shape == (*data["model"].shape, 23), f"{pupil} Jacobian dimensions")
    same(data["jacobian_weighted"], data["jacobian_raw"] / np.sqrt(data["variance"])[..., None],
         f"{pupil} per-frame noise weights")


def validate_fishers(fishers, images, inventory, manifest, nested):
    rows = []
    frames = manifest["static_frames"]
    require(frames == 36000, "A05 static frame count")
    prior_free = ["source.x_position_as", "source.y_position_as", "source.position_angle_deg"]
    labels = fishers["dp"]["labels"]
    ordered = inventory.set_index("label").loc[labels]
    require(len(labels) == 23 and set(labels) == set(inventory.label), "A05 Fisher coordinate labels")
    for pupil, items in fishers.items():
        require(np.array_equal(items["labels"], labels), f"{pupil} Fisher label order")
        require(np.array_equal(items["units"], ordered.unit), f"{pupil} Fisher units")
        same(items["scales"], ordered.scale, f"{pupil} Fisher scaling")
        physical, scaled = items["fisher_physical"], items["fisher_scaled"]
        require(np.isfinite(physical).all(), f"{pupil} likelihood finiteness")
        same(physical, physical.T, f"{pupil} symmetry")
        same(scaled, physical * np.outer(items["scales"], items["scales"]), f"{pupil} scaled Fisher")
        image = images[pupil]
        if image is not None:
            validate_image(image, inventory, pupil)
            require(np.array_equal(image["labels"], items["labels"]), f"{pupil} Fisher/Jacobian axis order")
            weighted = image["jacobian_weighted"].reshape(-1, 23) * image["scales"]
            same(scaled, weighted.T @ weighted, f"{pupil} saved one-frame Fisher vs image Gram")
        prior = items["prior_precision_scaled"]
        expected_prior = np.diag((~ordered.index.isin(prior_free)).astype(float))
        same(prior, expected_prior, f"{pupil} independent prior widths / unprioritized registration")
        same(items["A4_prior_posterior_precision_scaled_1800s"], scaled * frames + prior,
             f"{pupil} accumulated precision and single prior")
        values, vectors = items["eigenvalues_scaled"], items["eigenvectors_scaled"]
        same(values, np.linalg.eigvalsh(scaled), f"{pupil} scaled eigenvalues")
        rank = int(items["retained"].sum())
        require(rank == int(np.count_nonzero(values > manifest["rank_relative_eigenvalue_cutoff"] * values[-1])),
                f"{pupil} likelihood rank")
        if rank == len(values):
            covariance = items["covariance_scaled"]
            same(scaled @ covariance, np.eye(len(values)), f"{pupil} full likelihood covariance", atol=1e-7)
            if nested is not None:
                reference = nested.loc[nested.pupil.eq(pupil) & nested.active_set.eq("A4")].iloc[0]
                sep_index = list(items["labels"]).index("source.separation_as")
                scale_index = list(items["labels"]).index("optics.plate_scale_as_per_pix")
                physical_sigma = np.sqrt(np.diag(items["covariance_physical"]) / frames)
                same(physical_sigma[sep_index] * 1e6, reference.sep_marg_static_1800s_uas,
                     f"{pupil} separation forecast")
                same(physical_sigma[scale_index] * 1e6 / ordered.reference_value.iloc[scale_index],
                     reference.scale_marg_static_1800s_ppm, f"{pupil} fractional scale forecast")
        else:
            require("covariance_scaled" not in items, f"{pupil} singular likelihood must withhold full covariance")
        rows.append((pupil, frames, rank, values[-1] / values[0] if rank == len(values) else np.nan,
                     np.max(np.abs(scaled @ vectors - vectors * values)), image is not None))
    return (pd.DataFrame(rows, columns=["pupil", "static_frames", "rank", "scaled_condition",
                                        "max_eigenvector_residual", "checked_image_gram"]),
            ordered.short_name.tolist())


def couplings(fishers):
    rows = []
    for pupil, data in fishers.items():
        for key in ("coupling", "correlation"):
            if key not in data:
                continue
            i, j = np.triu_indices(len(data["labels"]), 1)
            values = data[key][i, j]
            for k in np.argsort(np.abs(values))[-4:][::-1]:
                rows.append((pupil, key, data["labels"][i[k]], data["labels"][j[k]], values[k]))
    return pd.DataFrame(rows, columns=["pupil", "matrix", "parameter", "paired parameter", "coefficient"])


def weak_modes(fishers, count):
    rows = []
    for pupil, data in fishers.items():
        for index, vector in enumerate(data["eigenvectors_scaled"].T[:count]):
            dominant = np.argsort(np.abs(vector))[-3:][::-1]
            loadings = "; ".join(f"{data['labels'][j]} {vector[j]:+.2f}" for j in dominant)
            fractions = data.get("separation_variance_fraction_by_mode", np.full(len(vector), np.nan))
            rows.append((pupil, index + 1, loadings, fractions[index]))
    return pd.DataFrame(rows, columns=["pupil", "weak mode index", "dominant loadings", "separation variance fraction"])


def retrieval_summary(groups, pilots, native):
    rows = []
    if groups is not None:
        mask = groups.family.eq("Baseline") & groups.campaign.str.contains("n10_w10x30")
        for row in groups.loc[mask].itertuples():
            rows.append((row.condition, row.realized_seconds, row.finite_ok, row.mean_signed_uas,
                         row.sample_sd_uas, row.mean_window_sigma_uas, "Window-local σ",
                         "Actual-duration synthetic, truth-conditioned registration"))
    if pilots is not None:
        for row in pilots.itertuples():
            duration = 900 if "actual15min" in row.run_root else 1800
            rows.append((f"Alpha Cen {duration // 60} min pilot", duration, 1, row.final_sep_err_uas,
                         np.nan, row.final_posterior_sigma_sep_uas, "Window-local σ",
                         "Actual-duration synthetic, truth-conditioned registration"))
    if native:
        rows.append(("Native Alpha Cen registry", 1800, 1, native["final_sep_error_uas"], np.nan,
                     native["predicted_sigma_uas"], "Fisher σ", "Static equivalent, fitted shared X/Y/PA"))
    return pd.DataFrame(rows, columns=["case", "seconds", "draws", "signed mean or endpoint (µas)",
                                       "sample SD (µas)", "reported σ (µas)", "σ definition", "configuration"])


def target_comparison(noisy, targets):
    native = noisy.loc[noisy.registry_geometry, ["target", "separation_as", "pa_deg",
                                                 "fisher_sigma_uas", "bias_uas", "completed"]]
    native = native.rename(columns={"bias_uas": "signed_endpoint_uas", "completed": "synthetic_draws"})
    return targets[["target", "reference_epoch", "mission_min_separation_as", "mission_max_separation_as",
                    "target_requirement_uas"]].merge(
        public_target_requirements(), on="target", how="left", validate="one_to_one"
    ).merge(native, how="left", on="target", validate="one_to_one")


def public_target_requirements():
    """System-level values transcribed from the public SHERA science paper, Table 1."""
    return pd.DataFrame([
        ("ALPHA_CEN", 10.12, .526),
        ("61_CYG", 32.38, 1.110),
        ("70_OPH", 6.56, .638),
        ("36_OPH", 5.30, .563),
        ("XI_BOO", 4.31, 1.028),
        ("P_ERI", 11.34, .973),
        ("HR_2667_2668", 21.94, .682),
    ], columns=["target", "public_J2031_separation_as", "public_integrated_requirement_uas"]).assign(
        public_source="SHERA science concept, Table 1, https://arxiv.org/html/2608.04250v1#S2"
    )


def budget_comparison(categories, totals):
    rss = np.linalg.norm(categories.printed_mission_uas)
    rows = [
        ("Published allocation", totals["allocated_uas"], totals["allocated_margin_pct"]),
        ("Published CBE", totals["cbe_uas"], totals["cbe_margin_pct"]),
        ("Reconstructed category RSS", rss, np.nan),
        ("Direct RSS of displayed mission rows grouped by category",
         np.linalg.norm(categories.rss_printed_mission_rows_uas), np.nan),
        ("Direct RSS of visit rows divided by printed effective counts",
         np.linalg.norm(categories.candidate_mission_uas), np.nan),
    ]
    result = pd.DataFrame(rows, columns=["method", "integrated_rms_uas", "printed_margin_pct"])
    result["calculated_margin_pct"] = 100 * (1 - result.integrated_rms_uas / totals["mission_requirement_uas"])
    return result


def candidate_figures(review, formats):
    items = [
        ("A05-F01", "Compact pixel derivative atlas", "A05/C05", "s04", "a05_images",
         "jacobians/dp/image_jacobian.npz", "A05-F01_compact", "Distinct separation, scale and nuisance signatures",
         "Per-panel peak normalization conveys morphology"),
        ("A05-F02", "Fisher coupling and parameter correlation", "A05/C02", "s05", "a05_fisher",
         "dp.npz", "A05-F02_degeneracy", "Separation–scale cosine differs for matched pupils",
         "Prior-informed forecast uses one historical prior"),
        ("A05-F03", "Matched pupil observability", "A05/C01/C05", "s06", "a05_fisher",
         "nested_uncertainties.csv", "A05-F03_pupil_comparison", "256-point A4 3.49 → 1.95 µas; 0.367 → 0.174 ppm",
         "Fixed spectra and static matched conditions"),
        ("A05-REGION", "Spatially distributed information", "A05", "s06", "a05_images",
         "figures/A05-F03_field_information.png", "", "3.22× separation and 4.46× scale projected information",
         "Projection uses the full modeled field"),
        ("A05-EVEN", "Zero-state even and odd modes", "A05/C02", "s06", "a05_checks",
         "parity_information.csv", "A05-even_modes", "Even-mode median marginalized gains 11.9× M1 and 7.7× M2",
         "Spherical aberration is an individual exception"),
        ("A05-F04", "Weak Fisher modes", "A05/C02", "s07", "a05_fisher",
         "dp.npz", "A05-F04_eigenmodes", "Both scaled A4 matrices are full rank at the adopted threshold",
         "Basis depends on scales; loadings have arbitrary sign"),
        ("A05-F05", "Actual-duration synthetic convergence", "A05/C01/C02", "s08", "a05_retrieval",
         "pilot_convergence.csv", "A05-F05_observation_retrieval", "15/30 min endpoints −8.225/−0.025 µas",
         "One draw per duration; truth-conditioned registration"),
        ("A05-PUPIL", "Native pupil Fourier audit", "A05/C02/A07", "s14", "a05_checks",
         "pupil_audit.png", "", "Native carrier near 132 arcsec at 550 nm",
         "Design provenance and flight efficiency unresolved"),
        ("C01-F02", "Historical WFE map mismatch", "C01/C02", "s10", "c01_history",
         "C01-F02_historical_wfe.png", "", "0.1 nm OPD per mirror gives about +25–29 µas for principal groups",
         "Representative fixed maps; budget definition unresolved"),
        ("C01-F03", "Historical detector calibration sensitivity", "C01/C02", "s11", "c01_history",
         "C01-F03_historical_detector.png", "", "March and July campaigns cover different calibration and inference stacks",
         "Map ensembles and noise policies differ"),
        ("C01-D02", "Same-stack detector amplitude sensitivity", "C01/C02", "s11", "c01_detector",
         "sensitivity/aggregate_statistics.csv", "C01-D02_sensitivity", "9.02, 11.59 and 15.14 µas RMS at 0.001 inputs",
         "Synthetic 64-map bias ensemble"),
        ("C01-D05", "Pointing bias correlation", "C01/C02", "s11", "c01_detector",
         "pointing_diversity/pointing_biases.csv", "C01-D05_pointing_covariance",
         "Wide nods lower combined RMS to 7.44–7.92 µas in the strategy table",
         "Spatial covariance for tested maps and four slots"),
        ("C01-F04", "Temporal covariance sensitivity", "C01", "s12", "c01_temporal",
         "C01-T05_temporal_curves.csv", "C01-F04_temporal_averaging", "Averaging depends on residual covariance",
         "Illustrative chronology and scalar estimator"),
        ("C01-F01", "Budget categories and variance", "C01", "s13", "c01_budget",
         "budget_category_reconciliation.csv", "C01-F01_budget_contributors", "Category RSS about 0.3175 µas",
         "Arithmetic reproduction from printed values"),
        ("C02-ARCH", "ADORA inference architecture", "C02/A05", "s03", "", "",
         "", "Joint image-domain numerical prototype", "Manuscript diagram and proposal E-7; linked in section"),
        ("C02-MATURITY", "Validation maturity and roadmap", "C02", "s15", "", "",
         "", "Component metrology and numerical evidence, with physical tests tracked separately",
         "Editable maturity table in §15"),
        ("C02-PHYSICAL", "Physical calibration evidence", "C02/C01", "s15", "c02_physical", "", "",
         "Add authorized laboratory PSFs and metrology", "Proposal Fig. E-6 supports component metrology"),
        ("C05-PSF", "Overlapping binary patterns", "C05/A05", "s09", "c05_history",
         "binary_psf_montage.png", "", "Overlap persists through the wide reference",
         "Rendered optical model; native target montage is shown separately"),
        ("C05-PA", "Separation and position-angle Fisher heatmaps", "C05", "s09", "c05_grid",
         "followup_review/fisher_grid.csv", "C05-PA_heatmaps", "A4 spans 1.423–2.840 µas on the tested grid",
         "Alpha Cen photometry; static and same-angle reference"),
        ("C05-NOISE", "Controlled noisy retrieval", "C05/C02", "s09", "c05_noisy",
         "followup_review/noisy_trials.csv", "C05-controlled_noisy", "10 independent noise draws per geometry",
         "Statistical scatter applies to matched synthetic static fits"),
        ("C05-EQUAL", "Seven-target equal-flux comparison", "C05", "s09", "c05_equal_flux", "", "",
         "Hold incident flux constant with native geometries and contrasts", "Completion manifest required"),
        ("C05-CONTRAST", "Separation and contrast sweep", "C05", "s09", "c05_contrast", "", "",
         "Controlled flux-ratio and separation evidence", "Completion manifest required"),
    ]
    numerical_sources = {
        "A05-REGION": "fisher/{dp,no_dp}.npz; fisher/regional_information.csv",
        "A05-PUPIL": "final_checks/pupil_audit.json; saved native/model Fourier NPZ",
        "C01-F02": "C01-T02_historical_groups.csv; historical_endpoints.csv",
        "C01-F03": "C01-T02_historical_groups.csv; early_detector_summary.csv",
        "C05-PSF": "forward/case_*/images.npz; review/forward_model_summary.csv",
        "C02-ARCH": "ADORA public manuscript; submitted SHERA proposal E-7",
        "C02-MATURITY": "tables/c02_maturity.csv",
    }
    rows = []
    for id_, title, tags, section, group, file, stem, claim, qualification in items:
        source = review.paths.get((group, file))
        png = review.output / "figures" / f"{stem}.png"
        rendered = stem and "png" in formats and png.is_file()
        source_png = source if source and source.suffix == ".png" else None
        ready = available(review, group) if group in review.extensions else source is not None
        preview = png if rendered else source_png
        editable = ("Notebook plot" if stem else "Saved data; preview reused"
                    if id_ in numerical_sources and source_png else "Editable table"
                    if id_ == "C02-MATURITY" else "See source section")
        rows.append((id_, title, tags, section, numerical_sources.get(id_, review.relative(source) if source else file),
                     claim, qualification, editable, review.relative(preview) if preview else "",
                     "Available" if ready or rendered else "See section / pending"))
    return pd.DataFrame(rows, columns=["figure_id", "title", "weaknesses", "section", "numerical_source",
                                       "interpretation", "qualification", "editable_data", "preview", "status"])


def preview_candidate(review, candidates, candidate):
    row = candidates.set_index("figure_id").loc[candidate]
    if row.preview:
        display(Markdown(f"**{row.title}**"))
        path = review.root / row.preview
        for (group, file), source in review.paths.items():
            if source == path:
                review.preview(group, file)
                return
        display(Image(filename=str(path), width=760))
    else:
        display(Markdown(f"Open [section](#{row.section}) for {row.title}."))


def claims(review, observability, noisy, detector, pointing, totals, categories):
    rows = []
    def add(key, statement, status, caveat):
        rows.append((key, statement, status, caveat))
    if observability is not None:
        pivot = observability.set_index(["state", "pupil"])
        dp, neutral = (pivot.loc[("reference", key)] for key in ("dp", "no_dp"))
        add("A05-E04", f"Joint DP separation σ {neutral.sep_marg_uas:.3f} → {dp.sep_marg_uas:.3f} µas; "
            f"scale σ {neutral.scale_marg_ppm:.3f} → {dp.scale_marg_ppm:.3f} ppm.",
            "Supported with qualifications", "Matched static 1,800 s expected likelihood; equal incident flux; fixed spectra")
        dp, neutral = (pivot.loc[("spectral_11", key)] for key in ("dp", "no_dp"))
        add("A05-E10", f"At 11 wavelengths the A4 bound is {dp.sep_marg_uas:.3f} vs "
            f"{neutral.sep_marg_uas:.3f} µas.", "Supported with qualifications",
            "One geometry with fixed component spectra")
    if noisy is not None:
        controlled = noisy.loc[~noisy.registry_geometry]
        add("C05-R03", f"{controlled.completed.sum()} controlled noisy retrievals; sample SD "
            f"{controlled.empirical_sd_uas.min():.2f}–{controlled.empirical_sd_uas.max():.2f} µas.",
            "Directly supported", "Synthetic static A4, ten independent draws per geometry")
    if detector is not None:
        cases = detector.set_index(["position", "gain"]).rmse_uas
        add("C01-D07-joint", f"Position-only, gain-only and joint RMS {cases.loc[(.001, 0)]:.2f}, "
            f"{cases.loc[(0, .001)]:.2f}, {cases.loc[(.001, .001)]:.2f} µas.",
            "Supported with qualifications", "0.001 pixel per axis and 0.001 fractional gain; 64 synthetic maps")
    if pointing is not None:
        combined = pointing.loc[pointing.component.eq("combined") & pointing.estimator.eq("independent_mean")]
        values = combined.set_index("strategy").rmse_uas
        wide = values.loc[["large", "seeded_random"]]
        add("C01-D07-pointing", f"Wider nod strategies lower combined RMS from {values.fixed:.2f} to "
            f"{wide.min():.2f}–{wide.max():.2f} µas.", "Supported with qualifications",
            "Equal modeled incident photons in four illustrative slots; no flight time covariance")
    if totals and categories is not None:
        add("C01-E01", f"Category-level RSS {np.linalg.norm(categories.printed_mission_uas):.4f} µas "
            f"reproduces displayed {totals['cbe_uas']:.2f} µas CBE rounding.",
            "Directly supported", "Arithmetic reproduction. Detector and astrophysical row discrepancies remain.")
    if available(review, "a05_retrieval"):
        add("A05-E06", "One actual-duration 30-minute synthetic pilot ended near −0.025 µas.",
            "Directly supported", "Convergence example with truth-conditioned registration")
    add("C01-D07-proposal", "A same-amplitude static map sensitivity can be compared to the proposed detector CBE entries.",
        "Provisional", "Geometry convention, flight maps, visit calibration and covariance need reconciliation")
    add("C02-M07", "Physical end-to-end astrometric verification establishes flight-like precision.",
        "Unsupported pending additional evidence", "Representative images and independent astrometric metrology")
    add("SPECTRAL-R01", "SHERA jointly recovers wavelength and plate scale at the proposed performance.",
        "Unsupported pending additional evidence", "Central-ROI A05 has fixed spectra; thesis forecast is TOLIMAN")
    return pd.DataFrame(rows, columns=["evidence_id", "statement", "support", "qualification"])


def outstanding(review):
    pending = lambda name: "Available for review" if available(review, name) else "Pending completion"
    return pd.DataFrame([
        ("Original Foldout E-1 workbook", "Resolve detector/astrophysical rows, margins and counts", "C01", "C01-T01",
         "Versioned equations, full precision, conventions and sensitivities", "Performance budget", "Open"),
        ("Wavefront knowledge-error definition", "Connect 2/5 nm values to the visit contribution", "C01/C02", "C01-T03",
         "Modal and spatial covariance, field/mirror weighting, OPD and timescale", "Optics and calibration", "Open"),
        ("Flight detector calibration maps", "Set realistic astrometric bias distributions", "C01/C02", "C01-D07; E-6",
         "An independent HWK4123 suite with geometry/gain joint residuals and temperature/illumination dependence",
         "Detector calibration", "Open"),
        ("MARA cadence and covariance", "Determine actual mission sensitivity to persistent errors", "C01/C02", "C01-T05; D05",
         "Dated weighted visits, nod/roll/calibration age and design matrix injection tests", "Science / MARA", "Open"),
        ("Native pupil provenance and resampling", "Validate the carrier, PSF and ROI fidelity", "A05/C01/C02/A07", "A05-E11",
         "Flight design revision, metrology and pupil sampling convergence", "Optics", "Open"),
        ("Mission-epoch geometry and requirements", "Contextualize performance by target", "C05/C01", "C05 registry",
         "Approved separation/PA envelopes and matching astrometric metric per target", "Science", "Open"),
        ("Seven-target equal flux", "Isolate geometry/SED and photometry effects", "C05", "C05-R02/R04",
         "Completed controlled comparisons at native and common incident flux", "ADORA / science", pending("c05_equal_flux")),
        ("Controlled separation and contrast", "Map parameter observability across contrast and overlap", "C05/A05", "C05-R02",
         "Completed flux-ratio and geometry sweep", "ADORA", pending("c05_contrast")),
        ("Detector sensitivity and pointing diversity", "Constrain local mismatch and nod leverage", "C01/C02", "C01-D02/D05/D07",
         "Review completed map ensemble; connect observed detector statistics and pointing cadence", "Detector / operations",
         pending("c01_detector")),
        ("Laboratory PSFs and independent metrology", "Test the forward model and astrometry on representative data", "C02",
         "Proposal E.2.8.1; C02-M06/M07", "Stimulus, PSFs, metrology and repeatability at known field/thermal states",
         "Instrument verification", pending("c02_physical")),
        ("C02 milestones and development cost basis", "Trace remaining work to credible verification and resourcing", "C02",
         "Proposal J.6; C02 maturity", "Authorized verification matrix, acceptance criteria, staffing and cost basis",
         "Instrument/software development and project management", "Open"),
        ("Time-varying recovered registration", "Verify likelihood propagation under fitted registration", "A05/C01/C02",
         "C05 archive audit; A05-E06", "Completed recovered-φ observation draws with provenance", "ADORA", "Open"),
        ("Stellar-activity detectability", "Connect measured spectra to photocenter inference", "A07", "Langker Chs. 2–4",
         "Feature S/N and validated stellar activity and photocenter models", "Stellar astrophysics", "Optional"),
    ], columns=["item", "why", "weaknesses", "existing_evidence", "needed", "discipline", "status"])


def consistency():
    return pd.DataFrame([
        ("A05 vs C05 A4 separation forecasts", "Registry geometry vs controlled PA/separation grid; 11 wavelengths alter quadrature",
         "Use the matched geometry and spectral sampling when comparing absolute bounds."),
        ("A05 vs historical Alpha Cen", "Static shared registration and 1,800 s Fisher vs time-dependent, truth-conditioned window fits",
         "Endpoint, window covariance, cumulative forecast and empirical SD answer different questions."),
        ("C05 archive vs static", "Historical runs realized 300 s; projected horizon is 1,800 s. PA provenance and photometry vary.",
         "Native forecasts exist for three registry targets; other requirement comparisons remain open."),
        ("C01 historical vs modern detector", "July draws used representative fixed maps; modern study varies 64 map triplets",
         "Legacy stack, runtime hashes, WFE and estimating workflow prevent one causal scaling."),
        ("Detector refresh", "32 roots overlap unchanged and four were backfilled", "Use the final import once."),
        ("WFE sensitivity vs design CBE", "Static per-mirror OPD residuals and system-level post-calibration knowledge differ",
         "The 2/5 nm modal and temporal covariance and nominal visit sensitivity remain open."),
        ("Foldout arithmetic", "Printed detector mission rows exceed the subtotal; astrophysics rows do not close",
         "Preserve the printed totals and report the reconstructed categories separately."),
        ("Foldout counts and margins", "2,313/2,314 assessment counts and 2,513 beamwalk count; reported vs rounded margins differ",
         "Original workbook and unrounded values needed."),
        ("Explicit vs native carrier", "128 cycles/aperture diagonal render vs native axial peaks near 256 cycles",
         "Design provenance and resolving power remain open."),
    ], columns=["comparison", "finding", "handling"])


def moments(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [np.nan] * 3
    return [values.mean(), values.std(ddof=1) if len(values) > 1 else np.nan,
            np.sqrt(np.mean(values**2))]


def validate(review, grid, archive, archive_summary, endpoints, groups, refresh, trials, noisy,
             detector_checks, maps, detector_rows, detector_stats, pointing_rows, pointing,
             diagnostics, fisher_checks):
    """Cross-check independent table and array summaries while retaining status and identities."""
    records = []
    def check(label, data_ready, details):
        records.append((label, "passed" if data_ready else "skipped · unavailable", details))

    check("A05 labels, Fisher/covariance, rank and prior", not fisher_checks.empty,
          "Per-frame Gram and stored scaled matrices; static accumulation plus one prior")
    grid_ready = grid is not None and ("c05_grid", "fisher_angles/manifest.json") in review.paths
    if grid_ready:
        manifest = review.read("c05_grid", "fisher_angles/manifest.json")
        keys = ["pa_deg", "separation_as", "set"]
        require(len(grid) == 4 * len(manifest["conditions"]) and not grid.duplicated(keys).any(),
                "C05 Fisher geometry and inference-set coverage")
        expected = {(pa, sep, key) for pa, sep in manifest["conditions"] for key in ("A1", "A2", "A3", "A4")}
        require(set(grid[keys].itertuples(index=False, name=None)) == expected, "C05 planned grid coordinates")
        ok = grid.loc[grid.status.eq("ok")]
        same(ok.marginal_frame_uas / np.sqrt(manifest["repeated_static_frames"]), ok.marginal_static_uas,
             "C05 expected static accumulation")
        reference = ok.loc[ok.separation_as.eq(16)].set_index(["pa_deg", "set"]).marginal_static_uas
        divisor = reference.reindex(pd.MultiIndex.from_frame(ok[["pa_deg", "set"]])).to_numpy()
        same(ok.marginal_static_uas / divisor, ok.relative_to_16as, "C05 same-angle normalization")
        extrema = review.read("c05_grid", "followup_review/fisher_extrema.csv")
        if extrema is not None:
            range_check = ok.groupby("set").marginal_static_uas.agg(["min", "max"])
            same(range_check.loc[extrema["set"], ["min", "max"]],
                 extrema[["marginal_static_uas_min", "marginal_static_uas_max"]], "C05 grid extrema")
    check("C05 controlled grid", grid_ready, "Condition count, labels, exposure scaling and same-angle 16 arcsec references")

    archive_ready = archive is not None and archive_summary is not None
    if archive_ready:
        require(archive.run_root.notna().all() and archive.run_root.is_unique, "C05 unique historical campaign roots")
        for row in archive_summary.itertuples():
            group = archive.loc[archive.target.eq(row.target)]
            valid = group.loc[group.metric_status.eq("ok") & np.isfinite(group.final_sep_err_uas)]
            err = valid.final_sep_err_uas
            same([len(valid), len(group) - len(valid)], [row.completed, row.failed], f"C05 archive counts {row.target}")
            same(moments(err), [row.mean_final_sep_err_uas, row.std_final_sep_err_uas, row.rmse_final_sep_err_uas],
                 f"C05 archive moments {row.target}")
            same(valid.final_posterior_sigma_sep_uas.mean(), row.mean_final_posterior_sigma_sep_uas,
                 f"C05 window-local σ {row.target}")
    check("C05 archive", archive_ready, "Historical roots and per-target count, signed mean, sample SD and RMSE")

    endpoints_ready = endpoints is not None and groups is not None
    if endpoints_ready:
        timeseries = endpoints.loc[endpoints.run_root.notna()]
        legacy = endpoints.loc[endpoints.run_root.isna()]
        require(timeseries.run_root.is_unique and not legacy.duplicated(["source", "case_name"]).any(),
                "C01 unique time-series roots and legacy file/run IDs")
        keys = ["family", "campaign_label", "condition"]
        parts = {tuple("" if pd.isna(value) else value for value in key): frame
                 for key, frame in endpoints.groupby(keys, dropna=False)}
        for row in groups.itertuples():
            group = parts[row.family, row.campaign, "" if pd.isna(row.condition) else row.condition]
            valid = group.loc[group.metric_status.eq("ok") & np.isfinite(group.final_sep_err_uas)]
            same([len(group), len(valid), len(group) - len(valid)],
                 [row.attempted_in_archive, row.finite_ok, row.failed_in_archive], f"C01 counts {row.campaign}")
            same(moments(valid.final_sep_err_uas), [row.mean_signed_uas, row.sample_sd_uas, row.rmse_uas],
                 f"C01 moments {row.campaign}")
        if archive is not None:
            shared = archive.merge(timeseries, on="run_root", validate="one_to_one", suffixes=("_c05", "_c01"))
            require(len(shared) == len(archive), "C01/C05 shared registry provenance")
            same(shared.final_sep_err_uas_c05, shared.final_sep_err_uas_c01, "C01/C05 same archived endpoints")
    check("C01 historical campaign", endpoints_ready, "196 time-series roots plus legacy fits; shared C05 records identified")
    if refresh is not None:
        require((refresh.common_roots == 32).all() and (refresh.added_roots == 4).all()
                and (refresh.prior_only_roots == 0).all(), "C01 detector refresh reconciliation")
        same(refresh.largest_shared_endpoint_change_uas, 0, "C01 unchanged shared endpoint metrics")
    check("C01 refresh overlap", refresh is not None, "Prior snapshots share 32 roots with the final import; four new roots")

    noisy_ready = trials is not None and noisy is not None
    if noisy_ready:
        keys = ["target", "registry_geometry", "separation_as", "pa_deg"]
        require(not trials.duplicated(keys + ["trial", "seed"]).any(), "C05 distinct seed/trial identifiers")
        require(set(trials.status.unique()) <= {"ok", "failed", "missing"}, "C05 trial status domain")
        observed = trials.groupby(keys, dropna=False)
        require(len(observed) == len(noisy), "C05 noisy group coverage")
        for key, group in observed:
            row = noisy.set_index(keys).loc[key]
            complete = group.loc[group.status.eq("ok")]
            require(np.isfinite(complete.final_sep_error_uas).all(), f"C05 noisy endpoints {key}")
            converged = int(complete.convergence_criterion_met.eq(True).sum())
            same([len(group), len(complete), converged, len(complete) - converged,
                  group.status.eq("failed").sum(), group.status.eq("missing").sum()],
                 row[["planned", "completed", "converged", "nonconverged", "failed", "missing"]].to_numpy(dtype=float),
                 f"C05 status counts {key}")
            same(moments(complete.final_sep_error_uas), row[["bias_uas", "empirical_sd_uas", "rmse_uas"]].to_numpy(dtype=float),
                 f"C05 noisy moments {key}")
            same(complete.predicted_sigma_uas.median(), row.fisher_sigma_uas, f"C05 median Fisher {key}")
    check("C05 controlled/noisy registry fits", noisy_ready, "Seed/trial IDs, status, empirical moments and median Fisher")

    detector_ready = all(table is not None for table in (detector_checks, maps, detector_rows, detector_stats))
    if detector_ready:
        content = maps.loc[maps.sha256.notna()]
        require(not maps.duplicated(["map_id", "field"]).any()
                and maps.seed.nunique() == 1 and content.sha256.is_unique,
                "C01 map IDs and independent realizations")
        require(not detector_rows.duplicated(["map_id", "position", "gain"]).any()
                and set(detector_rows.map_id) == set(maps.map_id), "C01 paired map identities")
        for row in detector_stats.itertuples():
            group = detector_rows.loc[detector_rows.position.eq(row.position) & detector_rows.gain.eq(row.gain)]
            valid = group.loc[group.status.eq("ok")]
            require(np.isfinite(valid.separation_uas).all(), "C01 bias finiteness")
            same([len(group), len(valid), len(group) - len(valid)], [row.attempted, row.valid, row.failed],
                 "C01 bias ensemble counts")
            same(moments(valid.separation_uas), [row.mean_uas, row.sd_uas, row.rmse_uas], "C01 bias ensemble moments")
        for file, meta in detector_checks["artifacts"].items():
            table = review.read("c01_detector", file)
            if table is not None:
                require(len(table) == meta["rows"], f"C01 verification row count {file}")
                if meta["all_evaluations_valid"] and "status" in table:
                    require(table.status.eq("ok").all(), f"C01 verification statuses {file}")
        nonlinear = diagnostics["nonlinear_verification/retrieval_results.csv"]
        if nonlinear is not None:
            require(nonlinear.converged.sum() == detector_checks["retrievals_converged"],
                    "C01 nonlinear convergence accounting")
    check("C01 same-stack detector", detector_ready, "Paired map identifiers, row counts, local bias statistics and nonlinear status")

    pointing_ready = pointing_rows is not None and pointing is not None
    if pointing_ready:
        require(not pointing_rows.duplicated(["location", "component", "map_id"]).any(),
                "C01 pointing/location and map identity")
        full = review.read("c01_detector", "pointing_diversity/strategy_summary.csv")
        for row in pointing.loc[pointing.estimator.eq("independent_mean")].itertuples():
            # Use the full saved strategy row for the repeated location IDs and independently
            # assemble an equal-weight mean from the paired per-map measurements.
            strategy = full.loc[full.strategy.eq(row.strategy) & full.component.eq(row.component)
                                & full.estimator.eq(row.estimator)].iloc[0]
            ids = [int(token) for token in strategy.locations.split()]
            paired = pointing_rows.loc[pointing_rows.status.eq("ok") & pointing_rows.component.eq(row.component)]
            paired = paired.pivot(index="map_id", columns="location", values="separation_uas")
            paired = paired[ids].dropna()
            require(len(paired) == row.valid_maps, "C01 paired pointing count")
            mean, sd, rms = moments(paired.mean(axis=1))
            same([mean, sd, rms], [strategy.mean_uas, strategy.sd_uas, strategy.rmse_uas], "C01 pointing moments")
            weights = np.full(len(ids), 1 / len(ids))
            same(np.sqrt(weights @ paired.cov().to_numpy() @ weights), strategy.covariance_sd_uas,
                 "C01 spatial covariance propagation")
    check("C01 pointing", pointing_ready, "Per-map pointing mean, sample scatter and covariance-propagated SD")
    return pd.DataFrame(records, columns=["check", "status", "details"])
