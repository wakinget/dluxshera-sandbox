"""Regenerate C01 tables and figures from compact local evidence. Run at repo root."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HPC = Path("Results/hpc_imports")
REFRESH = HPC / "standard_family_refresh_20260722_134504"
FINAL = HPC / "detector_ke_standard_final_20260728_170334"
PARTIAL = HPC / "detector_ke_standard_family_20260721_134706"
EARLY = {
    "March initial position": "detector_ke_sweep_20260318",
    "March position": "detector_ke_sweep_20260320-125112",
    "March response": "detector_prf_ke_sweep_20260324-000419",
}


def rss(values):
    return float(np.linalg.norm(values))


def export(frame, out, name):
    frame.to_csv(out / (name + ".csv"), index=False)


def plot(fig, out, name):
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{name}.{extension}", bbox_inches="tight", dpi=170)
    plt.close(fig)


def campaign_tables(out):
    source_dirs = {
        "Baseline": REFRESH / "no_ke_standard",
        "Wavefront": REFRESH / "ho_wfe_standard",
        "Detector": FINAL,
        "Registry": REFRESH / "target_registry_standard",
    }
    snapshots = []
    for directory in (PARTIAL, REFRESH / "detector_ke_standard_partial", *source_dirs.values()):
        path = directory / "family_actual_final_by_root.csv"
        frame = pd.read_csv(path)
        snapshots.append({
            "source": str(path), "rows": len(frame), "unique_roots": frame.run_root.nunique(),
            "status_counts": json.dumps(frame.metric_status.value_counts().to_dict()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    export(pd.DataFrame(snapshots), out, "detector_and_family_imports")

    # July 21 and 22 summarize the same previous roots. Enable a paired comparison by full root.
    final = pd.read_csv(FINAL / "family_actual_final_by_root.csv")
    comparisons = []
    for directory in (PARTIAL, REFRESH / "detector_ke_standard_partial"):
        previous = pd.read_csv(directory / "family_actual_final_by_root.csv")
        joined = final.merge(previous, on="run_root", suffixes=("_final", "_prior"), validate="one_to_one")
        comparisons.append({
            "snapshot": str(directory), "common_roots": len(joined),
            "added_roots": len(final) - len(joined),
            "prior_only_roots": len(previous) - len(joined),
            "largest_shared_endpoint_change_uas": (
                joined.final_sep_err_uas_final - joined.final_sep_err_uas_prior
            ).abs().max(),
        })
    export(pd.DataFrame(comparisons), out, "detector_refresh_comparison")

    trials = []
    for family, directory in source_dirs.items():
        path = directory / "family_actual_final_by_root.csv"
        frame = pd.read_csv(path).assign(family=family, source=str(path))
        duration = frame.campaign_label.str.extract(r"_w(\d+)x(\d+)_").astype(float)
        frame["realized_seconds"] = duration.prod(axis=1, min_count=2)
        frame["obs_unit"] = "full-fidelity time series"
        trials.append(frame)

    for family, directory in EARLY.items():
        root = Path("Results") / directory
        summary = pd.read_csv(root / "sweep_summary.csv")
        for row in summary.itertuples():
            path = root / row.experiment_dirs / "results.csv"
            if not path.is_file():
                # Original small sweep was archived as an aggregate; see early_detector_summary.csv.
                continue
            frame = pd.read_csv(path)
            trials.append(pd.DataFrame({
                "family": family, "source": str(path), "case_name": frame.run_id,
                "campaign_label": family + " " + row.sweep_labels, "realized_seconds": 0,
                "obs_unit": "static image with 1800 s photometric normalization",
                "pixel_offsets_sigma_pix": row.pixel_offsets_configured_scale,
                "pixel_response_sigma_fractional": row.pixel_response_configured_scale,
                "initial_sep_err_uas": frame["init_delta.source.separation_as"] * 1e6,
                "final_sep_err_uas": (frame["final.source.separation_as"] -
                                      frame["truth.source.separation_as"]) * 1e6,
                "metric_status": frame.status, "separation_arcsec": frame["truth.source.separation_as"],
                "noise_enabled": frame["noise.add_noise"], "seed": frame.seed,
            }))
    endpoints = pd.concat(trials, ignore_index=True)
    # Some label variants were added after collection, with duration recorded in the run root.
    missing_duration = endpoints.realized_seconds.isna() & (endpoints.obs_unit == "full-fidelity time series")
    root_duration = endpoints.loc[missing_duration, "run_root"].str.extract(r"_w(\d+)x(\d+)_").astype(float)
    endpoints.loc[missing_duration, "realized_seconds"] = root_duration.prod(axis=1, min_count=2)
    endpoints.loc[(endpoints.family == "Detector") & endpoints.realized_seconds.isna(),
                  "realized_seconds"] = 300
    export(endpoints, out, "historical_endpoints")

    stats = []
    for (family, campaign, condition), frame in endpoints.groupby(
        ["family", "campaign_label", "condition"], dropna=False
    ):
        valid = (frame.metric_status == "ok") & np.isfinite(frame.final_sep_err_uas)
        err = frame.loc[valid, "final_sep_err_uas"].to_numpy()
        absolute = np.abs(err)
        stats.append({
            "family": family, "campaign": campaign, "condition": condition,
            "target": frame.target.dropna().iloc[0] if frame.target.notna().any() else "ALPHA_CEN (or legacy 10 arcsec configuration)",
            "realized_seconds": frame.realized_seconds.iloc[0],
            "wfe_ke_nm_each_mirror": frame.ho_ke_nm.iloc[0],
            "pixel_offsets_sigma_pix": frame.pixel_offsets_sigma_pix.iloc[0],
            "pixel_response_sigma_fractional": frame.pixel_response_sigma_fractional.iloc[0],
            "attempted_in_archive": len(frame), "finite_ok": valid.sum(), "failed_in_archive": (~valid).sum(),
            "improved_absolute_error": (frame.loc[valid, "initial_sep_err_uas"].abs().to_numpy() > absolute).sum(),
            "mean_signed_uas": np.mean(err), "sample_sd_uas": np.std(err, ddof=1) if len(err) > 1 else np.nan,
            "rmse_uas": rss(err) / np.sqrt(len(err)), "mae_uas": np.mean(absolute),
            "median_abs_uas": np.median(absolute),
            "mean_window_sigma_uas": frame.loc[valid, "final_posterior_sigma_sep_uas"].mean(),
            "source": frame.source.iloc[0],
        })
    groups = pd.DataFrame(stats)
    export(groups, out, "C01-T02_historical_groups")
    early = []
    for family, directory in EARLY.items():
        path = Path("Results") / directory / "sweep_summary.csv"
        frame = pd.read_csv(path)
        metrics = frame.filter(regex=r"^source\.separation_as_").mul(1e6)
        metrics.columns = [key.split("_as_", 1)[1] + "_uas" for key in metrics]
        early.append(pd.concat([frame[["pixel_offsets_configured_scale", "pixel_response_configured_scale",
                                      "n_total", "n_success"]], metrics], axis=1).assign(
            family=family, source=str(path), std_convention="population (legacy report)"
        ))
    export(pd.concat(early), out, "early_detector_summary")
    return endpoints, groups


def budget_tables(out):
    source = out / "foldout_e1_local.csv"
    totals = json.loads((out / "foldout_totals_local.json").read_text())
    terms = pd.read_csv(source, skipinitialspace=True)
    register = pd.read_csv(Path(__file__).with_name("evidence_register.csv")).set_index("evidence_id")
    terms = terms.join(
        register[["source_artifact", "limitations", "validation_status", "evidence_class"]]
        .add_prefix("supporting_"),
        on="evidence_id",
        validate="many_to_one",
    )
    terms["source"] = totals["source"]
    terms["validation"] = "printed input verified; upstream calculation unavailable"
    terms["visit_div_cbe_local_ratio"] = terms.visit_uas / terms.cbe
    terms.loc[terms.category == "Detection", "visit_div_cbe_local_ratio"] = np.nan
    terms["coefficient_status"] = "Original coefficient unavailable. Ratio, when given, is a one-point diagnostic."
    terms["rss_candidate_mission_uas"] = terms.visit_uas / np.sqrt(terms.n_eff)
    terms["candidate_printed_gap_uas"] = terms.rss_candidate_mission_uas - terms.printed_mission_uas
    terms["n_eff_implied_by_printed_values"] = (
        terms.visit_uas / terms.printed_mission_uas.replace(0, np.nan)
    ) ** 2
    terms["evidence_class"] = 6
    terms.loc[terms.term.isin(["detection_a", "detection_b", "velocity"]), "evidence_class"] = 1
    # Allocation sensitivities are hypothetical. The proposed detector efficiency is treated
    # as a photon-statistics scaling for this illustration. No read-noise partition was recovered.
    terms["illustrative_allocated_multiplier"] = (terms.allocation / terms.cbe).fillna(1)
    noise = terms.category == "Detection"
    terms.loc[noise, "illustrative_allocated_multiplier"] = np.sqrt(
        terms.loc[noise, "cbe"] / terms.loc[noise, "allocation"]
    )
    categories = []
    for category, (visit, mission) in totals["categories"].items():
        group = terms.loc[terms.category == category]
        raw = rss(group.rss_candidate_mission_uas)
        terms.loc[group.index, "anchored_scenario_mission_uas"] = group.rss_candidate_mission_uas * mission / raw
        categories.append({
            "category": category, "printed_visit_uas": visit, "visit_row_rss_uas": rss(group.visit_uas),
            "printed_mission_uas": mission, "candidate_mission_uas": raw,
            "rss_printed_mission_rows_uas": rss(group.printed_mission_uas),
        })
    categories = pd.DataFrame(categories)
    export(terms, out, "C01-T01_budget_traceability")
    export(categories, out, "budget_category_reconciliation")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    i = np.arange(len(categories))
    ax.barh(i - .17, categories.printed_mission_uas, .32, label="Foldout category")
    ax.barh(i + .17, categories.candidate_mission_uas, .32, label="Visit rows / √N_eff, then RSS")
    ax.set(yticks=i, yticklabels=categories.category, xlabel="Mission contribution (µas)")
    ax.invert_yaxis()
    ax.legend()
    plot(fig, out, "C01-F01_budget_contributors")
    return terms, categories, totals


def temporal(out, visits):
    times = np.linspace(0, 3 * 365.25, visits)
    export(pd.DataFrame({"visit": np.arange(1, visits + 1), "elapsed_days": times}),
           out, "illustrative_schedule")
    # Equal weights and uniform cadence: C_ij depends only on lag for the exponential cases.
    # The summation counts each off-diagonal lag twice.
    rows = []
    for n in np.unique(np.r_[np.geomspace(1, visits, 105).astype(int), 1133, visits]):
        lag = np.arange(1, n)
        sizes = np.minimum(12, n - np.arange(0, n, 12))
        var = {"Independent": 1 / n, "Common offset": 1.0,
               "12-visit calibration blocks": np.dot(sizes, sizes) / n**2,
               "White + 10% RMS floor": .99 / n + .01}
        for tau_days in (.5, 2, 10, 30):
            var[f"Exponential {tau_days:g} d"] = (n + 2 * np.dot(
                n - lag, np.exp(-lag * (times[1] - times[0]) / tau_days)
            )) / n**2
        rows.extend({"visits": n, "model": name, "fraction_visit_rms": np.sqrt(value),
                     "n_eff": 1 / value} for name, value in var.items())
    curves = pd.DataFrame(rows)
    export(curves, out, "C01-T05_temporal_curves")
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, data in curves.groupby("model", sort=False):
        ax.loglog(data.visits, data.fraction_visit_rms, label=model)
    ax.set(xlabel="Visits at fixed illustrative cadence", ylabel="Scalar mean RMS / visit RMS")
    ax.legend(ncol=2)
    ax.grid(alpha=.25, which="both")
    plot(fig, out, "C01-F04_temporal_averaging")
    return curves[curves.visits == visits].set_index("model")


def margins(out, terms, categories, totals, temporal_models):
    req = totals["mission_requirement_uas"]
    base = terms.set_index("term").anchored_scenario_mission_uas
    detector = ["geometry", "flat", "nonlinearity"]
    cal = ["wfe", "geometry", "flat", "chromatic"]
    variance = rss(base) ** 2
    critical = []
    for term, n_eff in terms.set_index("term").n_eff.items():
        limit = 1 + (req**2 - variance) / base[term]**2
        critical.append({"term": term, "anchored_mission_uas": base[term],
                         "variance_share": base[term] ** 2 / variance,
                         "critical_multiplier_at_threshold": np.sqrt(limit),
                         "critical_n_eff_at_threshold": n_eff / limit})
    export(pd.DataFrame(critical), out, "margin_term_leverage")
    scenarios = []

    def add(name, values, floor=0.0, method="Category-anchored RSS", **metadata):
        mission = np.hypot(rss(values), floor)
        scenarios.append({"scenario": name, "method": method, "mission_uas": mission,
                          "margin_pct": 100 * (1 - mission / req), "extra_floor_uas": floor, **metadata})

    add("Displayed CBE", [totals["cbe_uas"]], method="Published rounded point")
    add("Displayed allocation", [totals["allocated_uas"]], method="Published rounded point")
    add("Category-anchored CBE", base)
    add("Direct RSS from visit and sample rows", terms.rss_candidate_mission_uas, method="Unanchored provisional RSS")
    add("Direct RSS of printed mission rows", terms.printed_mission_uas, method="Unanchored printed row RSS")
    add("Physical allocations, illustrative response", base * terms.set_index("term").illustrative_allocated_multiplier)
    factors = base.copy()
    factors[cal] *= 2
    add("Double selected calibration residuals", factors)
    factors = base.copy()
    factors[detector] *= 2
    add("Detector 4x fewer effective samples", factors)
    factors = base.copy()
    factors[cal] *= 2
    factors[detector] *= 2
    add("Double selected residuals, detector 4x fewer samples, 0.15 µas floor", factors, .15)
    add("0.25 µas added persistent floor", base, .25)
    add("0.25 µas floor on displayed allocation", [totals["allocated_uas"]], .25, "Published point plus independent floor")
    add("1133/2313 visits, proportional contraction of instrumental N_eff",
        base.where(terms.set_index("term").category == "Astrophysics",
                   base * np.sqrt(totals["assessment_visits"] / totals["required_visits"])))
    for calibration_days in (2, 10, 30):
        label = f"Exponential {calibration_days} d"
        alternative_count = temporal_models.loc[label, "n_eff"]
        adjusted = base.copy()
        # Reassign averaging for the shared detector class only, always replacing the
        # effective count used in the archived foldout rather than compounding it.
        adjusted[detector] *= np.sqrt(terms.set_index("term").loc[detector, "n_eff"] / alternative_count)
        add(f"Detector calibration terms use {label.lower()} covariance", adjusted,
            method="Category-anchored RSS on illustrative schedule", replacement_n_eff=alternative_count)
    export(pd.DataFrame(scenarios), out, "C01-T06_margin_scenarios")
    curves = []
    for factor in np.linspace(1, 5, 81):
        for name, varying in {
            "WFE": ["wfe"], "Geometry": ["geometry"], "Flat field": ["flat"],
            "Chromatic response": ["chromatic"], "Detection noise": ["detection_a", "detection_b"],
            "Detector correlation (√ loss in N_eff)": detector,
        }.items():
            varied = (factor**2 - 1) * rss(base[varying])**2
            curves.append((name, factor, np.sqrt(variance + varied)))
    curves = pd.DataFrame(curves, columns=["term", "multiplier", "mission_uas"])
    curves["margin_pct"] = 100 * (1 - curves.mission_uas / req)
    export(curves, out, "margin_one_at_a_time")
    floors = pd.DataFrame({"floor_uas": np.linspace(0, .55, 111)})
    for label, nominal in {"anchored_cbe": rss(base), "displayed_allocation": totals["allocated_uas"]}.items():
        floors[label + "_mission_uas"] = np.hypot(nominal, floors.floor_uas)
    export(floors, out, "margin_floor_curve")
    fig, (ax, ax_floor) = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, data in curves.groupby("term", sort=False):
        ax.plot(data.multiplier, data.mission_uas, label=name)
    ax_floor.plot(floors.floor_uas, floors.anchored_cbe_mission_uas, label="Category-anchored CBE")
    ax_floor.plot(floors.floor_uas, floors.displayed_allocation_mission_uas, label="Displayed allocation")
    for axis in (ax, ax_floor):
        axis.axhline(req, color="black", ls="--", label="Mission requirement")
        axis.legend(fontsize=8)
        axis.set_ylabel("Illustrative integrated RMS (µas)")
    ax.set_xlabel("Residual RMS multiplier")
    ax_floor.set_xlabel("Added independent persistent floor (µas)")
    plot(fig, out, "C01-F05_margin_sensitivity")
    audit = {
        "flight_visit_category_rss_uas": rss(categories.loc[categories.category != "Astrophysics", "printed_visit_uas"]),
        "flight_mission_category_rss_uas": rss(categories.loc[categories.category != "Astrophysics", "printed_mission_uas"]),
        "headline_astro_flight_rss_uas": rss([.24, totals["flight_mission_uas"]]),
        "added_floor_to_threshold_cbe_uas": np.sqrt(req**2 - variance),
        "added_floor_to_threshold_allocated_uas": np.sqrt(req**2 - totals["allocated_uas"]**2),
    }
    for label in ("cbe", "allocated"):
        for requirement in ("mission_requirement_uas", "foldout_display_requirement_uas"):
            audit[f"{label}_headline_implied_by_margin_with_{requirement}"] = (
                totals[requirement] * (1 - totals[f"{label}_margin_pct"] / 100)
            )
            audit[f"{label}_margin_pct_from_{requirement}"] = 100 * (1 - totals[label + "_uas"] / totals[requirement])
    (out / "budget_arithmetic.json").write_text(json.dumps(audit, indent=2) + "\n")


def calibration_examples(out):
    dryrun = Path("Results/full_fidelity_info_damped_detector_ke_projected_30min_v1_dryrun/model_split")
    bridge = HPC / "m2_hoke_canonical_bridge_0p5nm_center/model_split"
    optical = []
    for name, root in (("Combined-detector dry run", dryrun), ("M2 bridge", bridge)):
        path = root / "high_order_wfe/high_order_wfe_summary.json"
        data = json.loads(path.read_text())
        for mirror in ("primary", "secondary"):
            fields = data[mirror]
            optical.append({"case": name, "mirror": mirror, "source": str(path),
                            "map_mask": data["mask_policy"], "grid_size": data["npix"], **{
                                key: fields.get(key) for key in ("truth_full_rms_nm", "truth_high_order_rms_nm",
                                    "truth_inference_difference_rms_nm", "truth_seed", "knowledge_seed",
                                    "truth_map_hash", "knowledge_error_map_hash")
                            }})
    export(pd.DataFrame(optical), out, "realized_wfe_map_examples")
    path = dryrun / "detector_knowledge_error/detector_knowledge_error_provenance.json"
    detector = []
    data = json.loads(path.read_text())
    for layer in data["realized_map_summaries"]["inference"].values():
        for name, field in layer.items():
            detector.append({"case": "Combined-detector dry run", "field": name, "source": str(path),
                             "array_source": field["path"], "subseed": field["used_subseed"],
                             "shape": " × ".join(map(str, field["nominal"]["shape"])), **{
                                 f"{kind}_{metric}": field[kind][metric]
                                 for kind in ("nominal", "delta", "realized")
                                 for metric in ("mean", "rms", "std", "sha256")
                             }})
    export(pd.DataFrame(detector), out, "realized_detector_map_example")


def historical_figures(out, endpoints, groups):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    wfe = groups[groups.family == "Wavefront"]
    for index, (condition, data) in enumerate(wfe.groupby("condition")):
        data = data.sort_values("wfe_ke_nm_each_mirror")
        ax.errorbar(data.wfe_ke_nm_each_mirror * (1 + .07 * index), data.mean_signed_uas,
                    yerr=data.sample_sd_uas, fmt="o", capsize=4, label=condition)
        draws = endpoints[(endpoints.family == "Wavefront") & (endpoints.condition == condition)]
        ax.scatter(draws.ho_ke_nm * (1 + .07 * index), draws.final_sep_err_uas, alpha=.35, s=15)
    ax.axhline(0, color="0.4", lw=.8)
    ax.set(xscale="log", xlabel="Injected high-order OPD residual (nm RMS per mirror)",
           ylabel="5-minute signed separation endpoint (µas)")
    ax.legend(title="Low-order initialization\n(horizontal offsets for clarity)")
    plot(fig, out, "C01-F02_historical_wfe")

    fig, (ax, old) = plt.subplots(1, 2, figsize=(12, 4.5))
    det = groups[groups.family == "Detector"].sort_values(
        ["pixel_response_sigma_fractional", "pixel_offsets_sigma_pix"], na_position="first"
    )
    labels = ["Position\n0.1 mpix", "Position\n0.5 mpix", "Position\n1 mpix",
              "Combined\n0.3 nm init.", "Combined\n1 nm init."]
    x = np.arange(len(det))
    ax.errorbar(x, det.mean_signed_uas, yerr=det.sample_sd_uas, capsize=4, fmt="o", label="Mean ± sample SD")
    ax.scatter(x, det.mean_window_sigma_uas, marker="x", label="Final-window σ")
    ax.set(xticks=x, xticklabels=labels, ylabel="Error or σ (µas)", title="Five-minute time series")
    ax.tick_params(axis="x", labelsize=8)
    ax.axhline(0, color="0.4", lw=.8)
    ax.legend(fontsize=8)
    early = pd.read_csv(out / "early_detector_summary.csv")
    for family, subset in early.groupby("family"):
        amp = subset.pixel_offsets_configured_scale + subset.pixel_response_configured_scale
        use = amp > 0
        old.loglog(amp[use], subset.rmse_uas[use], marker="o", label=family)
    old.set(xlabel="Injected amplitude (pixel or fractional gain)", ylabel="Separation RMSE (µas)",
            title="Legacy noiseless static fits")
    old.legend(fontsize=8)
    plot(fig, out, "C01-F03_historical_detector")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("Results/proposal_response/C01_instrument_performance"))
    args = parser.parse_args()
    out = args.output
    endpoints, groups = campaign_tables(out)
    terms, categories, totals = budget_tables(out)
    temporal_models = temporal(out, totals["assessment_visits"])
    margins(out, terms, categories, totals, temporal_models)
    calibration_examples(out)
    historical_figures(out, endpoints, groups)


if __name__ == "__main__":
    main()
