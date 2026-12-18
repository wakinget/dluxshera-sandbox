"""Join existing campaign metrics to injected truth and plot completed local cases."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from dluxshera.components.sources import TARGET_SPECS

FAMILY = Path("Results/hpc_imports/standard_family_refresh_20260722_134504/target_registry_standard")
REVIEW_REFERENCE = 12.7
REFERENCE = 16.0


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def history(output):
    by_draw = read_csv(FAMILY / "family_actual_final_by_root.csv")
    fields = {
        (row["run_root"], row["parameter_label"]): row
        for row in read_csv(FAMILY / "family_slow_parameter_by_root.csv")
    }
    draw_truth = []
    for row in by_draw:
        root = row["run_root"]
        separation = fields[root, "source.separation_as"]
        if separation["unit"] != "uas":
            raise ValueError(f"Unexpected historical separation unit: {separation['unit']}")
        if not np.isclose(float(separation["final_err"]), float(row["final_sep_err_uas"]), atol=1e-7):
            raise ValueError(f"Published separation error differs from slow parameter table: {root}")
        draw_truth.append({
            **row, "realized_separation_as": float(separation["truth_value"]) / 1e6,
            "campaign_truth_log10_flux": float(fields[root, "source.log_flux_total"]["truth_value"]),
            "campaign_truth_contrast_a_to_b": float(fields[root, "source.contrast"]["truth_value"]),
        })
    write_csv(output / "historical_draws.csv", draw_truth)
    registry = []
    summary = []
    for group in read_csv(FAMILY / "family_actual_final_by_group.csv"):
        target = group["target"]
        if target == "pooled":
            continue
        spec = TARGET_SPECS[target]
        draws = [row for row in draw_truth if row["target"] == target]
        good = [row for row in draws if row["metric_status"] == "ok"]
        errors = np.array([float(row["final_sep_err_uas"]) for row in good])
        initial = np.array([float(row["initial_sep_err_uas"]) for row in good])
        separations = {row["realized_separation_as"] for row in good}
        assert len(separations) == 1 and len(good) == int(group["N"])
        separation = separations.pop()
        registry.append({
            "target": target, "display_name": spec.display_name,
            "component_a": spec.component_labels[0], "component_b": spec.component_labels[1],
            "reference_epoch": spec.reference_epoch, "nominal_separation_as": spec.nominal_separation_as,
            "nominal_pa_deg": spec.nominal_position_angle_deg, "vmag_a": spec.vmag_a, "vmag_b": spec.vmag_b,
            "spectral_type_a": spec.spectral_type_a, "spectral_type_b": spec.spectral_type_b,
            "sed_a": spec.sed_a_file, "sed_b": spec.sed_b_file, "nominal_v_contrast_a_to_b": spec.nominal_contrast,
            "realized_separation_as": separation,
            "separation_override_as": separation - spec.nominal_separation_as,
            "campaign_truth_contrast_a_to_b": good[0]["campaign_truth_contrast_a_to_b"],
            "campaign_truth_log10_flux": good[0]["campaign_truth_log10_flux"],
            "campaign_truth_linear_flux_50ms": 10**good[0]["campaign_truth_log10_flux"],
            "campaign_frame_pa_deg": "", "mission_min_separation_as": "",
            "mission_max_separation_as": "", "target_requirement_uas": "",
        })
        summary.append({
            **group, "campaign": good[0]["campaign_label"], "realized_separation_as": separation,
            "nominal_pa_deg": spec.nominal_position_angle_deg,
            "overlap_reference_regime": "below_12.7as" if separation < REVIEW_REFERENCE else "above_12.7as",
            "completed": len(good), "failed": len(draws) - len(good),
            "realized_exposure_s": 300, "projected_duration_s": 1800, "projected_sigma_uas": "",
            "phi_ref": "truth_when_available (prescription)",
            "knowledge_errors": "matched high-order WFE and detector (prescription)",
            "rmse_final_sep_err_uas": float(np.sqrt(np.mean(errors**2))),
            "median_initial_abs_sep_err_uas": float(np.median(np.abs(initial))),
            "n_abs_error_improved": int(np.sum(np.abs(errors) < np.abs(initial))),
            "source_artifact": str(FAMILY / "family_actual_final_by_root.csv"),
            "truth_artifact": str(FAMILY / "family_slow_parameter_by_root.csv"),
        })
    write_csv(output / "target_registry_summary.csv", registry)
    write_csv(output / "historical_retrieval_summary.csv", summary)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    label_heights = {"XI_BOO": 470, "36_OPH": 245, "70_OPH": 470, "ALPHA_CEN": 320}
    for row in sorted(summary, key=lambda item: item["realized_separation_as"]):
        sep = row["realized_separation_as"]
        color = "#9a451e" if sep < REVIEW_REFERENCE else "#27638b"
        errors = [float(draw["final_abs_sep_err_uas"]) for draw in draw_truth
                  if draw["target"] == row["target"] and draw["metric_status"] == "ok"]
        ax.scatter([sep] * len(errors), errors, color=color, alpha=.55, s=19)
        median = float(row["median_abs_final_sep_err_uas"])
        ax.scatter(sep, median, color=color, edgecolor="white", marker="D", zorder=3, s=57)
        target = row["target"]
        ax.annotate(target.replace("_", " "), (sep, label_heights.get(target, 470)),
                    ha="center", fontsize=8)
    ax.axvline(REVIEW_REFERENCE, color="0.5", ls="--", label='12.7″ reviewer reference')
    ax.set(xlabel="Injected separation (arcsec)", ylabel="Absolute final separation error (µas)",
           ylim=(.8, 720), yscale="log", title="Seven-target ADORA retrievals · 300 s realized per draw")
    ax.scatter([], [], marker="D", color="0.3", s=40, label="Median across 10 draws")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(output / "historical_retrieval.png", dpi=180)
    plt.close(fig)


def cases(root):
    return [(p.parent, json.loads(p.read_text())) for p in sorted(root.glob("case_*/summary.json"))]


def forward(root, output):
    rows = cases(root)
    write_csv(output / "forward_model_summary.csv", [row for _, row in rows])
    first_pa = rows[0][1]["pa_deg"]
    picked = [(p, row) for p, row in rows
              if row["status"] == "ok" and row["pa_deg"] == first_pa and row["separation_as"] in {2., 4.69, 8., 16.}]
    picked.sort(key=lambda pair: pair[1]["separation_as"])
    if not picked:
        return
    fig, axes = plt.subplots(1, len(picked), figsize=(3.1 * len(picked), 3.8),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax, (path, row) in zip(axes[0], picked):
        with np.load(path / "images.npz") as payload:
            image = payload["joint"]
        h, w = np.array(image.shape) * row["pixel_scale_as"] / 2
        artist = ax.imshow(image, origin="lower", extent=(-w, w, -h, h), interpolation="nearest",
                           norm=LogNorm(1, 1e5), cmap="magma")
        ax.set(title=f'{row["separation_as"]:g}″ · O = {row["overlap_coefficient"]:.2f}', xlabel="Detector X (arcsec)")
    axes[0][0].set_ylabel("Detector Y (arcsec)")
    fig.colorbar(artist, ax=axes.ravel().tolist(), shrink=.73, label="Expected counts per pixel / 50 ms")
    command = json.loads((root / "manifest.json").read_text())["command_argv"]
    target = command[command.index("--target") + 1] if "--target" in command else "ALPHA_CEN"
    display_name = TARGET_SPECS[target.upper()].display_name
    fig.suptitle(f"{display_name} photometry · PA {first_pa:g}° · centered midpoint")
    fig.savefig(output / "binary_psf_montage.png", dpi=180)
    plt.close(fig)


def fisher(root, output):
    inputs = cases(root)
    rows = [
        {"separation_as": row["separation_as"], "pa_deg": row["pa_deg"], "parameter_set": name,
         "truth_jacobian_s": row["truth_jacobian_s"], "separation_fd_relative_error": row["separation_fd_relative_error"],
         **{key: value for key, value in diagnostics.items() if not isinstance(value, (dict, list))}}
        for _, row in inputs for name, diagnostics in row.get("information", {}).items()
    ]
    references = {(row["pa_deg"], row["parameter_set"]): row["marginal_sigma_uas"]
                  for row in rows if row["separation_as"] == REFERENCE}
    for row in rows:
        ref = references.get((row["pa_deg"], row["parameter_set"]))
        sigma = row["marginal_sigma_uas"]
        row["marginal_degradation_vs_16as"] = sigma/ref if sigma is not None and ref else None
    write_csv(output / "fisher_results.csv", rows)
    if not rows:
        return
    manifest = json.loads((root / "manifest.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, layout="constrained")
    first_pa = rows[0]["pa_deg"]
    for name in sorted({row["parameter_set"] for row in rows}):
        results = sorted((row for row in rows if row["parameter_set"] == name and row["pa_deg"] == first_pa),
                         key=lambda row: row["separation_as"])
        x = [row["separation_as"] for row in results]
        axes[0].plot(x, [row["repeated_marginal_sigma_uas"] for row in results], "o-", label=name)
        axes[1].plot(x, [row["marginal_degradation_vs_16as"] for row in results], "o-")
    for ax in axes:
        ax.axvline(REVIEW_REFERENCE, color="0.5", ls="--")
        ax.grid(alpha=.17)
    lower, upper = min(row["separation_as"] for row in rows), max(row["separation_as"] for row in rows)
    targets = [spec.nominal_separation_as for spec in TARGET_SPECS.values()
               if lower <= spec.nominal_separation_as <= upper]
    axes[0].plot(targets, [0.05] * len(targets), "|", color="0.4", markersize=8,
                 transform=axes[0].get_xaxis_transform(), label="Registry separations in range")
    axes[0].legend(frameon=False, ncol=3)
    axes[0].set_ylabel("Likelihood-only σ(separation) (µas)")
    axes[1].axhline(1, color="0.5", ls=":")
    axes[1].set(xlabel="Injected separation (arcsec)", ylabel="σ / σ at 16″")
    frames = manifest["repeated_static_frames"]
    axes[0].set_title(f"Static Gaussian Fisher forecast · {frames:,} × 50 ms · PA {first_pa:g}°")
    fig.savefig(output / "fisher_precision.png", dpi=180)
    plt.close(fig)


def retrieval(roots, output):
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    for root in roots:
        for path, row in cases(root):
            name = max(row.get("information", {}), default=None)
            rows.append({
                "run": root.name, "parameter_set": name, "case": str(path),
                **{k: v for k, v in row.items() if not isinstance(v, (list, dict))},
            })
            if row["status"] != "ok":
                continue
            with np.load(path / "retrieval.npz") as payload:
                error = payload["separation_error_uas"]
            ax.plot(np.arange(error.size), np.abs(error), ".-", label=f'{name} · {row["separation_as"]:g}″')
    ax.set(xlabel="Optimizer update", ylabel="Absolute separation error (µas)", yscale="log",
           title="Noiseless matched-model recovery from +100 µas")
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output / "noiseless_convergence.png", dpi=180)
    plt.close(fig)
    write_csv(output / "retrieval_results.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--forward", type=Path)
    parser.add_argument("--fisher", type=Path)
    parser.add_argument("--retrieval", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    history(args.output)
    if args.forward:
        forward(args.forward, args.output)
    if args.fisher:
        fisher(args.fisher, args.output)
    if args.retrieval:
        retrieval(args.retrieval, args.output)


if __name__ == "__main__":
    main()
