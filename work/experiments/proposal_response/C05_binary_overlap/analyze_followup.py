"""Summarize the multi-angle Fisher grid and static noisy retrieval trials."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import yaml

from summarize import read_csv, write_csv

SCALE_KEY = "optics.plate_scale_as_per_pix"


def load_json(path):
    return json.loads(path.read_text())


def fisher_rows(root):
    manifest = load_json(root / "manifest.json")
    rows = []
    for index, (angle, separation) in enumerate(manifest["conditions"]):
        path = root / f"case_{index:03d}" / "summary.json"
        record = load_json(path) if path.is_file() else {}
        for name in ("A1", "A2", "A3", "A4"):
            info = record.get("information", {}).get(name, {})
            rows.append({
                "pa_deg": angle, "separation_as": separation, "set": name,
                "status": record.get("status", "missing"),
                "marginal_frame_uas": info.get("marginal_sigma_uas"),
                "marginal_static_uas": info.get("repeated_marginal_sigma_uas"),
                "posterior_static_uas": info.get("repeated_posterior_sigma_uas"),
                "scale_correlation": (info.get("separation_correlations") or {}).get(SCALE_KEY),
                "rank": info.get("rank"), "condition_number": info.get("condition_number"),
                "jacobian_s": record.get("truth_jacobian_s"), "wall_s": record.get("wall_s"),
                "reused_from": record.get("reused_from"), "artifact": str(path),
            })
    return add_relative_uncertainty(rows)


def add_relative_uncertainty(rows):
    references = {(r["set"], r["pa_deg"]): r["marginal_static_uas"]
                  for r in rows if r["separation_as"] == 16}
    for row in rows:
        ref = references.get((row["set"], row["pa_deg"]))
        value = row["marginal_static_uas"]
        row["relative_to_16as"] = value / ref if ref and value is not None else None
    return rows


def best_and_worst(rows, group_keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    output = []
    for group, members in sorted(groups.items()):
        entry = dict(zip(group_keys, group))
        entry["unavailable_marginals"] = sum(row["marginal_static_uas"] is None for row in members)
        for field in ("marginal_static_uas", "relative_to_16as", "scale_correlation", "rank", "condition_number"):
            good = [row for row in members if row[field] is not None]
            if not good:
                continue
            for label, pick in (("min", min), ("max", max)):
                endpoint = pick(good, key=lambda row: row[field])
                entry[f"{field}_{label}"] = endpoint[field]
                entry[f"{field}_{label}_pa_deg"] = endpoint["pa_deg"]
                entry[f"{field}_{label}_separation_as"] = endpoint["separation_as"]
        output.append(entry)
    return output


def plot_fisher(rows, output):
    grid = {(r["set"], r["separation_as"], r["pa_deg"]): r for r in rows}
    separations = sorted({r["separation_as"] for r in rows})
    angles = sorted({r["pa_deg"] for r in rows})

    def metric(name, field):
        return np.array([[grid[name, s, a][field] for s in separations] for a in angles], dtype=float)

    fig, axes = plt.subplots(2, figsize=(8.2, 7.1), sharex=True, layout="constrained")
    for ax, field, label in zip(axes, ("marginal_static_uas", "relative_to_16as"),
                                ("Marginal σ at static 1,800 s (µas)", "σ / σ at 16″, matched PA")):
        for name in ("A1", "A2", "A3", "A4"):
            matrix = metric(name, field)
            line, = ax.plot(separations, np.nanmedian(matrix, axis=0), "o-", label=name)
            ax.fill_between(separations, np.nanmin(matrix, axis=0), np.nanmax(matrix, axis=0),
                            color=line.get_color(), alpha=.18)
        ax.axvline(12.7, color="0.45", linestyle="--")
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4, frameon=False)
    axes[0].set_title("Alpha Cen photometry · median and min–max across sampled PAs")
    axes[1].axhline(1, color="0.45", linestyle=":")
    axes[1].set_xlabel("Injected separation (arcsec)")
    fig.savefig(output / "fisher_pa_envelopes.png", dpi=170)
    plt.close(fig)

    panels = [
        ("A2", "relative_to_16as", "A2 σ / σ at 16″"),
        ("A4", "marginal_static_uas", "A4 static σ (µas)"),
        ("A4", "relative_to_16as", "A4 σ / σ at 16″"),
        ("A4", "scale_correlation", "A4 separation–scale correlation"),
        ("A4", "condition_number", "A4 log₁₀ condition number"),
        ("A4", "rank", "A4 numerical rank"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 10.5), layout="constrained")
    for ax, (name, field, title) in zip(axes.flat, panels):
        matrix = metric(name, field)
        if field == "condition_number":
            matrix = np.log10(matrix)
        limits = {"vmin": -1, "vmax": 1} if field == "scale_correlation" else {}
        if field == "rank":
            limits = {"vmin": 0, "vmax": 23}
        artist = ax.imshow(matrix, origin="lower", aspect="auto", interpolation="nearest", **limits)
        ax.set(title=title, xticks=range(len(separations)), yticks=range(len(angles)),
               ylabel="Sampled PA (deg)", xlabel="Separation (arcsec)")
        ax.set_xticklabels([f"{s:g}" for s in separations], rotation=45)
        ax.set_yticklabels([f"{a:g}" for a in angles])
        fig.colorbar(artist, ax=ax)
    fig.savefig(output / "fisher_pa_heatmaps.png", dpi=170)
    plt.close(fig)


def trial_rows(roots):
    rows = []
    seen = set()
    configurations = {}
    for root in roots:
        manifest = load_json(root / "manifest.json")
        target = manifest.get("target", "ALPHA_CEN")
        registry_geometry = manifest.get("registry_geometry", False)
        model = yaml.safe_load((root / "resolved_config.yaml").read_text())
        model.pop("build_s")
        condition_model = (model, manifest["repeated_static_frames"], manifest["expected_noise"])
        for index, (angle, separation) in enumerate(manifest["conditions"]):
            group_key = target, registry_geometry, angle, separation
            if configurations.setdefault(group_key, condition_model) != condition_model:
                raise ValueError(f"Refusing to pool incompatible noisy fits at {group_key}.")
            for trial in manifest["trial_indices"]:
                key = (target, registry_geometry, angle, separation, manifest["noise_seed"], trial)
                if key in seen:
                    raise ValueError(f"Duplicate noisy trial: {key}")
                seen.add(key)
                path = root / f"case_{index:03d}" / f"trial_{trial:03d}" / "summary.json"
                case_summary = path.parents[1] / "summary.json"
                record = load_json(path) if path.is_file() else {"status": "missing"}
                if record["status"] == "missing" and case_summary.is_file():
                    case_record = load_json(case_summary)
                    if case_record["status"] == "failed":
                        record = {"status": "failed", "error": case_record["error"]}
                rows.append({
                    "target": target, "registry_geometry": registry_geometry,
                    "separation_as": separation, "pa_deg": angle, "trial": trial,
                    "seed": manifest["noise_seed"], "artifact": str(path),
                    **{k: v for k, v in record.items() if not isinstance(v, dict)},
                })
    return rows


def aggregate_trials(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["target"], row["registry_geometry"], row["separation_as"], row["pa_deg"])
        groups[key].append(row)
    result = []
    for (target, registry_geometry, separation, angle), trials in sorted(groups.items()):
        completed = [r for r in trials if r["status"] == "ok"]
        converged = [r for r in completed if r["convergence_criterion_met"]]
        record = {
            "target": target, "registry_geometry": registry_geometry, "separation_as": separation, "pa_deg": angle,
            "planned": len(trials), "completed": len(completed), "converged": len(converged),
            "nonconverged": len(completed) - len(converged),
            "failed": sum(r["status"] == "failed" for r in trials),
            "missing": sum(r["status"] == "missing" for r in trials),
        }
        if completed:
            errors = np.array([r["final_sep_error_uas"] for r in completed])
            sigma = np.median([r["predicted_sigma_uas"] for r in completed])
            scatter = np.std(errors, ddof=1) if len(completed) > 1 else None
            record.update(bias_uas=errors.mean(), empirical_sd_uas=scatter, rmse_uas=np.sqrt(np.mean(errors**2)),
                          median_abs_uas=np.median(np.abs(errors)), max_abs_uas=np.max(np.abs(errors)),
                          fisher_sigma_uas=sigma, sd_over_fisher=scatter/sigma if scatter is not None else None,
                          median_s=np.median([r["retrieval_s"] for r in completed]))
        result.append(record)
    return result


def plot_trials(rows, aggregate, output):
    controlled = [row for row in rows if row["status"] == "ok" and not row["registry_geometry"]]
    if not controlled:
        return
    groups = [row for row in aggregate if not row["registry_geometry"] and row["completed"]]
    figure, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for converged, label, color in [(True, "Converged endpoint", "#245e86"), (False, "Budget-limited endpoint", "#a44824")]:
        subset = [r for r in controlled if r["convergence_criterion_met"] == converged]
        if subset:
            ax.scatter([r["separation_as"] for r in subset], [r["final_sep_error_uas"] for r in subset],
                       alpha=.65, color=color, label=label)
    ax.errorbar([r["separation_as"] + .34 for r in groups], [r["bias_uas"] for r in groups],
                yerr=[r["fisher_sigma_uas"] for r in groups], fmt="D", capsize=3, color="black",
                label="Mean endpoint ± forecast σ")
    ax.axhline(0, color="0.5", ls=":")
    ax.set(title="A4 noisy static 1,800 s retrieval · Alpha Cen photometry",
           xlabel="Injected separation (arcsec)", ylabel="Signed final separation error (µas)")
    ax.legend(frameon=False)
    figure.savefig(output / "noisy_retrieval.png", dpi=170)
    plt.close(figure)


def long_pilots(output):
    source = Path("Results/hpc_imports/standard_family_refresh_20260722_134504/no_ke_standard")
    rows = read_csv(source / "family_separation_evolution_by_root.csv")
    chosen = []
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for token, label in (("actual15min", "Actual 15 min"), ("actual30min", "Actual 30 min")):
        series = sorted((row for row in rows if token in row["run_root"]),
                        key=lambda row: float(row["evolution_step"]))
        chosen.extend(series)
        ax.plot([float(row["evolution_step"]) * 30 / 60 for row in series],
                [float(row["sep_err_uas"]) for row in series], "o-", ms=2, label=label)
    ax.axhline(0, color="0.5", linestyle=":")
    ax.set(title="Two actual-duration Alpha Cen pilots · injected separation 9.765″",
           xlabel="Realized exposure (minutes)", ylabel="Signed separation error (µas)")
    ax.legend(frameon=False)
    fig.savefig(output / "historical_actual_pilots.png", dpi=170)
    plt.close(fig)
    write_csv(output / "historical_actual_pilots.csv", chosen)


def forward_cases(roots):
    for root in roots:
        manifest = load_json(root / "manifest.json")
        for index, _ in enumerate(manifest["conditions"]):
            path = root / f"case_{index:03d}" / "summary.json"
            yield path.parent, {"target": manifest.get("target", "ALPHA_CEN"),
                                "epoch": manifest.get("registry_reference_epoch"), **load_json(path)}


def target_montage(roots, output):
    cases = list(forward_cases(roots))
    write_csv(output / "target_forward.csv", [row for _, row in cases])
    fig, axes = plt.subplots(1, len(cases), figsize=(3.8 * len(cases), 4),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, (directory, row) in zip(axes[0], cases):
        with np.load(directory / "images.npz") as payload:
            image = payload["joint"]
        h, w = np.array(image.shape) * row["pixel_scale_as"] / 2
        artist = ax.imshow(image / image.max(), origin="lower", extent=(-w, w, -h, h),
                           norm=LogNorm(1e-5, 1), cmap="magma")
        ax.set(title=f'{row["target"]} · {row["separation_as"]:g}″ · {row["pa_deg"]:g}°',
               xlabel="Detector X (arcsec)")
    axes[0][0].set_ylabel("Detector Y (arcsec)")
    fig.colorbar(artist, ax=axes.ravel().tolist(), label="Detector counts / panel peak", shrink=.75)
    fig.suptitle("Registry epoch 2027.0 · Nominal SHERA detector")
    fig.savefig(output / "target_psfs.png", dpi=170)
    plt.close(fig)


def spectral_table(roots, output):
    rows = []
    for root in roots:
        config = yaml.safe_load((root / "resolved_config.yaml").read_text())
        for path in sorted(root.glob("case_*/summary.json")):
            row = load_json(path)
            for name, info in row.get("information", {}).items():
                if row["separation_as"] in (4.69, 16):
                    rows.append({
                        "samples": len(config["wavelengths_nm"]), "separation_as": row["separation_as"],
                        "pa_deg": row["pa_deg"], "set": name,
                        "sigma_static_uas": info["repeated_marginal_sigma_uas"],
                        "wall_s": row["wall_s"], "artifact": str(path),
                    })
    write_csv(output / "spectral_check.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fisher", type=Path)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--noisy", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-forward", type=Path, nargs="+")
    parser.add_argument("--field-check", type=Path)
    parser.add_argument("--spectral", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.target_forward:
        target_montage(args.target_forward, args.output)
    if args.field_check:
        write_csv(args.output / "field_check.csv", [r for _, r in forward_cases([args.field_check])])
    if args.spectral:
        spectral_table(args.spectral, args.output)
    if args.history:
        long_pilots(args.output)
    if args.fisher:
        rows = fisher_rows(args.fisher)
        write_csv(args.output / "fisher_grid.csv", rows)
        write_csv(args.output / "fisher_extrema.csv", best_and_worst(rows, ("set",)))
        write_csv(args.output / "fisher_pa_envelopes.csv", best_and_worst(rows, ("set", "separation_as")))
        plot_fisher(rows, args.output)
    if args.noisy:
        rows = trial_rows(args.noisy)
        aggregate = aggregate_trials(rows)
        write_csv(args.output / "noisy_trials.csv", rows)
        write_csv(args.output / "noisy_aggregate.csv", aggregate)
        plot_trials(rows, aggregate, args.output)


if __name__ == "__main__":
    main()
