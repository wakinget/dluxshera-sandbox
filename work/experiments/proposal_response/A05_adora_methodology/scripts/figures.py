"""Create review figures from the saved numerical products."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LogNorm
from matplotlib.patches import Circle
import numpy as np

from analyze import DISPLAY_ORDER, SHORT, UNITS, write_csv, write_json

C05 = Path("Results/binary_overlap_study")
HISTORY = Path("Results/hpc_imports/standard_family_refresh_20260722_134504/no_ke_standard")
COLORS = {"dp": "#235c78", "no_dp": "#a55032"}
TITLES = {"dp": "Diffractive pupil", "no_dp": "Phase-neutral pupil"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def save(fig, output, stem):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=160)
    plt.close(fig)


def extent(data):
    x, y = data["x_as"], data["y_as"]
    half = (x[1] - x[0]) / 2
    return x[0] - half, x[-1] + half, y[0] - half, y[-1] + half


def image(ax, values, limits, **kwargs):
    return ax.imshow(values, extent=limits, origin="lower", interpolation="nearest", **kwargs)


def signed(ax, values, limits, cap, width):
    return image(ax, values, limits, cmap="RdBu_r",
                 norm=AsinhNorm(linear_width=width, vmin=-cap, vmax=cap))


def atlas(dp, output):
    limits = extent(dp)
    for weighted in (False, True):
        key = "jacobian_weighted" if weighted else "jacobian_raw"
        grid = dp[key] * dp["scales"]
        group_rows = [DISPLAY_ORDER[:7], list(range(7, 15)), list(range(15, 23))]
        peak = np.max(np.abs(grid))
        cap = peak if weighted else np.quantile(np.abs(grid), 0.9999)
        fig, axs = plt.subplots(3, 8, figsize=(15, 7.4), sharex=True, sharey=True, layout="constrained")
        for row, indices in enumerate(group_rows):
            for column, i in enumerate(indices):
                ax = axs[row, column]
                panel = signed(ax, grid[..., i], limits, cap, cap / 200)
                ax.set_title(f"{SHORT[i]}\n{dp['scales'][i]:.2g} {UNITS[i]}", fontsize=9)
                ax.set_xticks([-10, 0, 10])
                ax.set_yticks([-10, 0, 10])
            axs[row, 0].set_ylabel("Detector Y (arcsec)")
        ax = axs[0, -1]
        image(ax, dp["model"], limits, cmap="magma", norm=LogNorm(vmin=0.25, vmax=dp["model"].max()))
        ax.set_title("Expected image", fontsize=9)
        for ax in axs[-1]:
            ax.set_xlabel("Detector X (arcsec)")
        measure = "ΔI / √variance" if weighted else "ΔI (electrons/pixel)"
        fig.colorbar(panel, ax=axs, shrink=0.85, label=f"{measure} · common asinh stretch",
                     extend="neither" if weighted else "both")
        fig.suptitle("A05-F01   Alpha Cen · 9.765″ / 14.508° · 23 local signatures per stated step")
        save(fig, output, "A05-F01_weighted_atlas" if weighted else "A05-F01_scaled_atlas")

    fig, axs = plt.subplots(2, 4, figsize=(10.9, 5.8), sharex=True, sharey=True, layout="constrained")
    ax = axs.flat[0]
    image(ax, dp["model"], limits, cmap="magma", norm=LogNorm(vmin=0.25, vmax=dp["model"].max()))
    ax.set_title("Expected binary image")
    ax.set_xticks([-10, 0, 10])
    ax.set_yticks([-10, 0, 10])
    for component, (x, y) in zip(("A", "B"), dp["positions_as"]):
        ax.add_patch(Circle((x, y), 0.6, fill=False, ec="white", lw=0.7))
        ax.text(x + 0.9, y + 0.8, component, color="white", weight="bold")
    # Y is the larger projected displacement. Z7 probes the major M1/M2 coma trade-off.
    panels = (0, 6, 2, 3, 5, 10, 18)
    steps = ("100 µas", "100 ppm", "1 mas", "0.0001°", "100 ppm", "1 nm", "1 nm")
    for ax, i, step in zip(list(axs.flat)[1:], panels, steps):
        values = dp["jacobian_weighted"][..., i] * dp["scales"][i]
        peak = np.max(np.abs(values))
        im = signed(ax, values / peak, limits, 1, 0.025)
        ax.set_title(f"{SHORT[i]} · {step}\nPeak {peak:.2g}σ")
    for ax in axs[:, 0]:
        ax.set_ylabel("Detector Y (arcsec)")
    for ax in axs[-1]:
        ax.set_xlabel("Detector X (arcsec)")
    fig.colorbar(im, ax=axs, shrink=0.84, ticks=[-1, -0.1, -0.01, 0, 0.01, 0.1, 1],
                 label="Fraction of panel peak · asinh stretch")
    fig.suptitle("A05-F01   Alpha Cen · signed noise-weighted image response")
    save(fig, output, "A05-F01_compact")


def heat(ax, values, title, detailed=True):
    idx = DISPLAY_ORDER
    panel = ax.imshow(values[np.ix_(idx, idx)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    for stop in (1.5, 3.5, 5.5, 6.5, 14.5):
        ax.axhline(stop, color="#272727", lw=0.45, alpha=0.5)
        ax.axvline(stop, color="#272727", lw=0.45, alpha=0.5)
    if detailed:
        labels = [SHORT[i] for i in idx]
        ax.set_xticks(range(len(idx)), labels, rotation=65, ha="right", fontsize=7)
        ax.set_yticks(range(len(idx)), labels, fontsize=7)
    else:
        ax.set_xticks([0.5, 2.5, 4.5, 6, 10.5, 18.5], ["Astro", "Reg.", "Flux", "Scale", "M1", "M2"],
                      fontsize=8, rotation=25)
        ax.set_yticks([0.5, 2.5, 4.5, 6, 10.5, 18.5], ["Astro", "Reg.", "Flux", "Scale", "M1", "M2"], fontsize=8)
    ax.set_title(title)
    return panel


def degeneracy(fims, output):
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 10.3), layout="constrained")
    for row, (name, data) in enumerate(fims.items()):
        for col, (key, label) in enumerate([
            ("coupling", "Likelihood Fisher coupling"),
            ("correlation", "Marginal likelihood correlation"),
            ("A4_prior_correlation_1800s", "Prior-informed correlation (1,800 s)"),
        ]):
            if key in data:
                panel = heat(axs[row, col], data[key], f"{TITLES[name]} · {label}")
            else:
                axs[row, col].set_title(label + " unavailable at adopted rank cutoff")
                axs[row, col].axis("off")
    fig.colorbar(panel, ax=axs, shrink=0.8, label="Signed coefficient")
    fig.suptitle("A05-F02   Local parameter coupling and estimation correlation · Alpha Cen")
    save(fig, output, "A05-F02_degeneracy")


def pupil_comparison(data, fims, rows, output):
    fig, axs = plt.subplots(2, 3, figsize=(12.6, 8.0), layout="constrained")
    limits = extent(data["dp"])
    intensity = LogNorm(vmin=0.25, vmax=max(d["model"].max() for d in data.values()))
    for (name, values), ax, matrix in zip(data.items(), axs[0, :2], axs[1, :2]):
        panel = image(ax, values["model"], limits, cmap="magma", norm=intensity)
        ax.set(title=TITLES[name], xlabel="Detector X (arcsec)", ylabel="Detector Y (arcsec)")
        coupling_panel = heat(matrix, fims[name]["coupling"], f"{TITLES[name]} · Fisher coupling", detailed=False)
    fig.colorbar(panel, ax=axs[0, :2], label="Model electrons / 50 ms / pixel", shrink=0.72)
    fig.colorbar(coupling_panel, ax=axs[1, :2], label="Signature cosine", shrink=0.72, ticks=[-1, 0, 1])
    ax = axs[0, 2]
    for name in data:
        subset = [row for row in rows if row["pupil"] == name]
        ax.plot([row["active_set"] for row in subset],
                [float(row["sep_marg_static_1800s_uas"] or "nan") for row in subset],
                "o-", color=COLORS[name], label=TITLES[name])
    ax.set(ylim=(0.4, 3.75), ylabel="Marginal separation σ (µas)", title="Static 1,800 s likelihood forecast")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1, 2]
    for name, fim in fims.items():
        ax.semilogy(np.arange(1, 24), fim["eigenvalues_scaled"][::-1], ".-", color=COLORS[name])
    ax.set(xlabel="Mode (strong to weak)", ylabel="Scaled Fisher eigenvalue / frame",
           title="Joint A4 information")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("A05-F03   Same Alpha Cen incident flux · removal of M1 pupil phase")
    save(fig, output, "A05-F03_pupil_comparison")


def modes(fims, output):
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.6), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1.9]})
    for row, (name, fim) in enumerate(fims.items()):
        values = fim["eigenvalues_scaled"]
        vectors = fim["eigenvectors_scaled"]
        ax = axs[row, 0]
        ax.semilogy(np.arange(1, 24), values, ".-", color=COLORS[name], label="Scaled spectrum")
        ax.axhline(values[-1] * 1e-10, c="0.4", ls=":", label="Rank cutoff")
        ax.set(title=TITLES[name], xlabel="Mode rank (weak to strong)", ylabel="Information per frame")
        ax.legend(frameon=False)
        ax = axs[row, 1]
        fractions = fim.get("separation_variance_fraction_by_mode", np.zeros(len(values)))
        chosen = sorted({0, 1, 2, 3, 4, 5, 20, 21, 22, *np.argsort(fractions)[-2:]})
        panel = ax.imshow(vectors[np.ix_(DISPLAY_ORDER, chosen)].T, aspect="auto", cmap="RdBu_r",
                          vmin=-1, vmax=1)
        ax.set_xticks(range(23), [SHORT[i] for i in DISPLAY_ORDER], rotation=55, ha="right", fontsize=8)
        ax.set_yticks(range(len(chosen)), [f"{i+1}  ({values[i]:.2g})" + (" *" if fractions[i] > 0.10 else "")
                                         for i in chosen], fontsize=8)
        ax.set(ylabel="Mode rank (eigenvalue)", title="Scaled eigenvectors · * >10% of separation variance")
    fig.colorbar(panel, ax=axs[:, 1], label="Signed loading", shrink=0.8)
    fig.suptitle("A05-F04   Joint A4 Fisher modes · common physical scales")
    save(fig, output, "A05-F04_eigenmodes")


def field_information(data, fims, output):
    fig, axs = plt.subplots(2, 2, figsize=(8.5, 7.8), layout="constrained", sharex=True, sharey=True)
    keys = ("marginalized_separation_image_scaled", "marginalized_plate_scale_image_scaled")
    for col, (key, label) in enumerate(zip(keys, ("Separation · 100 µas", "Plate scale · 100 ppm"))):
        max_abs = max(np.max(np.abs(fim[key])) for fim in fims.values())
        for row, (name, fim) in enumerate(fims.items()):
            ax = axs[row, col]
            im = signed(ax, fim[key], extent(data[name]), max_abs, max_abs / 100)
            ax.set_title(f"{TITLES[name]} · {label}", fontsize=10)
            ax.set_xticks([-10, 0, 10])
            ax.set_yticks([-10, 0, 10])
            for x, y in data["dp"]["positions_as"]:
                ax.add_patch(Circle((x, y), 2, fill=False, ec="0.25", lw=0.55, ls=":"))
        fig.colorbar(im, ax=axs[:, col], shrink=0.86, label="ΔI / √variance")
    for ax in axs[:, 0]:
        ax.set_ylabel("Detector Y (arcsec)")
    for ax in axs[-1]:
        ax.set_xlabel("Detector X (arcsec)")
    fig.suptitle("A05-F03   Spatial information after projecting out the other 22 signatures")
    save(fig, output, "A05-F03_field_information")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def retrieval(output, figures):
    output.mkdir(exist_ok=True)
    archived = C05 / "followup_review/historical_actual_pilots.csv"
    slow_path = HISTORY / "family_slow_parameter_evolution_by_root.csv"
    archived_rows = read_csv(archived)
    slow_rows = [row for row in read_csv(slow_path)
                 if any(token in row["run_root"] for token in ("actual15min", "actual30min"))]
    write_csv(output / "pilot_slow_parameters.csv", slow_rows)
    final_path = HISTORY / "family_actual_final_by_root.csv"
    final_rows = [row for row in read_csv(final_path)
                  if any(token in row["run_root"] for token in ("actual15min", "actual30min"))]
    write_csv(output / "pilot_actual_final.csv", final_rows)
    fig, axs = plt.subplots(3, 1, figsize=(8.2, 7.4), sharex=True, layout="constrained")
    joined = []
    for token, label, color in (("actual15min", "15 min pilot", "#235c78"),
                                 ("actual30min", "30 min pilot", "#a55032")):
        series = sorted((row for row in archived_rows if token in row["run_root"]),
                        key=lambda row: float(row["evolution_step"]))
        for row in series:
            step = int(float(row["evolution_step"]))
            slow = [sample for sample in slow_rows if sample["run_root"] == row["run_root"]
                    and float(sample["evolution_step"]) == step]
            scale, = [float(sample["err"]) for sample in slow if sample["parameter_group"] == "plate_scale"]
            m1 = [float(sample["err"]) for sample in slow if sample["parameter_group"] == "m1_zernike"]
            m2 = [float(sample["err"]) for sample in slow if sample["parameter_group"] == "m2_zernike"]
            if len(m1) != 8 or len(m2) != 8:
                raise ValueError("Expected both complete eight-coefficient mirror vectors.")
            joined.append(dict(duration=label, window=step, elapsed_min=step * 0.5,
                               separation_error_uas=float(row["sep_err_uas"]), plate_scale_error_ppm=scale,
                               m1_coefficient_rms_nm=np.sqrt(np.mean(np.square(m1))),
                               m2_coefficient_rms_nm=np.sqrt(np.mean(np.square(m2))), run_root=row["run_root"]))
        selected = [row for row in joined if row["duration"] == label]
        time = [row["elapsed_min"] for row in selected]
        for ax, key in zip(axs, ("separation_error_uas", "plate_scale_error_ppm", "m1_coefficient_rms_nm")):
            ax.plot(time, [row[key] for row in selected], color=color,
                    label=label if ax is not axs[2] else f"{label} · M1")
        axs[2].plot(time, [row["m2_coefficient_rms_nm"] for row in selected], "--",
                    color=color, label=f"{label} · M2")
    write_csv(output / "pilot_convergence.csv", joined)
    for ax, ylabel in zip(axs, ("Separation error (µas)", "Plate scale error (ppm)", "Coefficient RMS (nm)")):
        ax.axhline(0, c="0.6", lw=0.7)
        ax.set_ylabel(ylabel)
    axs[0].legend(frameon=False)
    axs[2].legend(frameon=False, ncol=2, fontsize=8)
    axs[2].set_xlabel("Realized exposure (min) · 30 s update windows")
    fig.suptitle("A05-F05   Alpha Cen observation-level retrieval · truth-conditioned registration")
    save(fig, figures, "A05-F05_observation_retrieval")
    sources = {
        "historical_pilot_separation": archived, "historical_pilot_slow_state": slow_path,
        "historical_pilot_actual_final": final_path,
        "historical_target_summary": C05 / "review/historical_retrieval_summary.csv",
        "historical_target_draws": C05 / "review/historical_draws.csv",
        "controlled_noisy_trials": C05 / "followup_review/noisy_trials.csv",
        "controlled_noisy_summary": C05 / "followup_review/noisy_aggregate.csv",
        "controlled_noiseless_summary": C05 / "review/retrieval_results.csv",
        "native_alpha_cen_summary": C05 / "target_ALPHA_CEN_noisy/case_000/trial_000/summary.json",
        "native_alpha_cen_convergence": C05 / "target_ALPHA_CEN_noisy/case_000/trial_000/retrieval.npz",
    }
    for name, path in list(sources.items())[3:]:
        shutil.copyfile(path, output / (name + path.suffix))
    write_json(output / "sources.json", {key: str(path) for key, path in sources.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    output = args.output
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    data, fims = {}, {}
    for name in TITLES:
        with np.load(output / f"jacobians/{name}/image_jacobian.npz") as bundle:
            fields = ("model", "x_as", "y_as") if name == "no_dp" else bundle.files
            data[name] = {field: bundle[field] for field in fields}
        with np.load(output / f"fisher/{name}.npz") as bundle:
            fims[name] = dict(bundle)
    atlas(data["dp"], figures)
    degeneracy(fims, figures)
    pupil_comparison(data, fims, read_csv(output / "fisher/nested_uncertainties.csv"), figures)
    field_information(data, fims, figures)
    modes(fims, figures)
    retrieval(output / "retrieval", figures)
    write_json(figures / "manifest.json", {"command_argv": [sys.executable, *sys.argv],
                                         "wall_s": perf_counter() - started})


if __name__ == "__main__":
    main()
