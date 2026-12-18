"""Assemble the C05 tables and standalone figures from completed case manifests."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", "/tmp/c05-mpl")
sys.path.insert(0, str(HERE.parents[1] / "response_figures"))
from style import COLORS, DPI, RC

import matplotlib.pyplot as plt

MODES = ("A1", "A2", "A3", "A4")
SEP = "Binary separation (arcsec)"
ABS = "Separation uncertainty (µas, 30 min)"
GAMMA = "Uncertainty / photon-labeled uncertainty"


def read(path):
    return json.loads(path.read_text())


def plot_modes(ax, df, col, modes=MODES, **kwargs):
    for mode in modes:
        ax.plot(df.separation_as, df[col.format(mode=mode)], "o-",
                color=COLORS[MODES.index(mode)], label=mode, **kwargs)
    ax.legend()


def reference(ax):
    ax.axhline(1, color="0.45", linestyle=":", linewidth=1)


def save(fig, output, name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.20)
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"C05_{name}.{ext}", dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("Results/binary_overlap_study/reconciliation"))
    parser.add_argument("--pupil", type=int, default=512)
    args = parser.parse_args()
    output = args.output
    sweep_path = output / f"sweep_{args.pupil}_manifest.json"
    target_path = output / "targets_manifest.json"
    sweep = pd.DataFrame(read(sweep_path)["rows"])
    targets = pd.DataFrame(read(target_path)["rows"])
    alpha = targets.set_index("target").loc["ALPHA_CEN"]
    for mode in MODES:
        for state in ("native", "equal"):
            col = f"{state}_{mode}_uas"
            targets[f"{state}_{mode}_relative_alpha"] = targets[col] / alpha[col]
        for state in ("overlap", "isolated"):
            col = f"{state}_{mode}_sigma_uas"
            for _, rows in sweep.groupby(["group", "contrast_a_to_b"]):
                wide = rows.loc[rows.separation_as.eq(16), col].item()
                sweep.loc[rows.index, f"{state}_{mode}_relative_wide"] = rows[col] / wide
    sweep.to_csv(output / "controlled_fisher.csv", index=False)
    archive = output.parent / "review/historical_retrieval_summary.csv"
    if archive.exists():
        metrics = ["completed", "realized_exposure_s", "mean_final_sep_err_uas",
                   "std_final_sep_err_uas", "median_abs_final_sep_err_uas", "rmse_final_sep_err_uas"]
        observed = pd.read_csv(archive, usecols=["target", *metrics])
        observed = observed.rename(columns={name: f"archived_{name}" for name in metrics})
        targets = targets.merge(observed, on="target", how="left", validate="one_to_one")
    targets.to_csv(output / "science_targets.csv", index=False)
    check_path = output / "check_256_manifest.json"
    if check_path.exists():
        check = pd.DataFrame(read(check_path)["rows"])
        joined = check.merge(sweep, on=["group", "separation_as", "contrast_a_to_b"],
                             suffixes=("_256", "_principal"))
        joined.to_csv(output / "pupil_checks.csv", index=False)

    native = sweep[sweep.group.eq("alpha")]
    ratio = sweep[sweep.group.eq("historical_ratio")]
    contrast = sweep[sweep.group.eq("contrast")]
    historical_path = output / "historical_points.csv"
    historical = pd.read_csv(historical_path) if historical_path.exists() else None
    if historical is not None:
        historical = historical.copy()
        historical["model_separation_as"] = [
            ratio.loc[(ratio.separation_as - x).abs().idxmin(), "separation_as"]
            for x in historical.separation_as
        ]
        matched = historical.merge(
            ratio[["separation_as", *(f"gamma_{mode}" for mode in MODES)]],
            left_on="model_separation_as", right_on="separation_as",
            suffixes=("", "_grid"), validate="one_to_one",
        )
        matched["separation_offset_as"] = matched.model_separation_as - matched.separation_as
        matched.to_csv(output / "historical_comparison.csv", index=False)
    with plt.rc_context(RC | {"font.sans-serif": ["DejaVu Sans"], "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                             "axes.titlesize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9}):
        fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
        plot_modes(ax, native, "gamma_{mode}")
        reference(ax)
        ax.set(xlabel=SEP, ylabel=GAMMA, title="Intrinsic PSF overlap · Alpha Cen photometry")
        save(fig, output, "intrinsic_overlap_penalty")

        fig, (ax, zoom) = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained", sharex=True)
        for panel, modes in ((ax, ("A1", "A2")), (zoom, ("A3", "A4"))):
            plot_modes(panel, ratio, "gamma_{mode}", modes)
            reference(panel)
            panel.set_xlabel(SEP)
        if historical is not None:
            ax.scatter(historical.separation_as, historical.penalty, c="0.2", marker="x",
                       label=historical.series.iloc[0])
            ax.legend()
        else:
            fig.supxlabel("Historical Monte Carlo numerical points unavailable", fontsize=9)
        ax.set(ylabel="Overlap penalty Γ (relative to isolated reference)", title="Fixed instrument state")
        zoom.set_title("Joint instrument inference")
        fig.suptitle("Intrinsic overlap at $F_B/F_A = 0.3$")
        save(fig, output, "overlap_penalty_comparison")

        fig, panels = plt.subplots(1, 3, figsize=(12.6, 3.85), layout="constrained")
        ax, wide_ax, iso = panels
        plot_modes(ax, native, "overlap_{mode}_sigma_uas")
        plot_modes(wide_ax, native, "overlap_{mode}_relative_wide")
        plot_modes(iso, native, "isolated_{mode}_sigma_uas")
        ax.set(ylabel=ABS, title="Overlapping binary")
        wide_ax.set(ylabel="Overlapping uncertainty / value at 16 arcsec", title="Common wide reference")
        iso.set(ylabel=ABS, title="Ideal component photon labels")
        reference(wide_ax)
        for panel in panels:
            panel.set_xlabel(SEP)
        save(fig, output, "joint_inference_separation")

        fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.7), layout="constrained")
        for prefix, color in zip(("overlap", "isolated"), COLORS):
            name = "Overlapping" if prefix == "overlap" else "Photon-labeled"
            for mode, linestyle in (("A3", "-"), ("A4", "--")):
                ax.plot(native.separation_as, native[f"{prefix}_{mode}_sep_scale_corr"],
                        linestyle=linestyle, marker="o", label=f"{name} {mode}", color=color)
            bx.plot(native.separation_as, native[f"{prefix}_scale_penalty_A3_over_A2"],
                    "o-", label=name, color=color)
        for panel in (ax, bx):
            panel.set_xlabel(SEP)
            panel.legend()
        ax.set_ylabel("Marginal separation–plate-scale correlation")
        bx.set_ylabel("Separation uncertainty ratio (A3 / A2)")
        reference(bx)
        save(fig, output, "plate_scale_coupling")

        fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.4), layout="constrained")
        for idx, mode in enumerate(MODES):
            top, bottom = axes[:, idx]
            for marker, (val, rows) in zip(("o", "s", "^", "D", "v"), contrast.groupby("contrast_a_to_b")):
                caption = "10/3" if np.isclose(val, 10/3) else f"{val:g}"
                for ax, col in ((top, f"overlap_{mode}_sigma_uas"), (bottom, f"gamma_{mode}")):
                    ax.plot(rows.separation_as, rows[col], marker=marker, label=caption)
            top.set_title(mode)
            reference(bottom)
            bottom.set_xlabel(SEP)
        axes[0, 0].set_ylabel(ABS)
        axes[1, 0].set_ylabel(GAMMA)
        axes[0, -1].legend(title="$F_A/F_B$")
        save(fig, output, "contrast_sensitivity")

        labels = targets.target.str.replace("_", " ")
        x = np.arange(len(labels))
        fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.4), layout="constrained")
        for ax, mode in zip(axes.flat, MODES):
            native_sigma, equal_sigma = (targets[f"{state}_{mode}_uas"] for state in ("native", "equal"))
            ax.vlines(x, equal_sigma, native_sigma, color="0.75", linewidth=1)
            ax.scatter(x, native_sigma, color=COLORS[0], label="Native")
            ax.scatter(x, equal_sigma, facecolor="white", edgecolor=COLORS[1], label="Alpha Cen incident flux")
            ax.set(title=mode, ylabel=ABS, xticks=x, xticklabels=labels)
            ax.tick_params(axis="x", labelrotation=30)
        axes[0, 0].legend()
        save(fig, output, "native_equal_flux")

        fig, ax = plt.subplots(figsize=(8.1, 3.8), layout="constrained")
        for i, mode in enumerate(MODES):
            ax.bar(x + (i - 1.5) * .18, targets[f"equal_{mode}_relative_alpha"], .18,
                   label=mode, color=COLORS[i])
        ax.set(xticks=x, xticklabels=labels, ylabel="Equal-flux uncertainty / Alpha Cen uncertainty")
        ax.tick_params(axis="x", labelrotation=30)
        ax.legend(ncols=4)
        reference(ax)
        save(fig, output, "equal_flux_relative_to_alpha_cen")

    software = {module: version(module) for module in
                ("dluxshera", "dLux", "dLuxToliman", "numpy", "scipy", "jax", "matplotlib", "pandas")}
    manifest = dict(software=software, sweep=sweep_path.name, targets=target_path.name,
                    pupil_check=check_path.name if check_path.exists() else None,
                    historical_points=historical_path.name if historical is not None else None,
                    historical_comparison="historical_comparison.csv" if historical is not None else None,
                    validation="validation.json", findings="findings.md",
                    archived_target_retrievals=str(archive.relative_to(output.parent)) if archive.exists() else None,
                    figures_data={"controlled": "controlled_fisher.csv",
                                  "science_targets": "science_targets.csv"},
                    normalizations={"overlap_penalty": "photon-labeled Fisher at the same geometry",
                                    "wide": "16 arcsec at matched flux ratio and inference mode",
                                    "target": "Alpha Cen at matched photometry state and inference mode"})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
