"""Build the even-mode observability review figures (F1-F5) from saved arrays."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np

COLORS = {"dp": "#235c78", "no_dp": "#a55032"}
TITLES = {"dp": "Diffractive pupil", "no_dp": "Phase-neutral pupil"}


def save(fig, output, stem):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=160)
    plt.close(fig)


def figure1_symmetry(ideal_root, output):
    report = json.loads((ideal_root / "symmetry_report.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, noll in zip(axs, (4, 11)):
        for aperture, color, ls in (("ideal", "#235c78", "-"), ("shera", "#a55032", "--")):
            rows = report["cases"][f"{aperture}_no_dp"][f"Z{noll}"]
            amps = [r["amplitude_nm"] for r in rows]
            d_sign = [r["d_sign"] for r in rows]
            ax.loglog(amps, d_sign, ls, color=color, marker="o", label=f"{aperture} (no DP)")
        rows_odd = report["cases"]["ideal_no_dp"]["Z7"]
        ax.loglog([r["amplitude_nm"] for r in rows_odd], [r["d_sign"] for r in rows_odd],
                   ":", color="0.4", marker="s", label="Z7 odd-mode control (ideal)")
        ax.set(title=f"Z{noll} (even)", xlabel="Amplitude (nm)", ylabel="D_sign")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("F1   Single-plane even-mode symmetry control: D_sign vs. amplitude")
    save(fig, output, "F1_symmetry_control")


def figure2_observability(field_diversity_root, output):
    summary = json.loads((field_diversity_root / "field_diversity_summary.json").read_text())
    cases = ["S1_on_axis", "S2_at_A_native_flux", "S3_at_B_native_flux",
             "S4_binary_nominal", "S5_binary_coincident"]
    nolls = (4, 5, 6, 7, 11)
    labels = [f"Z{n}" for n in nolls]
    fig, axs = plt.subplots(1, len(cases), figsize=(16, 3.6), sharey=True, layout="constrained")
    for ax, case in zip(axs, cases):
        for pupil in ("dp", "no_dp"):
            diag = summary["results"][case][pupil]["conditional_fisher_diag"]
            values = [diag[(4, 5, 6, 7, 8, 9, 10, 11).index(n)] for n in nolls]
            ax.semilogy(labels, values, "o-", color=COLORS[pupil], label=TITLES[pupil])
        ax.set_title(case.replace("_", " "), fontsize=8)
    axs[0].set_ylabel("Conditional Fisher info (M1, per frame)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("F2   Conditional M1 Fisher information: single star vs. binary configurations")
    save(fig, output, "F2_single_vs_binary")


def figure3_field_dependence(separation_sweep_root, output):
    rows = []
    with (separation_sweep_root / "separation_sweep.csv").open() as f:
        header = f.readline().strip().split(",")
        for line in f:
            values = line.strip().split(",")
            rows.append(dict(zip(header, values)))
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for pupil in ("dp", "no_dp"):
        subset = [r for r in rows if r["pupil"] == pupil and r["noll"] == "4"]
        subset.sort(key=lambda r: float(r["separation_as"]))
        ax.plot([float(r["separation_as"]) for r in subset],
                 [float(r["conditional_fisher"]) for r in subset], "o-", color=COLORS[pupil], label=TITLES[pupil])
    ax.set(xlabel="Separation (arcsec)", ylabel="Conditional M1 Z4 Fisher info (per frame)",
           title="F3   Even-mode (Z4) conditional information vs. binary separation")
    ax.legend(frameon=False)
    save(fig, output, "F3_field_dependence")


def figure4_wfe_dependence(wfe_sweep_root, output):
    rows = []
    with (wfe_sweep_root / "wfe_amplitude_sweep.csv").open() as f:
        header = f.readline().strip().split(",")
        for line in f:
            values = line.strip().split(",")
            rows.append(dict(zip(header, values)))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for ax, source_kind in zip(axs, ("single_star", "binary_target")):
        for pupil in ("dp", "no_dp"):
            subset = [r for r in rows if r["source_kind"] == source_kind and r["pupil"] == pupil and r["noll"] == "4"]
            subset.sort(key=lambda r: float(r["wfe_norm_nm"]))
            ax.plot([float(r["wfe_norm_nm"]) for r in subset],
                     [float(r["conditional_fisher_M1"]) for r in subset], "o-", color=COLORS[pupil], label=TITLES[pupil])
        ax.set(title=source_kind.replace("_", " "), xlabel="Per-mirror WFE norm (nm RMS)")
    axs[0].set_ylabel("Conditional M1 Z4 Fisher info (per frame)")
    axs[0].legend(frameon=False)
    fig.suptitle("F4   Even-mode (Z4) conditional information vs. nominal WFE amplitude")
    save(fig, output, "F4_wfe_dependence")


def figure5_conditional_vs_marginal(conditional_vs_marginal_root, output):
    data = json.loads((conditional_vs_marginal_root / "conditional_vs_marginal.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, case in zip(axs, ("S1_on_axis", "S4_binary_nominal")):
        levels = ("A_coefficient_alone", "B_single_mirror_marginalized", "C_both_mirrors_marginalized")
        x = np.arange(len(levels))
        for noll_label, marker in (("Z4", "o"), ("Z7", "s"), ("Z11", "^")):
            gains = data[case][noll_label]["M1"]["gains"]
            cond = [gains[lvl]["conditional_dp_gain"] for lvl in levels]
            marg = [gains[lvl]["marginal_dp_gain"] for lvl in levels]
            ax.plot(x, cond, marker + "-", label=f"{noll_label} conditional")
            ax.plot(x, [m if m is not None else np.nan for m in marg], marker + "--", label=f"{noll_label} marginal")
        ax.axhline(1.0, color="0.5", lw=0.8, ls=":")
        ax.set_xticks(x, ["coeff. alone", "+ same mirror", "+ both mirrors"], rotation=15, fontsize=8)
        ax.set_title(case.replace("_", " "))
        ax.set_ylabel("DP / no-DP sigma ratio (gain)")
    axs[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("F5   Conditional vs. marginalized DP precision gain, M1 Z4/Z7/Z11")
    save(fig, output, "F5_conditional_vs_marginal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                         help="even_mode_observability Results root containing ideal_symmetry/, field_diversity/, etc.")
    args = parser.parse_args()
    output = args.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figure1_symmetry(args.root / "ideal_symmetry", output)
    figure2_observability(args.root / "field_diversity", output)
    figure3_field_dependence(args.root / "separation_sweep", output)
    figure4_wfe_dependence(args.root / "wfe_amplitude_sweep", output)
    figure5_conditional_vs_marginal(args.root / "conditional_vs_marginal", output)
    print("Figures written to", output)


if __name__ == "__main__":
    main()
