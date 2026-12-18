"""Generate C01-D01–D06 and bootstrap intervals from saved numerical products."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("Results/proposal_response/C01_instrument_performance/detector_sensitivity/ensemble")
COLORS = ("#32618d", "#c06436", "#367c60")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, field):
    return np.array([float(r[field]) for r in rows])


def save(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=165, bbox_inches="tight")
    plt.close(fig)


def scaled_map_inventory(root, conditions):
    standardized = read(root / "map_manifest.csv")
    keys = ("mean", "sd", "rms", "min", "max")
    fields = ["position", "gain", "map_id", "field", "amplitude", "ny", "nx",
              "standardized_sha256", *keys]
    with (root / "realized_map_statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in conditions:
            position, gain = float(case["position"]), float(case["gain"])
            for row in standardized:
                amplitude = gain if row["field"] == "gain" else position
                writer.writerow(dict(position=position, gain=gain, amplitude=amplitude,
                                     map_id=row["map_id"], field=row["field"], ny=row["ny"], nx=row["nx"],
                                     standardized_sha256=row["sha256"],
                                     **{key: float(row[key])*amplitude for key in keys if row[key]}))


def sensitivity(root, folder, image, variance):
    top = root / "sensitivity"
    examples = []
    for p, g in ((.001, 0.), (0., .001), (.001, .001)):
        with np.load(top / f"example_{p}_{g}.npz") as archive:
            examples.append({key: archive[key] for key in ("mismatch", "fitted", "residual")})
    pos, gain, both = examples
    fig, grid = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    samples = [np.log10(1+image), pos["mismatch"], gain["mismatch"], both["mismatch"],
               both["fitted"], both["residual"]]
    names = ["Nominal log₁₀(1 + e⁻/frame)", "Position mismatch", "Gain mismatch",
             "Combined mismatch", "Combined fitted correction", "Combined residual"]
    for i, (ax, sample, name) in enumerate(zip(grid.flat, samples, names)):
        weighted = sample / np.sqrt(variance) if i else sample
        lim = np.quantile(abs(weighted), .998)
        view = ax.imshow(weighted, cmap="RdBu_r" if i else "magma",
                         vmin=-lim if i else 0, vmax=lim, origin="lower")
        ax.set(title=name, xlabel="Detector X pixel", ylabel="Detector Y pixel")
        fig.colorbar(view, ax=ax, shrink=.68)
    fig.suptitle("Map 0 at 0.001 pixel/axis and 0.001 gain · signed mismatch in per-frame noise units")
    save(fig, folder, "C01-D01_mismatch_images")
    rows = [r for r in read(top / "individual_realizations.csv") if r["status"] == "ok"]
    summary = read(top / "aggregate_statistics.csv")
    scaled_map_inventory(root, summary)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, field, other, label, color in zip(axes, ["position", "gain"], ["gain", "position"],
                    ["Position input SD (millipixel/axis)", "Gain input SD (0.1% units)"], COLORS):
        points = [r for r in rows if float(r[other]) == 0.]
        stats = [r for r in summary if float(r[other]) == 0.]
        x, y = values(stats, field)*1000, values(stats, "rmse_uas")
        ax.scatter(values(points, field)*1000, abs(values(points, "separation_uas")),
                   alpha=.22, color=color, label="Map |bias|")
        ax.plot(x, y, "o-", color=color, label="RMS")
        ax.plot(x, values(stats, "q95_abs_uas"), "--", color=color, label="95th percentile |bias|")
        ax.set(xlabel=label, ylabel="Separation error (µas)", ylim=(0, None))
        ax.legend(frameon=False)
    save(fig, folder, "C01-D02_sensitivity")
    fig, (ax, residual) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    paired = [r for r in read(top / "additivity.csv") if r["status"] == "ok" and
              float(r["position"]) == float(r["gain"]) == .001]
    x = values(paired, "isolated_sum_uas")
    for key, label, color, marker in zip(["position_uas", "gain_uas", "combined_uas"],
                                         ["Position", "Gain", "Combined"], COLORS, ["+", "x", "o"]):
        ax.scatter(x, values(paired, key), label=label, color=color, marker=marker, alpha=.75)
    extent = [x.min()-3, x.max()+3]
    ax.plot(extent, extent, "k--", label="Isolated sum")
    ax.set(xlabel="Isolated sum (µas)", ylabel="Signed displacement (µas)")
    ax.legend(frameon=False)
    residual.scatter(x, values(paired, "interaction_uas"), color=COLORS[2])
    residual.axhline(0, color=".45", linestyle="--")
    residual.set(xlabel="Isolated sum (µas)", ylabel="Combined minus isolated sum (µas)")
    fig.suptitle("Position and gain residuals paired at 0.001 each")
    save(fig, folder, "C01-D03_additivity")

    rng = np.random.default_rng(910828)
    intervals = []
    maps = sorted({int(r["map_id"]) for r in rows})
    indices = rng.integers(len(maps), size=(10000, len(maps)))
    for stat in summary:
        group = {int(r["map_id"]): float(r["separation_uas"]) for r in rows
                 if (r["position"], r["gain"]) == (stat["position"], stat["gain"])}
        if set(group) != set(maps):
            continue
        samples = np.array([group[i] for i in maps])[indices]
        lo, hi = np.quantile(np.sqrt(np.mean(samples**2, axis=1)), [.025, .975])
        intervals.append((stat["position"], stat["gain"], stat["rmse_uas"], lo, hi))
    with (top / "bootstrap_rms_intervals.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["position", "gain", "rms_uas", "p025", "p975"])
        writer.writerows(intervals)


def nonlinear(root, folder):
    rows = [r for r in read(root / "nonlinear_verification/retrieval_results.csv") if r["status"] == "ok"]
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    x, y = values(rows, "matched_local_uas"), values(rows, "nonlinear_uas")
    for axis, points in [(ax, y), (diff, y-x)]:
        for init, mark in [("False", "o"), ("True", "+")]:
            keep = np.array([r["perturbed_init"] == init for r in rows])
            axis.scatter(x[keep], points[keep], marker=mark, s=48,
                         label="Truth initialization" if init == "False" else "Perturbed initialization")
    ax.plot([min(x)-2, max(x)+2], [min(x)-2, max(x)+2], "k--", linewidth=.8)
    ax.set(ylabel="Nonlinear separation bias (µas)", xlabel="Matched local prediction (µas)")
    ax.legend(frameon=False)
    diff.axhline(0, color=".5", linestyle="--")
    diff.set(ylabel="Nonlinear minus local (µas)", xlabel="Matched local prediction (µas)")
    save(fig, folder, "C01-D04_local_vs_nonlinear")


def pointing(root, folder):
    top = root / "pointing_diversity"
    with np.load(top / "bias_covariance.npz") as data:
        offsets, bias, correlation = data["offsets"], data["biases"], data["correlation"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    distance = np.linalg.norm(offsets, axis=1)
    for i, (label, color) in enumerate(zip(["Position", "Gain", "Combined"], COLORS)):
        axes[0].scatter(distance, bias[0, i], label=label, color=color)
        along_x = np.arange(8)
        axes[1].plot(distance[along_x], correlation[i, 0, along_x], "o-", label=label, color=color)
        axes[1].scatter(distance[8:], correlation[i, 0, 8:], marker="x", color=color)
    axes[0].set(ylabel="Map 0 signed bias (µas)", xlabel="Offset from center (pixel)")
    axes[1].set(ylabel="Correlation with center", xlabel="Offset from center (pixel)", ylim=(-.5, 1.05))
    axes[1].legend(frameon=False)
    view = axes[2].imshow(correlation[2], cmap="RdBu_r", vmin=-1, vmax=1)
    axes[2].set(title="Combined bias correlation", xlabel="Pointing index", ylabel="Pointing index")
    fig.colorbar(view, ax=axes[2], shrink=.85)
    save(fig, folder, "C01-D05_pointing_bias")
    strategy = read(top / "strategy_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, estimator, title in zip(axes, ["independent_mean", "shared_with_local_xy"],
                                   ["Mean of independent fits", "Joint fit with local X/Y"]):
        subset = [r for r in strategy if r["estimator"] == estimator]
        patterns = list(dict.fromkeys(r["strategy"] for r in subset))
        x = np.arange(len(patterns))
        for i, (component, color) in enumerate(zip(["position", "gain", "combined"], COLORS)):
            rms = values([r for r in subset if r["component"] == component], "rmse_uas")
            ax.bar(x+(i-1)*.23, rms, width=.22, color=color, label=component.capitalize())
        ax.set(xticks=x, xticklabels=["Fixed", "Small", "Large", "Random"], title=title)
    axes[0].set_ylabel("Persistent separation bias RMS (µas)")
    axes[1].legend(frameon=False)
    fig.suptitle("Illustrative four-point strategies · 1,800 s total each")
    save(fig, folder, "C01-D06_persistent_residuals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("sections", nargs="*", choices=["sensitivity", "nonlinear", "pointing"],
                        default=None)
    args = parser.parse_args()
    folder = args.root / "figures"
    folder.mkdir(exist_ok=True)
    sections = args.sections or ["sensitivity", "nonlinear", "pointing"]
    if "sensitivity" in sections:
        with np.load(args.root / "reference/reference.npz") as ref:
            sensitivity(args.root, folder, ref["image"], ref["variance"])
    if "nonlinear" in sections:
        nonlinear(args.root, folder)
    if "pointing" in sections:
        pointing(args.root, folder)


if __name__ == "__main__":
    main()
