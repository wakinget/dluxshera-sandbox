"""Independent plotting functions for the response and alternative panels."""

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, PowerNorm, SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from data import C01, C05, DETECTOR, LABELS, RETRIEVAL, SHORT, read_json, sigma_a4
from style import A05_CORR_LINTHRESH, COLORS, DERIVATIVE_CMAP, IMAGE_POWER, LEGENDS

GRAY = "#666666"


def heading(ax, label, title):
    return ax.set_title(f"{label}  {title}", loc="left", fontweight="bold")


def extent(x, y):
    dx, dy = (v[1] - v[0] for v in (x, y))
    return [x[0] - dx/2, x[-1] + dx/2, y[0] - dy/2, y[-1] + dy/2]


def psf_signatures(fig, slot, data, *, compact=False):
    from dluxshera.plot.plotting import get_default_cmaps, merge_cbar

    atlas = slot.subgridspec(4, 3, width_ratios=[.055, 1, .05],
                             height_ratios=[.055 if compact else .075, 1, 1, .085], hspace=0, wspace=0)
    tag = fig.add_subplot(atlas[0, 1])
    tag.set_axis_off()
    tag.text(0, .25, "(a)", va="center", fontweight="bold")
    ylabel = fig.add_subplot(atlas[1:3, 0])
    ylabel.set_axis_off()
    ylabel.text(.45, .5, "Y (arcsec)", ha="center", va="center", rotation=90)
    xlabel = fig.add_subplot(atlas[3, 1])
    xlabel.set_axis_off()
    xlabel.text(.5, .65, "X (arcsec)", ha="center", va="center")

    axes = atlas[1:3, 1].subgridspec(2, 4, wspace=.105, hspace=0 if compact else .025).subplots(
        sharex=True, sharey=True)
    labels = ["Nominal PSF", "X Position", "Separation", "Plate Scale",
              "M1 Defocus\n(Z4)", "M1 Astigmatism\n(Z5)",
              "M2 Defocus\n(Z4)", "M2 Astigmatism\n(Z5)"]
    if compact:
        labels = [label.split("\n")[0] for label in labels]
    area = extent(data["x_as"], data["y_as"])
    cmap = get_default_cmaps()["inferno_nan"]
    for ax, index, label in zip(axes.flat, (None, 1, 0, 6, 7, 8, 15, 16), labels):
        if index is None:
            model = data["model"]
            view = ax.imshow(model, cmap=cmap, norm=LogNorm(vmin=.25, vmax=model.max()),
                             extent=area, origin="lower", interpolation="nearest", rasterized=True)
            ticks = [.25, 10, 1000]
            tick_labels = ["0.25", "10", "10³"]
        else:
            derivative = data["jacobian_raw"][..., index]
            view = ax.imshow(derivative / np.max(abs(derivative)), cmap=DERIVATIVE_CMAP,
                             vmin=-1, vmax=1, extent=area, origin="lower",
                             interpolation="nearest", rasterized=True)
            ticks = [-1, 0, 1]
            tick_labels = ["−1", "0", "+1"]
        bar = fig.colorbar(view, cax=merge_cbar(ax), ticks=ticks)
        bar.set_ticks(ticks, labels=tick_labels)
        bar.minorticks_off()
        bar.ax.tick_params(labelsize=6.5, length=1.5, pad=1)
        ax.set(xlim=(-12, 12), ylim=(-12, 12), xticks=[-8, 0, 8], yticks=[-8, 0, 8])
        ax.tick_params(length=2, pad=1.5)
        ax.set_title(label, fontsize=7.5, pad=3, linespacing=1)


def parameter_correlations(fig, slot, data, *, linthresh=A05_CORR_LINTHRESH, standalone=False):
    from dluxshera.plot.plotting import merge_cbar

    # Leave room for the signed tick labels appended by the axes divider.
    grid = slot.subgridspec(1, 2, width_ratios=[1, .19 if standalone else .13], wspace=0)
    ax = fig.add_subplot(grid[0])
    if standalone:
        ax.set_title("Normalized Correlation Matrix", fontsize=13, pad=8)
    else:
        heading(ax, "(b)", "Normalized Correlation Matrix")
    norm = SymLogNorm(linthresh=linthresh, vmin=-1, vmax=1, base=10)
    view = ax.imshow(data["correlation"], cmap=DERIVATIVE_CMAP, norm=norm,
                     origin="lower" if standalone else "upper", interpolation="nearest", rasterized=True)
    ticks = range(len(LABELS))
    labels = ["Sep", *LABELS[1:]] if standalone else LABELS
    ax.set(xticks=ticks, xticklabels=labels, yticks=ticks, yticklabels=labels)
    ax.tick_params(axis="both", labelsize=9 if standalone else 6.3, length=0, pad=2)
    ax.tick_params(axis="x", labelrotation=90)
    for boundary in ((6.5, 14.5) if standalone else (5.5, 6.5, 14.5)):
        ax.axvline(boundary, color="#333333", lw=.5, alpha=.5 if standalone else 1)
        ax.axhline(boundary, color="#333333", lw=.5, alpha=.5 if standalone else 1)
    if standalone:
        levels = [.01, .1, .3, 1.]
    else:
        for x, y in ((6, 0), (0, 6), (15, 7), (7, 15)):
            for color, width in (("white", 1.15), ("#222222", .55)):
                ax.add_patch(Rectangle((x-.42, y-.42), .84, .84, fill=False, lw=width, ec=color))
        levels = sorted({linthresh, 1., *([.1] if linthresh < .1 else [])})
    ticks = [-value for value in reversed(levels)] + [0] + levels
    labels = [f"−{abs(value):g}" if value < 0 else f"{value:+g}" if value else "0"
              for value in ticks]
    bar = fig.colorbar(view, cax=merge_cbar(ax), ticks=ticks)
    bar.set_ticks(ticks, labels=labels)
    if standalone:
        bar.set_label("Signed Marginal Correlation", fontsize=10, labelpad=6)
    bar.ax.tick_params(labelsize=9 if standalone else 7, length=2, pad=2)
    bar.minorticks_off()


def absolute_correlations(fig, slot, data, *, vmin):
    from dluxshera.plot.plotting import merge_cbar

    grid = slot.subgridspec(1, 2, width_ratios=[1, .23], wspace=0)
    ax = fig.add_subplot(grid[0])
    heading(ax, "(b)", "Normalized Correlation Matrix")
    view = ax.imshow(np.abs(data["correlation"]), cmap="viridis",
                     norm=LogNorm(vmin=vmin, vmax=1, clip=True),
                     origin="lower", interpolation="nearest", rasterized=True)
    ticks = range(len(LABELS))
    ax.set(xticks=ticks, xticklabels=LABELS, yticks=ticks, yticklabels=LABELS)
    ax.tick_params(axis="both", labelsize=6.3, length=0, pad=2)
    for label in ax.get_xticklabels():
        label.set(rotation=50, ha="right", rotation_mode="anchor")
    levels = [value for value in (1e-4, 1e-3, 1e-2, 1e-1, 1) if value >= vmin]
    bar = fig.colorbar(view, cax=merge_cbar(ax), ticks=levels)
    bar.set_ticks(levels, labels=["1" if level == 1 else rf"$10^{{{round(np.log10(level))}}}$"
                                 for level in levels])
    bar.set_label("Absolute Correlation", labelpad=3)
    bar.ax.tick_params(length=2, pad=2)
    bar.minorticks_off()


def pupil_gain(fig, slot, dp, neutral, *, grid=False, standalone=False):
    ax = fig.add_subplot(slot)
    if standalone:
        ax.set_title("Relative Diffractive Pupil Precision Gain", fontsize=13, pad=8)
    else:
        heading(ax, "(c)", "Diffractive Pupil Precision Gain")
    ratio = neutral["sigma"] / dp["sigma"]
    ax.axhline(1, color=GRAY, lw=.75)
    if grid or standalone:
        ax.set_axisbelow(True)
        ax.grid(axis="both", which="major", color=".82", alpha=.65, lw=.45)
    else:
        ax.axvline(6.5, color=".8", lw=.65)
    ax.plot(range(7), ratio[:7], "o", color="#333333")
    noll = np.arange(7, 15)
    ax.plot(noll-.15, ratio[7:15], "o", color=COLORS[0], label="M1")
    ax.plot(noll+.15, ratio[15:23], "s", color=COLORS[1], label="M2")
    ax.set(yscale="log", ylim=(.62, 4.4), xlim=(-.55, 14.55),
           ylabel="Relative Fisher Uncertainty\n$\\sigma$(no DP) / $\\sigma$(DP)",
           xticks=range(15), xticklabels=SHORT + [f"Z{n}" for n in range(4, 12)])
    ax.tick_params(axis="x", labelrotation=45, pad=2, labelsize=10 if standalone else 7)
    if standalone:
        ax.yaxis.label.set_size(10)
        ax.tick_params(axis="y", labelsize=9)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    ax.set_yticks([.7, 1, 2, 3, 4], labels=["0.7", "1", "2", "3", "4"])
    ax.tick_params(axis="y", which="minor", left=False, labelleft=False)
    ax.legend(loc="upper right", ncol=2, frameon=False, borderaxespad=.35,
              handletextpad=.25, columnspacing=.65)
    for index, label, offset, align in ((0, "Separation", (4, -31), "left"),
                                         (6, "Plate Scale", (-4, 10), "right")):
        ax.annotate(f"{label}: {ratio[index]:.2f}×", (index, ratio[index]),
                    xytext=offset, textcoords="offset points", ha=align, va="center",
                    fontsize=7, arrowprops=dict(arrowstyle="-", color=GRAY, lw=.55,
                                                shrinkA=2, shrinkB=3,
                                                relpos=(0, .5) if index == 0 else (1, .5)))


def static_retrieval(fig, slot, curves, *, mode="symlog", representative=None):
    ax = fig.add_subplot(slot)
    single = mode == "single"
    title = "Astrometric Convergence - Single Trial" if single else "Astrometric Convergence"
    heading(ax, "(d)", title)
    x = np.arange(curves.shape[1])
    ax.axhline(0, color=GRAY, lw=.65)
    ax.set(xlabel="Iteration", ylabel="Separation Error (µas)", xlim=(0, x[-1]))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if single:
        curve = curves[representative]
        ax.plot(x, curve, color=COLORS[0])
        inset = ax.inset_axes([.49, .14, .46, .43])
        last = slice(-9, None)
        inset.axhline(0, color=GRAY, lw=.55)
        inset.plot(x[last], curve[last], color=COLORS[0], lw=.95)
        inset.plot(x[-1], curve[-1], "o", color=COLORS[0], ms=2)
        inset.set(xlim=(x[last][0], x[-1] + .3))
        inset.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, prune="lower"))
        inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
        inset.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        inset.tick_params(labelsize=7, length=2, pad=1.5)
    else:
        lo, median, hi = np.quantile(curves, [.16, .5, .84], axis=0)
        ax.plot(x, curves.T, color=COLORS[0], alpha=.30, lw=.65)
        ax.fill_between(x, lo, hi, color=COLORS[0], alpha=.13)
        ax.plot(x, median, color=COLORS[0], lw=1.55)
        if mode == "symlog":
            ax.set_yscale("symlog", linthresh=3)
            ax.set_yticks([-10, -3, 0, 3, 10, 100], labels=["−10", "−3", "0", "3", "10", "100"])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def detector_amplitude(fig, slot, field):
    ax = fig.add_subplot(slot)
    position = field == "position"
    other = "gain" if position else "position"
    heading(ax, "(a)" if position else "(b)", "Pixel position" if position else "Pixel gain")
    root = DETECTOR / "sensitivity"
    draws = pd.read_csv(root / "individual_realizations.csv").query(f"{other} == 0 and status == 'ok'")
    rms = pd.read_csv(root / "bootstrap_rms_intervals.csv").query(f"{other} == 0").sort_values(field)
    factor = 1000 if position else 100
    color = COLORS[int(not position)]
    ax.scatter(draws[field]*factor, abs(draws.separation_uas), s=5, alpha=.16, color=color,
               edgecolors="none", label="Map |bias|")
    ax.errorbar(rms[field]*factor, rms.rms_uas, yerr=[rms.rms_uas-rms.p025, rms.p975-rms.rms_uas],
                fmt="o-", capsize=2, color=color, label="RMS, 95% CI")
    ax.set(xlabel="Residual input SD (millipixel per axis)" if position else "Gain residual input SD (%)",
           ylabel="Separation bias (µas)", ylim=(0, None))
    ax.legend(frameon=False, loc="upper left")


def detector_correlation(fig, slot):
    ax = fig.add_subplot(slot)
    heading(ax, "(c)", "Fixed-map spatial correlation")
    with np.load(DETECTOR / "pointing_diversity/bias_covariance.npz") as data:
        dist = np.linalg.norm(data["offsets"], axis=1)
        along_x = np.arange(8)
        for corr, label, color in zip(data["correlation"], ("Position", "Gain", "Combined"), COLORS):
            ax.plot(dist[along_x], corr[0, along_x], "o-", label=label, color=color)
            ax.plot(dist[8:], corr[0, 8:], "x", color=color)
    ax.axhline(0, color=GRAY, lw=.65)
    ax.set(xlabel="Displacement from center (detector pixels)", ylabel="Bias correlation with center")
    ax.legend(frameon=False, loc=LEGENDS["pointing"])


def detector_nods(fig, slot):
    ax = fig.add_subplot(slot)
    heading(ax, "(d)", "Pointing strategies · 1,800 s each")
    data = pd.read_csv(DETECTOR / "pointing_diversity/strategy_summary.csv")
    x = np.arange(4)
    for i, estimator in enumerate(("independent_mean", "shared_with_local_xy")):
        rows = data.query("component == 'combined' and estimator == @estimator")
        ax.errorbar(x + (i-.5)*.17, rows.rmse_uas, fmt=("o", "s")[i], color=COLORS[i],
                    label=("Mean of fits", "Joint fit")[i])
    ax.set(xticks=x, xticklabels=["Fixed", "Small\noffset", "Large\nnod", "Random\nnod"],
           ylabel="Combined bias RMS (µas)", ylim=(0, 19))
    ax.legend(frameon=False, loc="lower left", ncol=2)


def detector_spatial(fig, slot):
    ax = fig.add_subplot(slot)
    data = pd.read_csv(DETECTOR / "spatial_structure/summary.csv")
    x = np.arange(data.structure.nunique())
    for i, (term, rows) in enumerate(data.groupby("term", sort=False)):
        ax.plot(x+(i-1)*.14, rows.rmse_uas, "o", label=term.capitalize(), color=COLORS[i])
    ax.set(xticks=x, xticklabels=["White", "Smooth\n1 px", "Smooth\n4 px", "Row gain", "Column gain"],
           ylabel="Separation bias RMS (µas)")
    ax.legend(frameon=False)


def historical_wfe(fig, slot):
    ax = fig.add_subplot(slot)
    rows = pd.read_csv(C01 / "C01-T02_historical_groups.csv").query("family == 'Wavefront'")
    for i, (condition, group) in enumerate(rows.groupby("condition")):
        ax.errorbar(group.wfe_ke_nm_each_mirror*(1+.07*i), group.mean_signed_uas,
                    yerr=group.sample_sd_uas, fmt="o", capsize=2, label=condition, color=COLORS[i])
    ax.axhline(0, color=GRAY, lw=.65)
    ax.set(xscale="log", xlabel="Injected high-order OPD RMS per mirror (nm)",
           ylabel="5 min endpoint residual (µas)")
    ax.legend(frameon=False, title="Low-order initialization")


def pilot_separation(fig, slot):
    ax = fig.add_subplot(slot)
    heading(ax, "(a)", "Actual-duration pilots")
    rows = pd.read_csv(RETRIEVAL / "pilot_convergence.csv")
    ax.axhline(0, color=GRAY, lw=.65)
    for (duration, group), color in zip(rows.groupby("duration"), COLORS):
        ax.plot(group.elapsed_min, group.separation_error_uas, color=color, label=duration.split(" pilot")[0])
        ax.plot(group.elapsed_min.iloc[-1], group.separation_error_uas.iloc[-1], "o", color=color)
    ax.set(xlabel="Elapsed observation (min)", ylabel="Separation residual (µas)")
    ax.legend(frameon=False)


def pilot_state(fig, slot):
    scale_slot, wfe_slot = slot.subgridspec(2, 1, hspace=.11)
    scale, wfe = fig.add_subplot(scale_slot), fig.add_subplot(wfe_slot)
    heading(scale, "(b)", "Instrument recovery")
    rows = pd.read_csv(RETRIEVAL / "pilot_convergence.csv").query("duration == '30 min pilot'")
    scale.axhline(0, lw=.65, color=GRAY)
    scale.plot(rows.elapsed_min, rows.plate_scale_error_ppm, color=COLORS[0])
    scale.set(ylabel="Scale (ppm)", xticklabels=[])
    for mirror, color in zip(("m1", "m2"), COLORS[1:]):
        wfe.plot(rows.elapsed_min, rows[f"{mirror}_coefficient_rms_nm"], color=color, label=mirror.upper())
    wfe.set(xlabel="Elapsed observation (min)", ylabel="Z4–Z11 RMS (nm)")
    for ax in (scale, wfe):
        ax.set(xlim=(0, 30), xticks=[0, 10, 20, 30])
    wfe.legend(frameon=False, ncol=2, loc="upper right")


def replicated_retrieval(fig, slot):
    ax = fig.add_subplot(slot)
    heading(ax, "(c)", "Independent 5 min draws")
    draws = pd.read_csv(C01 / "historical_endpoints.csv")
    draws = draws.query("family == 'Baseline' and realized_seconds == 300 and metric_status == 'ok'")
    draws = draws[draws.campaign_label.str.contains("n10_w10x30", na=False)]
    ax.axhline(0, color=GRAY, lw=.65)
    labels = []
    for i, (condition, group) in enumerate(draws.groupby("condition")):
        group = group.sort_values("draw_index")
        values = group.final_sep_err_uas
        ax.scatter(i+np.linspace(-.13, .13, len(values)), values, s=14, color=COLORS[i], alpha=.65)
        ax.errorbar(i+.22, values.mean(), yerr=values.std(ddof=1), fmt="D", color="#222222",
                    capsize=2, label="Mean ± SD" if i == 0 else None)
        labels.append(f"{condition.split()[1]} nm\n(n = {len(values)})")
    ax.set(xticks=range(len(labels)), xticklabels=labels, xlim=(-.38, 1.45),
           xlabel="Low-order initialization scale", ylabel="Endpoint residual (µas)")
    ax.legend(frameon=False)


def binary_images(fig, slot):
    title, images = slot.subgridspec(2, 1, height_ratios=[.13, 1], hspace=.02)
    title_ax = fig.add_subplot(title)
    title_ax.set_axis_off()
    title_ax.text(0, .65, "(a)  Binary images", va="center")
    axes = images.subgridspec(1, 3, wspace=.05).subplots()
    paths = [(C05 / "forward/case_002/images.npz", "joint", "4.69″ · PA 90°"),
             (C05 / "equal_flux/ALPHA_CEN/equal_flux/image.npz", "model", "9.77″ · PA 14.51°"),
             (C05 / "forward/case_007/images.npz", "joint", "16″ · PA 90°")]
    images = []
    for path, key, _ in paths:
        with np.load(path) as archive:
            images.append(archive[key])
    norm = PowerNorm(IMAGE_POWER, vmin=0, vmax=max(image.max() for image in images))
    for ax, image, (_, _, label) in zip(axes, images, paths):
        half = image.shape[0] * .1232069 / 2
        ax.imshow(image, cmap="gray_r", norm=norm, extent=(-half, half, -half, half),
                  origin="lower", rasterized=True)
        ax.set(xlim=(-12, 12), ylim=(-8, 8), xticks=[], yticks=[], title=label)
    axes[0].plot([-10.5, -5.5], [-6.4, -6.4], color=GRAY, lw=1)
    axes[0].text(-8, -6.0, "5″", ha="center", fontsize=7)


def target_psfs(fig, slot):
    from dluxshera.plot.plotting import get_default_cmaps, merge_cbar

    roi = C05 / "response_roi"
    manifest = read_json(roi / "manifest.json")
    targets = {"XI_BOO": "Xi Bootis", "ALPHA_CEN": "Alpha Centauri",
               "HR_2667_2668": "HR 2667/2668"}
    images = []
    for target in targets:
        with np.load(roi / target / "equal_flux/image.npz") as archive:
            images.append(archive["model"])
    npix = manifest["detector_npix"]
    if any(image.shape != (npix, npix) for image in images):
        raise ValueError("Saved PSF dimensions disagree with the expanded detector ROI.")
    half = npix * manifest["detector_scale_as_per_pixel"] / 2
    norm = LogNorm(vmin=.25, vmax=max(image.max() for image in images))
    cmap = get_default_cmaps()["inferno_nan"]
    # Reserve space for the tick labels and units of the appended shared colorbar.
    grid = slot.subgridspec(1, 4, width_ratios=[1, 1, 1.05, .20])
    axes = [fig.add_subplot(grid[0])]
    axes.extend(fig.add_subplot(grid[i], sharey=axes[0]) for i in (1, 2))
    fig.add_subplot(grid[3]).set_axis_off()
    for ax, image, (target, name) in zip(axes, images, targets.items()):
        separation = manifest["cases"][f"{target}/equal_flux"]["separation_as"]
        view = ax.imshow(image, cmap=cmap, norm=norm, extent=(-half, half, -half, half),
                         origin="lower", interpolation="nearest", rasterized=True)
        ax.set(xlim=(-half, half), ylim=(-half, half), xticks=[-20, -10, 0, 10, 20],
               yticks=[-20, -10, 0, 10, 20], xlabel="X (arcsec)")
        ax.set_title(f"{name} · {separation:.2f}″", fontsize=9, pad=5)
        ax.tick_params(length=2, pad=2, labelsize=7.5)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Y (arcsec)")
    axes[0].set_title("(a)", loc="left", fontweight="bold", fontsize=9, pad=5)
    bar = fig.colorbar(view, cax=merge_cbar(axes[-1]))
    bar.set_ticks([.25, 1, 10, 100, 1000], labels=["0.25", "1", "10", "10²", "10³"])
    bar.minorticks_off()
    bar.ax.tick_params(labelsize=7.5, length=2, pad=2)
    bar.set_label("e⁻ pixel⁻¹ per 50 ms", fontsize=8, labelpad=3)


def c05_plot_style(ax):
    ax.set_xlabel("Binary Separation (arcsec)", fontsize=9, labelpad=3)
    ax.yaxis.label.set_size(9)
    ax.tick_params(labelsize=8, length=3, pad=3)
    ax.set_axisbelow(True)
    ax.grid(color="#dedede", linewidth=.55)


def contrast_sweep(fig, slot, *, relative=False, revised=False):
    ax = fig.add_subplot(slot)
    title = "Separation and Contrast Sensitivity" if revised else "Fixed incident flux · PA 90°"
    title_text = heading(ax, "(b)", title)
    rows = pd.read_csv(C05 / "separation_contrast/separation_contrast_grid.csv")
    for (ratio, group), color, marker in zip(rows.groupby("contrast"), COLORS, ("o", "s", "^", "D")):
        group = group.sort_values("separation_as")
        col = "A4_relative_to_16as" if relative else "A4_sep_marg_uas"
        ax.plot(group.separation_as, group[col], color=color, marker=marker, label=f"{ratio:.3f}:1")
    ax.set(xlabel="Separation (arcsec)", ylabel="σ / σ at 16″" if relative else "A4 separation σ (µas)")
    if revised:
        ax.set_ylabel("Fisher Separation σ (µas)")
        c05_plot_style(ax)
        title_text.set_fontsize(9.5)
        ax.legend(title="Component A:B flux ratio", frameon=False, ncol=2,
                  fontsize=8, title_fontsize=8, columnspacing=1, loc=LEGENDS["contrast"])
    else:
        ax.legend(title="Component A:B", frameon=False, ncol=2, loc=LEGENDS["contrast"])


TARGET_LABELS = {"XI_BOO": "ξ Boo", "36_OPH": "36 Oph", "70_OPH": "70 Oph",
                 "ALPHA_CEN": "α Cen", "P_ERI": "p Eri",
                 "HR_2667_2668": "HR 2667/8", "61_CYG": "61 Cyg"}


def equal_flux_targets(fig, slot, *, native=False, revised=False):
    ax = fig.add_subplot(slot)
    rows = pd.read_csv(C05 / "equal_flux/seven_target_comparison.csv").sort_values("separation_as")
    roi = C05 / "response_roi/manifest.json"
    if native:
        heading(ax, "", "Native and equal flux · nominal ROI")
        ax.set_yscale("log")
        ax.plot(rows.separation_as, rows.native_A4_1800s_sep_marg_uas, "o", label="Native flux", color=COLORS[1])
        ax.plot(rows.separation_as, rows.equal_flux_A4_1800s_sep_marg_uas, "s", label="Equal flux", color=COLORS[0])
        target = rows.loc[rows.target.eq("61_CYG")].iloc[0]
        ax.annotate("61 Cyg · clipped", (target.separation_as, target.native_A4_1800s_sep_marg_uas),
                    xytext=(-6, -11), textcoords="offset points", ha="right", fontsize=7)
        ax.set_ylabel("A4 separation σ (µas)")
        ax.legend(frameon=False)
    else:
        title = "Equal-Flux Target Comparison" if revised else "Seven targets · equal incident flux"
        title_text = heading(ax, "(c)", title)
        if revised or roi.exists():
            cases = read_json(roi)["cases"]
            values = np.array([sigma_a4(cases[f"{target}/equal_flux"]) for target in rows.target])
            values /= sigma_a4(cases["ALPHA_CEN/equal_flux"])
        else:
            values = rows.equal_flux_A4_relative_to_alpha_cen.to_numpy()
        ax.axhline(1, color=GRAY, lw=1 if revised else .65,
                   linestyle="--" if revised else "-", zorder=2)
        ax.plot(rows.separation_as, values, "o", color=COLORS[0])
        offsets = [(0, -11), (-3, -12), (12, 5), (0, 6), (11, -10), (0, 7), (-8, 7)]
        if roi.exists():
            # Keep the clustered close-binary names readable at the narrower composite size.
            offsets = [(-4, 8), (-2, -12), (6, -12), (0, 8), (11, -11), (0, 8), (-8, 8)]
        if revised:
            offsets = [(-5, 8), (-5, -13), (12, -9), (1, 13), (13, -12), (0, 8), (-2, 8)]
        for sep, value, target, offset in zip(rows.separation_as, values, rows.target, offsets):
            label = TARGET_LABELS[target] + ("*" if target == "61_CYG" and not roi.exists() else "")
            ax.annotate(label, (sep, value), xytext=offset, textcoords="offset points",
                        ha="center", fontsize=8 if revised else 6.8)
        ax.margins(x=.12, y=.23)
        ax.set_ylabel("A4 σ / α Cen σ")
    if revised:
        ax.set_ylabel("Relative Fisher Separation σ")
        c05_plot_style(ax)
        title_text.set_fontsize(9.5)
    else:
        ax.axvline(12.7, color=".67", lw=.75, linestyle="--")
        ax.set_xlabel("Separation (arcsec)")
