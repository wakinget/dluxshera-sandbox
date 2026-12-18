"""Editable plots from saved pixels, matrices and review tables."""

from IPython.display import display
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LogNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.special import jv

PUPILS = {"dp": "Diffractive pupil", "no_dp": "Phase-neutral pupil"}
COLORS = {"dp": "#235c78", "no_dp": "#a55032", "Fisher": "#235c78",
          "Retrieval": "#16806a", "Mismatch": "#a55032", "Requirement": "#32343c",
          "Allocation": "#bf802b", "CBE": "#16806a"}
BASE_STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
              "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
              "font.size": 10, "lines.linewidth": 1.5, "lines.markersize": 4}


def publish(fig, review, stem, formats, dpi):
    for suffix in formats:
        fig.savefig(review.output / "figures" / f"{stem}.{suffix}", dpi=dpi)
    display(fig)
    plt.close(fig)


def extent(data):
    x, y = data["x_as"], data["y_as"]
    dx, dy = np.diff(x)[0] / 2, np.diff(y)[0] / 2
    return x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy


def atlas(data, inventory, labels, kind, normalization="common", limit_as=None,
          percentile=99.99, figsize=None, include_psf=False):
    """Use a common signed asinh scale or explicitly local peak normalization."""
    jacobian = data["jacobian_raw" if kind in {"raw", "scaled"} else "jacobian_weighted"]
    if kind != "raw":
        jacobian = jacobian * data["scales"]
    selected = inventory.set_index("label").loc[labels]
    indices = [list(data["labels"]).index(label) for label in labels]
    panels = np.moveaxis(jacobian[..., indices], -1, 0)
    peaks = np.max(np.abs(panels), axis=(1, 2))
    if normalization == "local peak":
        panels = panels / np.where(peaks > 0, peaks, 1)[:, None, None]
    panel_count = len(labels) + int(include_psf)
    columns = min(6 if panel_count > 9 else 4, panel_count)
    rows = (panel_count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, squeeze=False, sharex=True, sharey=True,
                             figsize=figsize or (2.25 * columns, 2.15 * rows),
                             layout="constrained")
    axes = axes.ravel()
    options = dict(origin="lower", extent=extent(data), interpolation="nearest")
    if include_psf:
        model = data["model"]
        axes[0].imshow(np.maximum(model, 0), norm=LogNorm(vmin=max(model.max() * 1e-6, 1e-6),
                      vmax=model.max()), cmap="viridis", **options)
        axes[0].set_title("Binary PSF · log(e⁻/frame)")
    common_cap = max(np.percentile(np.abs(panels), percentile), np.finfo(float).tiny)
    for ax, panel, (_, info), peak in zip(axes[int(include_psf):], panels, selected.iterrows(), peaks):
        cap = (1 if normalization == "local peak" else
               max(np.percentile(np.abs(panel), percentile), np.finfo(float).tiny)
               if normalization == "per unit" else common_cap)
        artist = ax.imshow(panel, cmap="RdBu_r", norm=AsinhNorm(linear_width=cap / 80,
                           vmin=-cap, vmax=cap), **options)
        note = f"per {info.unit}" if kind == "raw" else f"Δ={info.scale:.2g} {info.unit}"
        ax.set_title(f"{info.short_name}\n{note}", fontsize=9)
        if normalization in {"local peak", "per unit"}:
            ax.text(.02, .03, f"peak {peak:.2g}", transform=ax.transAxes, fontsize=7,
                    bbox={"facecolor": "white", "alpha": .82, "edgecolor": "none"})
    for ax in axes[panel_count:]:
        ax.set_visible(False)
    for ax in axes[:panel_count]:
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if limit_as is not None:
            ax.set(xlim=(-limit_as, limit_as), ylim=(-limit_as, limit_as))
    units = {"weighted": "Δ image / per-frame noise σ", "scaled": "Δ image (e⁻/frame)",
             "raw": "e⁻/frame per parameter unit"}
    if normalization != "per unit":
        fig.colorbar(artist, ax=list(axes[int(include_psf):panel_count]), shrink=.76,
                     label="Fraction of panel peak" if normalization == "local peak" else units[kind])
    fig.supxlabel("Detector X (arcsec)")
    fig.supylabel("Detector Y (arcsec)")
    fig.suptitle(f"{kind.capitalize()} pixel derivatives · {normalization} · {units[kind]}")
    return fig


def fisher_matrices(fishers, names):
    fields = [("coupling", "Likelihood coupling"), ("correlation", "Marginalized correlation"),
              ("A4_prior_correlation_1800s", "Prior-informed correlation")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for row, (pupil, contents) in zip(axes, fishers.items()):
        for ax, (key, title) in zip(row, fields):
            if key not in contents:
                ax.set_title(f"{title} · unavailable")
                ax.axis("off")
                continue
            artist = ax.imshow(contents[key], cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set(xticks=range(len(names)), yticks=range(len(names)),
                   xticklabels=names, yticklabels=names, title=f"{PUPILS[pupil]} · {title}")
            ax.tick_params(axis="x", labelrotation=90, labelsize=6)
            ax.tick_params(axis="y", labelsize=6)
    fig.colorbar(artist, ax=axes.ravel().tolist(), shrink=.75, label="Dimensionless")
    return fig


def pupil_comparison(images, nested):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    high = max(item["model"].max() for item in images.values())
    for ax, (pupil, data) in zip(axes, images.items()):
        image = ax.imshow(data["model"], origin="lower", extent=extent(data), cmap="viridis",
                          norm=LogNorm(vmin=high * 1e-6, vmax=high))
        ax.set(title=PUPILS[pupil], xlabel="Detector X (arcsec)", ylabel="Detector Y (arcsec)")
    fig.colorbar(image, ax=axes[:2].tolist(), label="Model electrons / 50 ms")
    for pupil, rows in nested.groupby("pupil"):
        axes[2].plot(rows.active_set, rows.sep_marg_static_1800s_uas, "o-",
                     color=COLORS[pupil], label=PUPILS[pupil])
    axes[2].set(xlabel="Active inference set", ylabel="Marginal separation σ (µas)",
                title="Static 1,800 s forecast")
    axes[2].legend()
    return fig


def parity_plot(parity, state="zero"):
    state_data = parity.loc[parity.state.eq(state)].copy()
    state_data["mode"] = state_data.mirror + " " + state_data.parity
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for ax, measure in zip(axes, ["conditional", "marginal"]):
        groups = state_data.pivot(index="mode", columns="pupil", values=f"median_{measure}_information")
        groups = groups.rename(columns=PUPILS)
        groups.plot.bar(ax=ax, color=[COLORS[key] for key in sorted(PUPILS)], rot=0, logy=True)
        ax.set(xlabel="", ylabel="Median information (nm⁻² per frame)",
               title=f"{state} state · {measure}")
    return fig


def modes_plot(fishers, names, weak_modes=8):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for pupil, ax in zip(fishers, axes[1]):
        data = fishers[pupil]
        spectrum = data["eigenvalues_scaled"]
        mode = np.arange(1, len(spectrum) + 1)
        axes[0, 0].semilogy(mode[spectrum > 0], (spectrum / spectrum.max())[spectrum > 0], "o-",
                            color=COLORS[pupil], label=PUPILS[pupil])
        if "separation_variance_fraction_by_mode" in data:
            axes[0, 1].plot(mode, data["separation_variance_fraction_by_mode"], "o-",
                            color=COLORS[pupil], label=PUPILS[pupil])
        image = ax.imshow(data["eigenvectors_scaled"][:, :weak_modes], cmap="RdBu_r",
                          vmin=-1, vmax=1, aspect="auto")
        ax.set(title=PUPILS[pupil], ylabel="Scaled parameter", xlabel="Weak mode index",
               yticks=range(len(names)), yticklabels=names,
               xticks=range(weak_modes), xticklabels=range(1, weak_modes + 1))
        ax.tick_params(axis="y", labelsize=7)
    axes[0, 0].set(xlabel="Mode index (ascending)", ylabel="Scaled λ / largest λ")
    axes[0, 1].set(xlabel="Mode index (ascending)", ylabel="Fraction of separation variance")
    for ax in axes[0]:
        if ax.lines:
            ax.legend()
    fig.colorbar(image, ax=axes[1].tolist(), label="Loading (sign convention arbitrary)")
    return fig


def convergence(history):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    quantities = {"separation_error_uas": "Separation error (µas)",
                  "plate_scale_error_ppm": "Plate-scale error (ppm)",
                  "m1_coefficient_rms_nm": "M1 coefficient RMS error (nm)",
                  "m2_coefficient_rms_nm": "M2 coefficient RMS error (nm)"}
    for ax, (key, ylabel) in zip(axes.ravel(), quantities.items()):
        for name, rows in history.groupby("duration"):
            ax.plot(rows.elapsed_min, rows[key], label=str(name))
        ax.set(ylabel=ylabel)
    axes[0, 0].legend()
    fig.supxlabel("Simulated elapsed time (min)")
    return fig


def overlap_grid(grid, active_set, figsize=(12, 4)):
    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
    subset = grid[grid["set"].eq(active_set)]
    metrics = [
        ("marginal_static_uas", "Marginal separation σ (µas)", "viridis", None, None),
        ("relative_to_16as", "σ / same-PA 16 arcsec σ", "viridis", None, None),
        ("scale_correlation", "Marginal separation–scale correlation", "RdBu_r", -1, 1),
    ]
    for ax, (key, title, cmap, lower, upper) in zip(axes, metrics):
        grid_values = subset.pivot(index="pa_deg", columns="separation_as", values=key)
        ax.set(xlabel="Separation (arcsec)", ylabel="Position angle (deg)", title=title)
        if grid_values.notna().to_numpy().any():
            image = ax.pcolormesh(grid_values.columns, grid_values.index, grid_values,
                                 shading="nearest", cmap=cmap, vmin=lower, vmax=upper)
            fig.colorbar(image, ax=ax, shrink=.84)
        else:
            ax.text(.5, .5, "Unavailable for this set", ha="center", transform=ax.transAxes)
    fig.suptitle(f"{active_set} · nominal DP · static 1,800 s")
    return fig


def overlap_envelopes(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, ax, ylabel in zip(("marginal_static_uas", "relative_to_16as"), axes,
                               ("Marginal separation σ (µas)", "σ / same-PA 16 arcsec σ")):
        for active, series in rows.groupby("set"):
            series = series.sort_values("separation_as")
            line, = ax.plot(series.separation_as, series[f"{key}_max"], label=active)
            ax.fill_between(series.separation_as, series[f"{key}_min"], series[f"{key}_max"],
                            color=line.get_color(), alpha=.22)
        ax.set(xlabel="Separation (arcsec)", ylabel=ylabel)
    axes[0].legend(title="PA envelope")
    return fig


def noisy_comparison(trials, summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    rows = trials.loc[~trials.registry_geometry & trials.status.eq("ok")]
    for passed, group in rows.groupby("convergence_criterion_met"):
        axes[0].scatter(group.separation_as, group.final_sep_error_uas,
                        marker="o" if passed else "x", alpha=.65,
                        color=COLORS["Retrieval"], label="Converged" if passed else "Nonconverged")
    axes[0].axhline(0, color=".5", linewidth=.8)
    axes[0].legend()
    summary = summary.loc[~summary.registry_geometry].sort_values("separation_as")
    axes[1].plot(summary.separation_as, summary.fisher_sigma_uas, "o-", color=COLORS["Fisher"],
                 label="Fisher σ")
    axes[1].plot(summary.separation_as, summary.empirical_sd_uas, "s-", color=COLORS["Retrieval"],
                 label="Empirical sample SD")
    axes[1].legend()
    axes[0].set_ylabel("Signed endpoint error (µas)")
    axes[1].set_ylabel("Separation uncertainty (µas)")
    for ax in axes:
        ax.set_xlabel("Separation (arcsec)")
    return fig


def detector_amplitude(stats):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, varying, fixed, xlabel in [
        (axes[0], "position", "gain", "Position input SD (mpixel per axis)"),
        (axes[1], "gain", "position", "Gain input SD (parts per thousand)"),
    ]:
        for value, rows in stats.groupby(fixed):
            rows = rows.sort_values(varying)
            ax.plot(rows[varying] * 1000, rows.rmse_uas, "o-", label=f"{fixed} SD {value:.4f}")
        ax.set(xlabel=xlabel, ylabel="Static ensemble separation RMS (µas)")
        ax.legend(fontsize=8)
    return fig


def pointing_covariance(rows, component="combined"):
    pairs = rows.loc[rows.component.eq(component) & rows.status.eq("ok")]
    matrix = pairs.pivot(index="map_id", columns="location", values="separation_uas").dropna()
    fig, ax = plt.subplots(figsize=(5.4, 4.6), layout="constrained")
    image = ax.imshow(matrix.corr(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(xticks=range(len(matrix.columns)), yticks=range(len(matrix.columns)),
           xticklabels=matrix.columns, yticklabels=matrix.columns,
           xlabel="Pointing location ID", ylabel="Pointing location ID",
           title=f"{component.capitalize()} separation bias · {len(matrix)} paired maps")
    fig.colorbar(image, ax=ax, label="Spatial correlation")
    return fig


def temporal_plot(curves):
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for model, rows in curves.groupby("model", sort=False):
        ax.loglog(rows.visits, rows.fraction_visit_rms, label=model)
    ax.set(xlabel="Visits in illustrative schedule", ylabel="Scalar-mean RMS / single-visit RMS")
    ax.legend(fontsize=8)
    return fig


def scalar_mean_uncertainty(times_day, tau_day, correlated_uas, white_uas, floor_uas):
    """Equal-weight homogeneous exponential residual plus white noise and a common floor."""
    times_day = np.asarray(times_day)
    if not len(times_day) or tau_day <= 0:
        raise ValueError("Use at least one visit and a positive correlation timescale.")
    lag = np.abs(times_day[:, None] - times_day)
    corr = np.exp(-lag / tau_day)
    covariance = correlated_uas**2 * corr + floor_uas**2
    covariance.flat[::len(times_day) + 1] += white_uas**2
    weights = np.full(len(times_day), 1 / len(times_day))
    return np.sqrt(weights @ covariance @ weights)


def budget_plot(categories):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    variance = categories.printed_mission_uas**2
    for ax, values, units in [(axes[0], categories.printed_mission_uas, "Printed mission term (µas)"),
                              (axes[1], 100 * variance / variance.sum(), "Share of category RSS variance (%)")]:
        ax.barh(categories.category, values, color=COLORS["CBE"])
        ax.set_xlabel(units)
        ax.invert_yaxis()
    return fig


def grating_calculator(cycles, wavelength_nm, aperture_m, amplitude_rad):
    """Small-angle scalar diffraction, two equal independent sinusoidal phase components."""
    spatial_frequency = cycles / aperture_m
    dispersion = 206264.806247 * spatial_frequency * 1e-9
    # Four pure axial first orders in carrier coordinates. Mixed orders are excluded.
    efficiency = 4 * (jv(0, amplitude_rad) * jv(1, amplitude_rad))**2
    return pd.Series({"period (µm)": 1e6 / spatial_frequency,
                      "first-order displacement (arcsec)": dispersion * wavelength_nm,
                      "dispersion (arcsec/nm)": dispersion,
                      "ideal first-order efficiency (%)": 100 * efficiency,
                      "diffraction-element resolving scale (λ/Δλ)": cycles})
