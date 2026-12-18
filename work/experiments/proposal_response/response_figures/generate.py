"""Generate response composites, standalone panels, and numerical comparisons."""

import argparse
from functools import partial
from importlib import import_module
from pathlib import Path
import json
from time import perf_counter

from style import A05_CORR_LINTHRESH, A05_SIZE, A05_WIDE_SIZE, DPI, LAYOUT, OUT, RC, SIZES

import matplotlib.pyplot as plt
import numpy as np

import panels as p
from data import (
    C05, comparison_tables, field_coverage, native_observability, pupil_results,
    retrieval_histories, save_pupil_comparison,
)

OUT_SOURCE = Path(__file__).resolve().parent

A05_STEM = "A05_observability_v2"
STEMS = {"C01": "C01_calibration_sensitivity",
         "C02": "C02_retrieval_validation", "C05": "C05_binary_overlap"}


def canvas(size, rows, cols, **kwargs):
    fig = plt.figure(figsize=size, layout="constrained")
    fig.get_layout_engine().set(**LAYOUT)
    return fig, fig.add_gridspec(rows, cols, **kwargs)


def save(fig, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=DPI)
    plt.close(fig)


def composite(key, functions, slots, fig, panel_sizes):
    stem = STEMS[key]
    for fn, slot in zip(functions, slots):
        fn(fig, slot)
    save(fig, stem)
    for letter, size, fn in zip("abcd", panel_sizes, functions):
        panel, grid = canvas(size, 1, 1)
        fn(panel, grid[0])
        save(panel, f"panels/{stem}_{letter}")


def generate_c05_v2():
    panels = (
        ("C05_target_psfs_v2", p.target_psfs, (7.5, 2.65)),
        ("C05_separation_contrast_v2", partial(p.contrast_sweep, revised=True), (4, 2.65)),
        ("C05_equal_flux_targets_v2", partial(p.equal_flux_targets, revised=True), (4, 2.65)),
    )
    fig, grid = canvas((7.5, 5.05), 2, 2, height_ratios=[1.12, 1])
    for (_, draw, _), slot in zip(panels, (grid[0, :], grid[1, 0], grid[1, 1])):
        draw(fig, slot)
    save(fig, "C05_binary_overlap_v2")
    for stem, draw, size in panels:
        fig, grid = canvas(size, 1, 1)
        draw(fig, grid[0])
        save(fig, f"panels/{stem}")


def generate_a05(linthresh):
    # Import the helpers before making axes, retaining the response typography.
    with plt.rc_context():
        import_module("dluxshera.plot.plotting")

    dp, neutral = native_observability(OUT)
    paths, curves = retrieval_histories()
    # The lower middle trial is tied for nearest the median absolute endpoint.
    rank = np.argsort(abs(curves[:, -1]), kind="stable")
    representative = rank[(len(rank) - 1) // 2]
    psf = partial(p.psf_signatures, data=dp)
    corr = partial(p.parameter_correlations, data=dp, linthresh=linthresh)
    gain = partial(p.pupil_gain, dp=dp, neutral=neutral)
    ensemble = partial(p.static_retrieval, curves=curves)
    single = partial(ensemble, mode="single", representative=representative)
    linear = partial(ensemble, mode="linear")

    for suffix, convergence in (("", ensemble), ("_single_trial", single),
                                 ("_linear_ensemble", linear)):
        fig, grid = canvas(A05_SIZE, 2, 2, width_ratios=[1.53, 1], height_ratios=[1.42, 1])
        for fn, slot in zip((psf, corr, gain, convergence), grid):
            fn(fig, slot)
        save(fig, A05_STEM + suffix)

    fig, grid = canvas(A05_WIDE_SIZE, 2, 1, height_ratios=[1, 1])
    psf(fig, grid[0])
    lower = grid[1].subgridspec(1, 2, width_ratios=[1, 1.35])
    right = lower[1].subgridspec(2, 1)
    for fn, slot in zip((corr, gain, ensemble), (lower[0], right[0], right[1])):
        fn(fig, slot)
    save(fig, A05_STEM + "_wide")

    for suffix, fn, size in (
        ("a", psf, (6.4, 3.7)), ("b", corr, (3.2, 3.2)), ("c", gain, (4.5, 2.3)),
        ("d", ensemble, (3.2, 2.3)), ("d_single_trial", single, (3.2, 2.3)),
        ("d_linear_ensemble", linear, (3.2, 2.3)),
    ):
        fig, grid = canvas(size, 1, 1)
        fn(fig, grid[0])
        save(fig, f"panels/{A05_STEM}_{suffix}")

    return {
        "@A05_LINTHRESH@": f"{linthresh:g}",
        "@A05_TRIAL@": paths[representative].relative_to(C05).parent.as_posix(),
        "@A05_ENDPOINT@": f"{curves[representative, -1]:+.2f}",
        "@A05_MEDIAN_ABS@": f"{np.median(abs(curves[:, -1])):.2f}",
    }


def generate_a05_v3(vmin):
    with plt.rc_context():
        import_module("dluxshera.plot.plotting")

    dp, neutral = native_observability(OUT)
    _, curves = retrieval_histories()
    rank = np.argsort(abs(curves[:, -1]), kind="stable")
    representative = rank[(len(rank) - 1) // 2]
    stem = "A05_observability_v3_single_trial"
    fig, grid = canvas((7.5, 4.9), 2, 2, width_ratios=[1.46, 1], height_ratios=[1.28, 1])
    fig.get_layout_engine().set(hspace=.02)
    p.psf_signatures(fig, grid[0, 0], dp, compact=True)
    p.absolute_correlations(fig, grid[0, 1], dp, vmin=vmin)
    p.pupil_gain(fig, grid[1, 0], dp, neutral, grid=True)
    p.static_retrieval(fig, grid[1, 1], curves, mode="single", representative=representative)
    save(fig, stem)

    panel, grid = canvas((3.3, 3.15), 1, 1)
    p.absolute_correlations(panel, grid[0], dp, vmin=vmin)
    save(panel, f"panels/{stem}_b")
    caption_path = OUT / "captions.md"
    template = (OUT_SOURCE / "captions.md").read_text()
    marker = "## A05_observability_v2"
    v3_caption = template.split(marker, 1)[0].replace("@A05_V3_FLOOR@", f"{vmin:g}")
    _, previous = caption_path.read_text().split(marker, 1)
    caption_path.write_text(v3_caption + marker + previous)


def generate_a05_standalone():
    with plt.rc_context():
        import_module("dluxshera.plot.plotting")
    dp, neutral = native_observability(OUT)

    fig, grid = canvas((5.5, 5), 1, 1)
    p.parameter_correlations(fig, grid[0], dp, standalone=True)
    save(fig, "A05_normalized_correlation_matrix")

    fig, grid = canvas((6.4, 3.2), 1, 1)
    p.pupil_gain(fig, grid[0], dp, neutral, standalone=True)
    save(fig, "A05_relative_dp_precision_gain")


def write_docs(replacements, *, a05_only=False):
    roi_caption = ("All seven targets use the expanded 384² detector field in (c)."
                   if (C05 / "response_roi/manifest.json").exists()
                   else "Panel (c) uses the nominal 256² field. 61 Cyg (*) is strongly clipped.")
    replacements = {**replacements, "@C05_ROI@": roi_caption}
    for name in ("captions.md", "manifest.md"):
        template = (OUT_SOURCE / name).read_text()
        path = OUT / name
        if name == "captions.md":
            marker = "## A05_observability_v2"
            template = marker + template.split(marker, 1)[1]
            if path.exists():
                template = path.read_text().split(marker, 1)[0] + template
        for token, value in replacements.items():
            template = template.replace(token, value)
        if a05_only and path.exists():
            c01 = "## C01_calibration_sensitivity" if name == "captions.md" else "| C01_calibration_sensitivity"
            prefix = template.split(c01, 1)[0]
            path.write_text(prefix + c01 + path.read_text().split(c01, 1)[1])
        else:
            path.write_text(template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c05-v2", action="store_true",
                        help="Render the revised C05 figure and panels from saved artifacts.")
    parser.add_argument("--a05-standalone", action="store_true", help="Render the two standalone A05 plots.")
    parser.add_argument("--a05-v3", action="store_true", help="Render only the A05 v3 single-trial figure.")
    parser.add_argument("--a05-correlation-vmin", type=float, default=1e-4)
    parser.add_argument("--a05-only", action="store_true",
                        help="Render only A05 from the existing native likelihood and retrieval artifacts.")
    parser.add_argument("--a05-correlation-linthresh", type=float, default=A05_CORR_LINTHRESH)
    args = parser.parse_args()
    if not 0 < args.a05_correlation_linthresh < 1:
        parser.error("--a05-correlation-linthresh must lie between 0 and 1")

    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "panels").mkdir(exist_ok=True)
    plt.rcParams.update(RC)
    if args.c05_v2:
        generate_c05_v2()
        return
    if args.a05_standalone:
        generate_a05_standalone()
        return
    if args.a05_v3:
        if not 0 < args.a05_correlation_vmin < 1:
            parser.error("--a05-correlation-vmin must lie between 0 and 1")
        generate_a05_v3(args.a05_correlation_vmin)
        return
    if args.a05_only:
        replacements = generate_a05(args.a05_correlation_linthresh)
        write_docs(replacements, a05_only=True)
        print(f"Generated four A05 composites and six standalone panels in {perf_counter()-started:.1f} s.")
        return

    table, data = pupil_results()
    save_pupil_comparison(OUT, table, data)
    npix = max(table.pupil_npix)
    replacements = generate_a05(args.a05_correlation_linthresh)

    fig, grid = canvas(SIZES["C01"], 2, 2)
    composite("C01", [partial(p.detector_amplitude, field="position"),
                      partial(p.detector_amplitude, field="gain"), p.detector_correlation, p.detector_nods],
              grid, fig, [(3.5, 2.2)]*4)

    fig, grid = canvas(SIZES["C02"], 1, 3)
    composite("C02", [p.pilot_separation, p.pilot_state, p.replicated_retrieval],
              grid, fig, [(3.5, 2.6)]*3)

    fig, grid = canvas(SIZES["C05"], 2, 2, height_ratios=[.8, 1.2])
    composite("C05", [p.binary_images, p.contrast_sweep, p.equal_flux_targets],
              [grid[0, :], grid[1, 0], grid[1, 1]], fig, [(7, 1.6), (4, 2.65), (4, 2.65)])

    alternatives = {"C01_wfe_sensitivity": p.historical_wfe, "C01_spatial_detector_maps": p.detector_spatial,
                    "C05_relative_uncertainty": partial(p.contrast_sweep, relative=True),
                    "C05_native_vs_equal_flux": partial(p.equal_flux_targets, native=True)}
    for name, fn in alternatives.items():
        fig, grid = canvas((4.4, 2.7), 1, 1)
        fn(fig, grid[0])
        save(fig, f"panels/{name}")

    for name, comparison in comparison_tables():
        comparison.to_csv(OUT / f"C05_{name}.csv", index=False)
    field_coverage().to_csv(OUT / "C05_61Cyg_field_coverage.csv", index=False)
    roi = (C05 / "response_roi/manifest.json").exists()
    write_docs(replacements)
    (OUT / "build.json").write_text(json.dumps(dict(a05_pupil_npix=int(npix), c05_target_roi=384 if roi else 256,
                                                   wall_seconds=perf_counter()-started), indent=2) + "\n")
    print(f"Generated seven composites and 20 standalone panels in {perf_counter()-started:.1f} s.")

if __name__ == "__main__":
    main()
