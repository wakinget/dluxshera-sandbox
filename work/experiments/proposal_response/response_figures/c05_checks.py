"""Run targeted static Fisher checks. Figure regeneration is independent of this script."""

import argparse
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in
                ("A05_adora_methodology/scripts", "C05_binary_overlap")]
from pupil_sampling_study import build_system_at
from equal_flux_study import KEYS, TARGETS, evaluate_case, SheraBinder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pupil", "roi"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        parser.error("Choose an unused output directory.")
    jax.config.update("jax_enable_x64", True)
    started = perf_counter()
    pupil, roi = (512, 256) if args.mode == "pupil" else (256, 384)
    _, alpha, _ = build_system_at("ALPHA_CEN", pupil, roi)
    flux = float(alpha.get("source.log_flux_total"))
    plate_scale = float(alpha.get(KEYS[6]))
    labels = [*KEYS[:7], *(f"{key}[Z{n}]" for key in KEYS[7:] for n in range(4, 12))]
    targets = ("ALPHA_CEN", "XI_BOO", "36_OPH") if args.mode == "pupil" else TARGETS
    cases = [(f"{target}/equal_flux", target, {}) for target in targets]
    if args.mode == "pupil":
        cases += [(f"sep_{sep}/contrast_{ratio}", "ALPHA_CEN",
                   {KEYS[0]: sep, KEYS[3]: 90., KEYS[5]: ratio})
                  for sep, ratio in itertools.product((4.69, 16.), (.991, 7.015))]
    else:
        cases += [(f"{target}/native", target, {}) for target in ("61_CYG", "HR_2667_2668", "XI_BOO")]
    results = {}
    for name, target, updates in cases:
        t0 = perf_counter()
        system, store, binder = build_system_at(target, pupil, roi)
        if not name.endswith("/native"):
            updates[KEYS[4]] = flux
        store = store.replace(updates)
        binder = SheraBinder(system, binder.forward_spec, store)
        scale = float(store.get(KEYS[6]))
        assert np.isclose(scale, plate_scale)
        scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4,
                           float(store.get(KEYS[5])) * 1e-4, scale * 1e-4, *([1.] * 16)])
        case, image = evaluate_case(system, store, binder, scales, labels)
        assert image.shape == (roi, roi)
        photons = case["incident_component_photons"]
        assert np.isclose(photons[0] / photons[1], case["contrast_a_to_b"])
        if not name.endswith("/native"):
            assert np.isclose(case["incident_total_photons"], 10**flux)
        edge = image.copy()
        edge[5:-5, 5:-5] = 0
        case.update(wall_s=perf_counter() - t0, outer_five_pixel_fraction=float(edge.sum()/image.sum()))
        path = args.output / name
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "image.npz", model=image)
        (path / "summary.json").write_text(json.dumps(case, indent=2) + "\n")
        results[name] = case
        print(name, case["wall_s"], case["captured_fraction"],
              case["information"]["1800s"]["A4"]["repeated_marginal_sigma_uas"], flush=True)
    (args.output / "manifest.json").write_text(json.dumps(dict(
        pupil_npix=pupil, detector_npix=roi, detector_scale_as_per_pixel=plate_scale,
        alpha_incident_photons_per_frame=10**flux, wall_s=perf_counter() - started,
        command_argv=sys.argv, cases=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
