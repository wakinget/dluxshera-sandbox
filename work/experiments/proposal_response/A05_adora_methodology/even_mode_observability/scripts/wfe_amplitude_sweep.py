"""A05 even-mode investigation, P1 step 7: sensitivity versus nominal WFE amplitude.

Scales a fixed documented low-order WFE realization (A05's seeded 5201 draw)
across norms 0/0.01/0.1/0.3/1.0 nm RMS per mirror, for an on-axis single star
and the nominal Alpha Cen binary, DP and no-DP, and reports conditional
Fisher information for Z4/Z5/Z6/Z7/Z11.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

import common as c

NPIX = 256
WFE_NORMS_NM = (0.0, 0.01, 0.1, 0.3, 1.0)
SEPARATION_AS, POSITION_ANGLE_DEG = 9.765, 14.508
NOLL_INDICES = tuple(range(4, 12))
WFE_KEYS = ("optics.primary.zernike_coeffs_nm", "optics.secondary.zernike_coeffs_nm")


def configuration(source_kind, norm_nm):
    kwargs = dict(npix=NPIX, m1_wfe_norm_nm=norm_nm, m2_wfe_norm_nm=norm_nm)
    if source_kind == "single_star":
        return c.build_system_at("single_star", x_position_as=0.0, y_position_as=0.0, **kwargs)
    return c.build_system_at("binary_target", separation_as=SEPARATION_AS,
                              position_angle_deg=POSITION_ANGLE_DEG, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for source_kind in ("single_star", "binary_target"):
        for norm_nm in WFE_NORMS_NM:
            system, store, binder = configuration(source_kind, norm_nm)
            point = np.concatenate([np.atleast_1d(binder.base_forward_store.get(k)) for k in WFE_KEYS])
            labels = [*(f"M1[Z{n}]" for n in NOLL_INDICES), *(f"M2[Z{n}]" for n in NOLL_INDICES)]
            scales = np.ones(16)
            case_dir = args.output / f"{source_kind}_norm_{norm_nm:.3f}"
            case_dir.mkdir(parents=True, exist_ok=True)
            for pupil_name, optics in (("dp", binder.optics), ("no_dp", c.zero_dp(binder.optics))):
                jac = c.render_and_jacobian(system, binder, optics, point, scales, labels, keys=WFE_KEYS)
                np.savez_compressed(case_dir / f"{pupil_name}.npz", **jac)
                design = jac["jacobian_weighted"].reshape(-1, 16)
                conditional = (design ** 2).sum(axis=0)
                for noll in (4, 5, 6, 7, 11):
                    m1_pos = NOLL_INDICES.index(noll)
                    rows.append({
                        "source_kind": source_kind, "wfe_norm_nm": norm_nm, "pupil": pupil_name,
                        "noll": noll, "conditional_fisher_M1": float(conditional[m1_pos]),
                    })
    (args.output / "wfe_amplitude_sweep.csv").write_text(
        "source_kind,wfe_norm_nm,pupil,noll,conditional_fisher_M1\n" +
        "\n".join(f"{r['source_kind']},{r['wfe_norm_nm']},{r['pupil']},{r['noll']},"
                   f"{r['conditional_fisher_M1']}" for r in rows) + "\n")
    summary = {"npix": NPIX, "wfe_norms_nm": WFE_NORMS_NM, "wall_s": perf_counter() - started}
    (args.output / "wfe_amplitude_sweep_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
