"""A05 even-mode investigation, step 8: conditional vs marginalized DP benefit.

Reuses the 16-column (M1+M2 Zernike) Jacobians already saved by
``field_diversity.py`` for S1 (on-axis single star) and S4 (nominal Alpha Cen
binary) to build a two-level nested active-set comparison for a representative
even mode (M1 Z4), the odd-mode control (M1 Z7), and M1 Z11 (the mode flagged
in existing A05 results as favoring the phase-neutral pupil after
marginalization):

  A. coefficient alone (conditional sigma only)
  B. + the same mirror's other 7 modes (single-mirror marginalization)
  C. + the corresponding mode and all modes on the other mirror (full 16)

Reports conditional and marginalized DP precision gain side by side as
distinct ratios (they differ by a square root in information terms), and
explicitly withholds/flags marginal gains when the relevant Fisher submatrix
is rank-deficient at the adopted cutoff, rather than substituting an
arbitrary finite value.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import common as c

NOLL_INDICES = tuple(range(4, 12))
RANK_RTOL = 1e-10
TARGET_NOLLS = (4, 7, 11)


def sigma_conditional_marginal(fisher, index, rtol=RANK_RTOL):
    conditional = 1.0 / np.sqrt(fisher[index, index]) if fisher[index, index] > 0 else np.inf
    eigenvalues, vectors, keep, covariance = c.decompose(fisher, rtol)
    if covariance is None:
        return conditional, None, False
    return conditional, float(np.sqrt(covariance[index, index])), True


def load_fisher(field_diversity_root, case_name, pupil_name):
    with np.load(field_diversity_root / case_name / f"{pupil_name}.npz") as data:
        scales = data["scales"]
        design = data["jacobian_weighted"] * scales
        design = design.reshape(-1, len(scales))
    return design.T @ design


def nested_gain_for(fisher16, target_noll, mirror="M1"):
    idx_full = NOLL_INDICES.index(target_noll) + (0 if mirror == "M1" else 8)
    mirror_slice = slice(0, 8) if mirror == "M1" else slice(8, 16)
    idx_in_mirror = NOLL_INDICES.index(target_noll)

    fisher_single_mirror = fisher16[mirror_slice, mirror_slice]
    cond_a, marg_a, full_rank_a = sigma_conditional_marginal(fisher_single_mirror, idx_in_mirror)
    cond_b, marg_b, full_rank_b = sigma_conditional_marginal(fisher16, idx_full)

    return {
        "A_coefficient_alone": {"conditional_sigma": cond_a},
        "B_single_mirror_marginalized": {
            "conditional_sigma": cond_a, "marginal_sigma": marg_a, "full_rank": full_rank_a,
        },
        "C_both_mirrors_marginalized": {
            "conditional_sigma": cond_b, "marginal_sigma": marg_b, "full_rank": full_rank_b,
        },
    }


def dp_gains(dp_result, no_dp_result):
    gains = {}
    for level in ("A_coefficient_alone", "B_single_mirror_marginalized", "C_both_mirrors_marginalized"):
        cond_dp = dp_result[level]["conditional_sigma"]
        cond_no_dp = no_dp_result[level]["conditional_sigma"]
        conditional_gain = (cond_no_dp / cond_dp) if (cond_dp not in (0, np.inf) and cond_dp > 0) else None
        marg_dp = dp_result[level].get("marginal_sigma")
        marg_no_dp = no_dp_result[level].get("marginal_sigma")
        if marg_dp is not None and marg_no_dp is not None and marg_dp > 0:
            marginal_gain = marg_no_dp / marg_dp
            undefined_reason = None
        else:
            marginal_gain = None
            undefined_reason = (
                "N/A at this active set (no marginalization requested)" if "marginal_sigma" not in dp_result[level]
                else "rank-deficient Fisher submatrix at the adopted cutoff; marginal sigma withheld"
            )
        gains[level] = {"conditional_dp_gain": conditional_gain, "marginal_dp_gain": marginal_gain,
                         "marginal_undefined_reason": undefined_reason}
    return gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--field-diversity-root", type=Path, required=True,
                         help="Path to the field_diversity.py output directory (for saved S1/S4 Jacobians).")
    args = parser.parse_args()
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for case_name in ("S1_on_axis", "S4_binary_nominal"):
        case_results = {}
        fishers = {pupil: load_fisher(args.field_diversity_root, case_name, pupil) for pupil in ("dp", "no_dp")}
        for target_noll in TARGET_NOLLS:
            per_mirror = {}
            for mirror in ("M1", "M2"):
                nested = {pupil: nested_gain_for(fishers[pupil], target_noll, mirror) for pupil in ("dp", "no_dp")}
                gains = dp_gains(nested["dp"], nested["no_dp"])
                per_mirror[mirror] = {"values": nested, "gains": gains}
            case_results[f"Z{target_noll}"] = per_mirror
        all_results[case_name] = case_results

    (args.output / "conditional_vs_marginal.json").write_text(json.dumps(all_results, indent=2, allow_nan=False) + "\n")
    summary = {"wall_s": perf_counter() - started, "target_nolls": TARGET_NOLLS}
    (args.output / "conditional_vs_marginal_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    for case_name, case_results in all_results.items():
        for noll_label, per_mirror in case_results.items():
            for mirror, data in per_mirror.items():
                print(case_name, noll_label, mirror, json.dumps(data["gains"]))


if __name__ == "__main__":
    main()
