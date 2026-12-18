"""Complementary A05 pupil comparisons. Run from the repository root."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from analyze import FRAMES, SHORT, decompose, write_csv, write_json
from render_reference import KEYS, build_system, git, jax, jnp, render_case

EVEN = [7, 8, 9, 14, 15, 16, 17, 22]
STATES = (("zero", 0., 5201, None), ("one_nm", 1., 5201, None),
          ("seed_5202", 0.3, 5202, None), ("seed_5203", 0.3, 5203, None),
          ("spectral_11", 0.3, 5201, 11))


def run(output):
    jax.config.update("jax_enable_x64", True)
    output.mkdir(parents=True, exist_ok=True)
    cases = {}
    start = perf_counter()
    for name, norm, seed, wavelength_count in STATES:
        system, store, binder = build_system("ALPHA_CEN", wavelength_count)
        point = np.concatenate([np.atleast_1d(store.get(key)) for key in KEYS])
        rng = np.random.default_rng(seed)
        for i in (7, 15):
            draw = rng.normal(size=8)
            point[i:i + 8] = norm * draw / np.linalg.norm(draw)
        scales = np.array([1e-4, 1e-3, 1e-3, 1e-4, 1e-4, point[5]*1e-4, point[6]*1e-4, *([1.]*16)])
        labels = [*KEYS[:7], *(f"{k}[Z{n}]" for k in KEYS[7:] for n in range(4, 12))]
        for pupil in ("dp", "no_dp"):
            path = output / name / pupil
            path.mkdir(parents=True)
            optics = binder.optics
            config = system
            if pupil == "no_dp":
                optics = optics.set("p1_layers.dp.opd", jnp.zeros_like(optics.dp.opd))
                config = {**system, "optics": {**system["optics"], "dp_path": None,
                                               "dp_override": "zero M1 DP OPD at runtime"}}
            result = render_case(config, binder, optics, point, scales, labels, path)
            cases[f"{name}/{pupil}"] = {"norm_nm": norm, "seed": seed, **result}
            print(name, pupil, result["case_wall_s"], flush=True)
    write_json(output / "run.json", {"argv": [sys.executable, *sys.argv], "revision": git("rev-parse", "HEAD"),
               "jax": jax.__version__, "device": str(jax.devices()[0]), "wall_s": perf_counter()-start, "cases": cases})


def diagnostics(fisher, threshold=1e-10):
    eigen, vectors, keep, covariance = decompose(fisher, threshold)
    projection = np.linalg.norm(vectors[:, ~keep], axis=1)
    sigma = np.full(len(fisher), np.nan)
    # A coordinate orthogonal to the discarded subspace remains estimable.
    estimable = projection < 1e-8
    sigma[estimable] = np.linalg.norm(vectors[estimable][:, keep] / np.sqrt(eigen[keep]), axis=1)
    return eigen, vectors, keep, covariance, projection, sigma


def summarize(output):
    rows, modes, groups = [], [], []
    for name in ["reference", *(state[0] for state in STATES)]:
        for pupil in ("dp", "no_dp"):
            path = output / name / pupil
            artifact = path / "image_jacobian.npz" if name != "reference" else (
                output.parent / "jacobians" / pupil / "image_jacobian.npz")
            with np.load(artifact) as data:
                scale, point, labels = data["scales"], data["truth"], data["labels"]
                design = (data["jacobian_weighted"] * scale).reshape(-1, len(scale))
                fisher = design.T @ design
            eig, vec, keep, cov, proj, sigma = diagnostics(fisher)
            units = np.array([1e6, 1., 1., 1., 1., 1., 1e6/point[6], *([1.]*16)])
            conversion = units * scale / np.sqrt(FRAMES)
            cond = conversion / np.sqrt(np.diag(fisher))
            marginal = sigma * conversion
            rows.append(dict(state=name, pupil=pupil, rank=int(keep.sum()),
                             relative_min_eigenvalue=eig[0]/eig[-1],
                             rank_at_1e_8=int(np.count_nonzero(eig > 1e-8*eig[-1])),
                             rank_at_1e_12=int(np.count_nonzero(eig > 1e-12*eig[-1])),
                             sep_cond_uas=cond[0], sep_marg_uas=marginal[0],
                             scale_cond_ppm=cond[6], scale_marg_ppm=marginal[6],
                             sep_discarded_projection=proj[0], scale_discarded_projection=proj[6]))
            for i, label in enumerate(labels):
                modes.append(dict(state=name, pupil=pupil, parameter=str(label), short=SHORT[i],
                                  parity=("even" if i in EVEN else "odd") if i >= 7 else "",
                                  conditional_information_per_scaled_unit_per_frame=fisher[i, i],
                                  marginalized_information_per_scaled_unit_per_frame=1/sigma[i]**2,
                                  conditional_sigma_1800s=cond[i], marginal_sigma_1800s=marginal[i],
                                  discarded_projection=proj[i]))
            for mirror, indices in (("M1", range(7, 15)), ("M2", range(15, 23))):
                for parity in ("even", "odd"):
                    subset = [i for i in indices if (i in EVEN) == (parity == "even")]
                    identifiable = np.isfinite(sigma[subset])
                    groups.append(dict(
                        state=name, pupil=pupil, mirror=mirror, parity=parity,
                        identifiable=int(identifiable.sum()), columns=len(subset),
                        median_conditional_information=np.median(np.diag(fisher)[subset]),
                        median_marginal_information=(np.median(1/sigma[subset]**2)
                                                     if identifiable.all() else None),
                    ))
            path.mkdir(parents=True, exist_ok=True)
            arrays = dict(fisher_scaled=fisher, eigenvalues=eig, eigenvectors=vec, retained=keep,
                          discarded_projection=proj, labels=labels, scales=scale, reference=point)
            if cov is not None:
                arrays["covariance_scaled"] = cov
            np.savez_compressed(path / "information.npz", **arrays)
    write_csv(output / "observability.csv", rows)
    write_csv(output / "parameter_information.csv", modes)
    write_csv(output / "parity_information.csv", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        run(args.output)
    summarize(args.output)
