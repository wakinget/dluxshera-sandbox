"""Compare synthetic detector structures at equal realized per-map RMS."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import jax
import numpy as np
from scipy.ndimage import gaussian_filter

from run import (OUTPUT, Projection, Renderer, csv_write, design_matrix, dump,
                 git, metrics, paired_maps, standardized_maps)


def make_maps(white, structure):
    centered = white - white.mean(axis=(1, 2), keepdims=True)
    if structure in ("smooth_1px", "smooth_4px"):
        sigma = 1 if structure == "smooth_1px" else 4
        centered = gaussian_filter(centered, (0, sigma, sigma), mode="wrap")
    if structure == "row_gain":
        centered[2] = centered[2].mean(axis=1, keepdims=True)
    if structure == "column_gain":
        centered[2] = centered[2].mean(axis=0, keepdims=True)
    return centered / np.sqrt(np.mean(centered**2, axis=(1, 2), keepdims=True))


def autocorrelation(maps):
    spectrum = abs(np.fft.fft2(maps, axes=(-2, -1)))**2
    correlation = np.fft.fftshift(np.fft.ifft2(spectrum, axes=(-2, -1)).real, axes=(-2, -1))
    y, x = np.array(maps.shape[1:])//2
    return correlation / correlation[:, y:y+1, x:x+1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT/"ensemble")
    args = parser.parse_args()
    out = args.root / "spatial_structure"
    out.mkdir()
    jax.config.update("jax_enable_x64", True)
    start = perf_counter()
    renderer = Renderer()
    with np.load(args.root/"reference/reference.npz") as ref:
        variance, truth = ref["variance"], ref["image"]
        projection = Projection(design_matrix(ref["jacobian_scaled"], variance))
        np.testing.assert_array_equal(ref["physical"], renderer.physical)
    prepared = renderer.illumination(renderer.point)
    unwarped = np.asarray(renderer.warp(prepared, renderer.zeros))
    classes = ["white_centered", "smooth_1px", "smooth_4px", "row_gain", "column_gain"]
    rows, aggregate = [], []
    for structure in classes:
        values = []
        for i in range(32):
            maps = make_maps(standardized_maps(i, truth.shape), structure)
            displaced = np.asarray(renderer.warp(prepared, paired_maps(maps, .001, 0)))
            gain = np.maximum(renderer.physical[2] + .001*maps[2], 0.)
            projections = [projection.solve(((truth-model)/np.sqrt(variance)).ravel())[0]
                           * renderer.scales[0]*1e6
                           for model in (displaced*renderer.physical[2], unwarped*gain, displaced*gain)]
            rows.append(dict(structure=structure, map_id=i, position_uas=projections[0],
                             gain_uas=projections[1], combined_uas=projections[2]))
            values.append(projections)
            if i == 0:
                np.savez_compressed(out/f"{structure}.npz", maps=maps,
                                    spatial_autocorrelation=autocorrelation(maps))
        for c, term in enumerate(("position", "gain", "combined")):
            aggregate.append(dict(structure=structure, term=term, maps=len(values),
                                  **metrics(np.array(values)[:, c])))
    csv_write(out/"biases.csv", rows)
    csv_write(out/"summary.csv", aggregate)
    dump(out/"manifest.json", dict(command=[sys.executable,*sys.argv], source=git("hash-object", __file__),
                                  seconds=perf_counter()-start, input_rms=.001,
                                  position_units="detector pixel per axis", gain_units="fractional",
                                  normalization="Remove spatial mean and normalize every map to unit RMS.",
                                  filter="Periodic Gaussian smoothing with 1 and 4 pixel sigma or gain-only row/column averaging.",
                                  scope="Fixed central pointing; paired frozen white seeds; synthetic examples."))
    print("Spatial structure", perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
