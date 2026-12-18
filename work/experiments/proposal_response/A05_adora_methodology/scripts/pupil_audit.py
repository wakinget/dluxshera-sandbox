"""Inspect the native packaged phase map and test defocus sign in ADORA."""

import argparse
from pathlib import Path
from time import perf_counter

import dLux
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter

from analyze import write_json
from render_reference import ARCSEC_PER_RADIAN, ParameterStore, bind_optics, build_system, jax, jnp


def main(output):
    start = perf_counter()
    jax.config.update("jax_enable_x64", True)
    cfg, store, binder = build_system("ALPHA_CEN")
    optics = binder.optics.set("wf_npixels", int(binder.optics.wf_npixels)).set(
        "psf_npixels", int(binder.optics.psf_npixels))
    native = np.load(cfg["optics"]["dp_path"])
    pupil_diameter = cfg["optics"]["m1_diameter_m"]
    wavelength = cfg["optics"]["dp_design_wavelength_m"]
    fields = {"native": native, "model": np.asarray(optics.dp.opd) * 2 / wavelength}
    half_field = cfg["optics"]["psf_npix"] * float(store.get("optics.plate_scale_as_per_pix")) / 2
    figures, axs = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    summary = {"map": cfg["optics"]["dp_path"], "detector_half_width_as": half_field,
               "design_wavelength_nm": wavelength*1e9, "fourier_peaks": {}, "sign_test": {}}
    for row, (name, phase) in enumerate(fields.items()):
        n = phase.shape[0]
        coords = (np.arange(n) - (n-1)/2) / n
        aperture = np.hypot(coords[:, None], coords[None, :]) <= 0.5
        # Fraunhofer field of the DP with a circular aperture for locating carriers.
        field = aperture * np.exp(1j * np.pi * phase)
        psf = abs(np.fft.fftshift(np.fft.fft2(field)))**2 / aperture.sum()**2
        angle = np.fft.fftshift(np.fft.fftfreq(n, pupil_diameter/n)) * wavelength * ARCSEC_PER_RADIAN
        peak = (psf == maximum_filter(psf, size=5)) & (np.hypot(angle[:, None], angle[None, :]) > half_field)
        y, x = np.where(peak)
        order = np.argsort(psf[y, x])[-12:][::-1]
        summary["fourier_peaks"][name] = [
            {"x_as": angle[x[i]], "y_as": angle[y[i]], "relative_clear_peak": psf[y[i], x[i]]}
            for i in order]
        if name == "native":
            # Exclude low-angle astrometric structure and find the dominant carrier.
            remote = np.hypot(angle[:, None], angle[None, :]) > 70
            iy, ix = np.unravel_index(np.argmax(np.where(remote, psf, 0)), psf.shape)
            order_index = int(max(abs(ix - n//2), abs(iy - n//2)))
            summary["native_carrier"] = {
                "cycles_per_pupil": order_index,
                "period_um": pupil_diameter / order_index * 1e6,
                "positive_axis_angle_as_529p5_550_570p5_nm":
                    (order_index / pupil_diameter * np.array([529.5, 550., 570.5])
                     * 1e-9 * ARCSEC_PER_RADIAN).tolist(),
                "axis_peaks_by_harmonic": [
                    [float(psf[n//2+y*g, n//2+x*g]) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                    for g in (order_index, 2*order_index, 3*order_index) if g < n//2],
                "axis_peak_order": ["+X", "-X", "+Y", "-Y"],
                "model_pupil_nyquist_cycles_per_pupil": fields["model"].shape[0] / 2,
            }
        np.savez_compressed(output / f"pupil_{name}_fft.npz", intensity=psf, angle_as=angle)
        axs[row, 0].imshow(phase, cmap="gray", origin="lower")
        axs[row, 0].set_title(f"{name} phase · {n} samples")
        for col, limit in ((1, 30), (2, min(160, abs(angle[0])))):
            ax = axs[row, col]
            ax.imshow(np.log10(np.maximum(psf, 1e-10)), extent=[angle[0], angle[-1]]*2,
                      vmin=-8, vmax=-2, cmap="magma", origin="lower")
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit),
                   title="log$_{10}$ intensity / clear peak", xlabel="Angle (arcsec)")
            ax.add_patch(plt.Rectangle((-half_field, -half_field), half_field*2, half_field*2,
                                       ec="cyan", fc="none", lw=0.8))
    figures.savefig(output / "pupil_audit.png", dpi=155)
    with np.load(output / "zero/dp/image_jacobian.npz") as zero:
        variance = zero["variance"]
    key = "optics.primary.zernike_coeffs_nm"
    bind = ((key, binder.forward_spec.get(key).binding),)

    for name in ("dp", "no_dp"):
        optic = optics.set("p2_layers.m2_aperture.coefficients", jnp.zeros(8))
        if name == "no_dp":
            optic = optic.set("p1_layers.dp.opd", jnp.zeros_like(optic.dp.opd))

        @jax.jit
        def image(value):
            state = ParameterStore.from_dict({key: jnp.zeros(8).at[0].set(value)})
            return dLux.Telescope(bind_optics(optic, state, bind), binder.source, binder.detector).model()

        plus, minus, center = [np.asarray(image(amplitude)) for amplitude in (1., -1., 0.)]
        sigma = np.sqrt(variance)
        summary["sign_test"][name] = {
            "M1_defocus_plus_minus_nm": 1.,
            "plus_minus_image_weighted_l2_per_frame": float(np.linalg.norm((plus-minus)/sigma)),
            "even_about_zero_image_weighted_l2_per_frame": float(np.linalg.norm(((plus+minus)/2-center)/sigma)),
        }
        np.savez_compressed(output / f"sign_test_{name}.npz", plus=plus, minus=minus, zero=center)
    summary["wall_s"] = perf_counter() - start
    write_json(output / "pupil_audit.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
