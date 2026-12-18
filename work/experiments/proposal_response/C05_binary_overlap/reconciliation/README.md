# C05 reconciliation

The [results directory](../../../../../Results/binary_overlap_study/reconciliation/) contains the experiment manifests, per-case scaled Fisher matrices, combined tables and standalone figures. The controlled comparisons use 512 pupil samples and the seven-target table uses 256 so it can incorporate the existing expanded-ROI shot-plus-read forecasts. A 256-sample subset on the identical 384-pixel ROI tests pupil sensitivity. All likelihood-only results use the equivalent of 36,000 identical static 50 ms frames. In the controlled experiment, the 16″ case is a wide reference and retains diffraction-wing overlap.

## Reference model

The reference uses `SHERA_FLIGHT_3P_CONV` with the flight diffractive pupil and static detector layers. The manifest records the resolved configuration, fitted-plane coefficients and detector geometry. Seed 5201 gives each mirror a 0.3 nm coefficient-vector norm over Noll Z4–Z11 in the model's coefficient convention. Jitter and smear layers are removed. The 384 × 384 field spans 47.31145″ per axis at 0.1232069000″ per pixel and 4.6 µm physical pixel pitch (1.7664 mm per field axis). The model uses the standard expanded detector map builder, including reflect padding for maps with smaller support.

The Alpha Cen source supplies 10,366,968.335 photons per 50 ms, or 373,210,860,064.45 photons for 1,800 s. The registry component split is about 7.992 million A and 2.375 million B per frame, with F_A/F_B about 3.366. Each component's in-band spectral weights sum to unity over the same three wavelengths. Those weights distribute its share of the total incident flux before propagation. The detector sums in the tables are after finite-field capture and detector response, in electrons per 50 ms. The source reference is the geometric midpoint at X = Y = 0″. The modeled wavelengths are 529.5, 550.0 and 570.5 nm, and the maximum absolute DP OPD is 275 nm. In the model, PA 90° puts the A–B axis along detector X. The native registry comparison uses each target's own PA.

| Set | Free parameters |
| --- | --- |
| A1 | Separation |
| A2 | A1 plus midpoint X and Y, PA, log₁₀ total incident flux, and F_A/F_B |
| A3 | A2 plus plate scale |
| A4 | A3 plus eight Zernike coefficients on each of the primary and secondary mirrors |

## Photon-label reference

The code propagates the two physical component intensities through the same optical model used by the standard telescope, with their assigned photon counts and SEDs. It differentiates separate detector images and a summed image through the same global coordinates. The detector is applied once to the summed optical image and independently to each component for the additivity test. The standard telescope is also checked independently for the image and one mixed derivative direction at each separation. At additional flux ratios, linear component throughput gives the new images and image derivatives from the change in each component's physical photon allocation. The contrast column uses the derivative of that allocation at the new ratio. This preserves the midpoint, PA, scale and WFE definitions.

For independent Poisson pixels, with component means μ_A and μ_B, the Fisher difference per pixel is a weighted outer product of the difference between the two component score vectors. Its coefficient is μ_A μ_B / (μ_A + μ_B). This gives a positive semidefinite difference and Γ ≥ 1 for identifiable marginal uncertainties. The labeled experiment gives an ideal measurement with the component membership of each photon known on the same ROI. It retains a single geometry and a single set of instrument parameters. The `isolated_*_sigma_uas` columns therefore also track geometry-dependent calibration.

Scaled-coordinate Fisher rank uses an eigenvalue cutoff of 10⁻¹⁰ of the maximum eigenvalue. A block that falls below full numerical rank has blank likelihood-only marginal uncertainty, condition number, and penalty where required. Its discarded separation projection and eigenvalue extrema remain available for diagnosing the weak direction. Condition numbers refer to the listed parameter steps. A3/A2 isolates the effect of adding scale to the source fit. A4/A3 includes the extra WFE degrees of freedom.

## Historical evidence

The historical points come from Fig. 1 in `SHERA_C03_PMW.docx`. The source raster is archived with the results. Its caption reports a Monte Carlo uncertainty penalty relative to isolated stellar images for F_B/F_A = 0.3. The original arrays and run configuration were unavailable. The draft SHA-256 is `705d321df34906d84a4d322fdb0c451241fae54159e234cd99f3257a39d608b9`. Approximate values were read from the plotted marker centers, using the raster intersections at x = 176.5 px and 1412.5 px (0″ and 12.5″), and y = 866.4 px and 69.4 px (Γ = 1 and 1.8). The CSV preserves those marker coordinates and the historical comparison table gives the nearest sampled Fisher separation and the separation offset. Reading precision is a few pixels, approximately 0.03″ and 0.003 in Γ. The plotted historical dip below one near 10.2″ could reflect finite Monte Carlo precision or differences in the isolated construction. The source gives no uncertainty bars or trial count with which to distinguish these possibilities.

The reported ratio matches the model's exact A:B ratio of 10/3. The two source-only modes use different assumptions about source knowledge. Comparison of their trends with the historical series depends on the unknown historical fitted parameters, noise model, detector field, orientation and implementation of the isolated reference. The historical curve and the new Fisher curves are independent numerical results. The geometry-dependent A3/A4 uncertainty relative to 16″ answers a separate question from historical Γ.

## Science targets and model fidelity

The seven-target CSV presents photon-only forecasts and a separately labeled shot-plus-read comparison. For a fixed geometry and SED with incident-flux multiplier k, both the expected image and every Jacobian column are multiplied by k in these coordinates, so the Poisson Fisher matrix is multiplied by k and σ scales as 1/√k. Two direct renders and Jacobians test this for each distinct native/equal state. Shot-plus-read weighting uses the prior response convention and its 0.5 e⁻² variance floor. The already completed 384-pixel shot-plus-read values are reused after checking their images against the current render.

Native-flux forecasts combine brightness, contrast, SED and geometry. Equal-flux forecasts leave contrast, SED and geometry combined. The older campaign's [target demonstrations](../followup.md) add empirical evidence for Xi Boo, 36 Oph and Alpha Cen at their own photometry. Those runs produced signed endpoints of +23.90, −10.23 and −1.11 µas respectively, one converged draw per target. The combined CSV also includes the archived ten-draw 300 s endpoint statistics per target when the source table is available. Those matched full-fidelity simulations use truth-conditioned registration in the prescription and a different WFE and temporal model. The controlled 10-draw cases and the [archived retrieval audit](../evidence_audit.md) show why finite-sample retrieval scatter and static Fisher precision must be reported with their own assumptions.

Remaining limitations include spectral and pupil discretization, chromatic structure across three modeled channels, finite field and the padded detector calibration, fixed optical truth, omitted time-varying pointing and thermal state, and an ideal Poisson label reference. The older PA sweep samples orientation sensitivity at 256 pupil samples with a smaller detector and shot-plus-read noise. The present controlled sequence fixes PA at 90°. Registry geometry represents a nominal epoch and model angle. Actual performance requires the observation trajectory, detector orientation and calibration state, and target-specific mission requirements.

## Reproduce

Run from the repository root.

```sh
study=work/experiments/proposal_response/C05_binary_overlap/reconciliation
.venv/bin/python "$study/run.py" sweep
.venv/bin/python "$study/run.py" targets
.venv/bin/python "$study/run.py" check --pupil 256
.venv/bin/python "$study/figures.py"
.venv/bin/python "$study/validate.py"
```
