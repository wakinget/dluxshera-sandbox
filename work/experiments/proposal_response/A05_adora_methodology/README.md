# A05 ADORA observability investigation

[Technical findings](findings.md) · [Parameter and observable inventory](parameter_inventory.md) · [Evidence register](evidence_register.md) · [Results manifest](../../../../Results/proposal_response/A05_adora_methodology/manifest.json)

## Review figures

| Figure | Use |
| --- | --- |
| [F01 compact](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F01_compact.png) | Binary PSF and seven signed, noise-weighted derivative examples with perturbations and per-panel peak amplitudes. |
| [F01 complete scaled atlas](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F01_scaled_atlas.png) and [weighted atlas](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F01_weighted_atlas.png) | All 23 columns with a common asinh scale within each atlas. The scaled image atlas clips the top 0.01% of absolute values. The weighted atlas includes the full range. The compact figure normalizes each derivative by its own peak. |
| [F02 coupling and correlation](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F02_degeneracy.png) | Likelihood Jacobian similarity, marginalized likelihood correlation, and a separate prior-informed static forecast. |
| [F03 pupil comparison](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F03_pupil_comparison.png) and [field information](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F03_field_information.png) | Same incident photons and detector sampling. The field panels show separation and scale signatures after projection away from all other columns. Each column uses the same scale across pupils. |
| [F04 modes](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F04_eigenmodes.png) | Same scaled basis for both pupil configurations. Asterisks mark modes accounting for over 10% of the separation variance. |
| [F05 retrieval](../../../../Results/proposal_response/A05_adora_methodology/figures/A05-F05_observation_retrieval.png) | Two actual-duration synthetic retrievals with historical scale and mirror-coefficient residuals. |

PDFs sit alongside the PNGs. The recommended response sequence is F01 compact for parameter signatures, F03 for the matched observability comparison, and F05 for retrieval behavior. F02 or F04 can support a short paragraph on the mirror and registration ambiguities.

## Reproduce

From the repository root with the existing virtual environment. Give `render_reference.py` a fresh directory. The analysis and plotting stages can be rerun from the saved arrays.

```bash
export MPLCONFIGDIR=/private/tmp/shera-a05-mpl PYTHONDONTWRITEBYTECODE=1
study=work/experiments/proposal_response/A05_adora_methodology
out=Results/proposal_response/A05_adora_methodology_reproduce
.venv/bin/python "$study/scripts/render_reference.py" --output "$out/jacobians"
.venv/bin/python "$study/scripts/analyze.py" --output "$out"
.venv/bin/python "$study/scripts/figures.py" --output "$out"
.venv/bin/python -m pytest -q -p no:cacheprovider "$study/scripts/test_analysis.py" \
  tests/inference/{test_fim_theta,test_eigen_theta_map,test_run_eigen_gd,test_observation_belief,test_observation_summary}.py
```

The render entry point uses C05's model setup, parameter bindings, seeded wavefront errors, and serial JVP method. The exact registry render and nominal Fisher are checked against C05. C05's three saved PA 90° cases provide derivative cross-checks at 4.69″, 8″ and 16″. The registry case required new columns for both pupil configurations. The analysis and plot scripts consume arrays without loading JAX or the optics. The tests use the default A05 results location when checking saved arrays.

## Notebook inputs

- `jacobians/{dp,no_dp}/image_jacobian.npz` uses axes `[y,x,parameter]` for derivatives and `[y,x]` for model and variance. `jacobian_raw` is electrons per physical unit, `jacobian_weighted` divides it by the per-frame square root variance, and multiplying either by `scales` gives the response per representative perturbation. `x_as` and `y_as` are pixel centers in detector arcseconds. `positions_as` and `source_positions_as` retain A/B coordinates in detector and input model conventions. `truth`, `scales`, and `labels` are aligned with the final axis. Load units from `fisher/*.npz` or join the inventory by label.
- `fisher/{dp,no_dp}.npz` contains one-frame physical and scaled likelihood Fisher and covariance matrices, dimensionless coupling and correlation, independent prior precision, A1–A4 scaled eigenspectra, A4 eigenvectors as columns in ascending mode order, and the retained mask. The A1–A4 prior posterior products use 36,000 static frames and one shared prior. The two residualized image arrays are one-frame scaled weighted columns after nuisance projection. The rank-deficient path omits a full covariance and correlation. Matrix rows and columns follow saved labels. Plots reorder by physical category.
- `fisher/nested_uncertainties.csv`, `parameter_uncertainties.csv` and `regional_information.csv` contain forecasts, parameter-native units, and squared weighted image norms and fractions. Regional fractions use distance to the nearer star center. The A4 residualized fractions partition the squared norm of one full-detector projected column. Refitting on a masked region would give a different statistic.
- `retrieval/pilot_convergence.csv`, `pilot_slow_parameters.csv` and `pilot_actual_final.csv` preserve histories, signed errors and local uncertainty diagnostics with archived run roots. `retrieval/sources.json` records original archives and maps the other retained table names to their C05 sources. The native retrieval NPZ retains the original iteration histories and final parameter residuals. Historical files are read-only inputs.
- `jacobians/manifest.json`, the per-pupil resolved YAMLs, `fisher/manifest.json`, `figures/manifest.json` and `verification.txt` provide provenance, exact commands, runtime, and checks. The results tree is ignored by Git under the repository convention.

## Final observability checks

The [final-check report](final_checks.md) links the paired optical-state runs, 11-wavelength calculation, parity tables and spectral-order audit. These products are under `final_checks/` in the results tree. The original A05 artifacts remain available at their existing paths.
