# C05 compact historical recovery

The July 22 `no_ke_standard/family_separation_evolution_by_root.csv` already contains the actual long Alpha Cen curves, including the initial points and 30 or 60 realized update endpoints. The follow-up exporter produces the [figure](../../../../Results/binary_overlap_study/followup_review/historical_actual_pilots.png) and [92-row extract](../../../../Results/binary_overlap_study/followup_review/historical_actual_pilots.csv). These are the two actual-duration pilots at a truth of 9.765″. If the initial state or cadence needs rechecking, recover the source diagnostics and configs below.

## Artifact request by root

All paths below are relative to `/projects/shera_hpc/dmckeith/dLuxShera-Results/observation_bias_campaign/`. Transfer to a new import directory. Include unavailable-path and failed-run records in the delivery.

| Scope | Roots | Requested artifacts |
| --- | --- | --- |
| Actual 15/30 min, one Alpha Cen draw each | `full_fidelity_info_damped_no_ke_single_w30x30_actual15min_v1_cond_m1_0p3nm_m2_0p3nm_draw_000`, `full_fidelity_info_damped_no_ke_single_w60x30_actual30min_v1_cond_m1_0p3nm_m2_0p3nm_draw_000` | `analysis/iterative_window_diagnostics.csv`, `analysis/window_evolution_actual_and_projected.csv` if present, `campaign_summary.json`, `campaign_plan.json`, `resolved_config.json`, and `subblock_status_iterative.csv`. If the aggregate is absent, request `cases/*/windows/window_*/iterative_window_diagnostics.csv` and the associated `iterative_reference_update.json` files. |
| Target-specific 30-minute forecasts | The 70 exact run-root paths in `target_registry_standard/family_actual_final_by_root.csv` | `analysis/projected_observation_forecast.csv`, `analysis/final_observation_summary.csv`, `analysis/window_evolution_actual_and_projected.csv`, `campaign_summary.json` and `resolved_config.json`. Hold stochastic score-noise trial tables in reserve. Forecast mode, window convention, number of draws, and projected sigma require separate columns. |
| Recovered-registration endpoint | `full_fidelity_registration_solve_smoke_hpc_v1_theta20_rerun1` (job 18350895), plus the known partial `full_fidelity_registration_solve_smoke_hpc_v1_rerun1` (18344793) | `campaign_summary.json`, `resolved_config.json`, `campaign_plan.json`, `progress.json`, `subblock_status_iterative.csv`, `subblock_status.csv`, `analysis/iterative_window_diagnostics.csv`, and one representative completed `study/schur_summary` metadata/summary bundle per root with `phi_ref_source`, convergence and frame-quality records. If the theta20 run never produced endpoints, request accounting and exit log for 18350895. |
| Historical PSF examples | `ff_targetreg_no_ke_hardlo_XI_BOO_n10_w10x30_v1_cond_m1_1p0nm_m2_1p0nm_draw_000` and `ff_targetreg_no_ke_hardlo_36_OPH_n10_w10x30_v1_cond_m1_1p0nm_m2_1p0nm_draw_000` | One usable rendered detector frame with its render manifest, selected frame index, variance, matching `frame_truth.csv` row, source spectrum and effective detector configuration, and the corresponding inference reference metadata. Prefer the noiseless expectation if retained. Locate the frame through the manifest from the earliest retained completed subblock. Avoid transferring whole render cubes. A small FITS cutout may discard wings, so request the full detector image. |

The following command emits exact target forecast paths for the artifact transfer list. The other roots and compact fallback paths are specified above. No job submission is required.

```bash
.venv/bin/python - <<'PY'
import csv
from pathlib import Path

source = Path("Results/hpc_imports/standard_family_refresh_20260722_134504/"
              "target_registry_standard/family_actual_final_by_root.csv")
products = [
    "analysis/projected_observation_forecast.csv",
    "analysis/final_observation_summary.csv",
    "analysis/window_evolution_actual_and_projected.csv",
    "campaign_summary.json",
    "resolved_config.json",
]
with source.open(newline="") as stream:
    for row in csv.DictReader(stream):
        for artifact in products:
            print(f"{Path(row['run_root']).name}/{artifact}")
PY
```

From an authorized cluster login, pass that output to `rsync --files-from` with the observation-bias family directory as the source. A pre-transfer file inventory can distinguish unavailable exports from retained source roots. The archived launch note reports early walltime and backfill failures for some roots. Preserve final status and attempted-run provenance for C01 and C02.
