"""Project saved frozen-validation errors onto the authenticated nominal V4 basis."""
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dluxshera.ml.eigenbasis import science_eigenbasis_content_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_s12 as audit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_figures import BLUE, ORANGE, panels
from s10_s11_diagnostics import mse_error

ROOT = Path("Results/hpc_imports/ml/gattaca2")
OUT = Path("Results/ml_analysis/S12/scientific_followup")
GROUPS = {"strong": slice(0, 6), "intermediate": slice(6, 14), "weak": slice(14, 20)}
BASIS_ID = "f1524d15f1c1bcf5cd4876b7c982c1c0758b1645ed63e418798539c19e72fcb6"


def read(path):
    return json.loads(path.read_text())


def project(values, vectors):
    modes = values @ vectors
    np.testing.assert_allclose((modes**2).sum(1), (values**2).sum(1), rtol=1e-12)
    return modes


def pilot_pairs(ids, bins, size=128):
    """Proportional largest-remainder quotas, deterministic hash ranking within bins."""
    frame = pd.DataFrame({"pair_record_id": ids, "distance_bin": bins})
    if frame.pair_record_id.duplicated().any() or not 0 < size <= len(frame):
        raise ValueError("Expected unique validation records and a feasible sample size")
    counts = frame.groupby("distance_bin").size()
    ideal = counts * size / len(frame)
    quota = ideal.astype(int)
    for label in (ideal-quota).sort_values(ascending=False, kind="stable").head(size-quota.sum()).index:
        quota[label] += 1
    frame["selection_hash"] = [hashlib.sha256(f"s12-pilot-v1/{i}".encode()).hexdigest() for i in ids]
    selected = []
    for label, group in frame.groupby("distance_bin"):
        sample = group.sort_values("selection_hash").head(quota[label]).copy()
        if len(sample):
            sample["population_weight"] = len(group) / len(sample)
        selected.append(sample)
    return pd.concat(selected, ignore_index=True)


def qualify_predictions(expected_ids, actual_ids, expected, actual, *, atol, rtol):
    """Check an ordered S12 reproduction subset with explicit device tolerances."""
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_equal(actual.shape, expected.shape)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Nonfinite predictions")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
    delta = np.asarray(actual, dtype=float) - expected
    return dict(max_abs_z=float(abs(delta).max()), rms_z=float(np.sqrt(np.mean(delta**2))))


def main():
    export = audit.check_manifest(ROOT / "S12")
    path = ROOT / "S10/s10_science_eigenbasis.json"
    basis = read(path)
    assert science_eigenbasis_content_sha256(basis) == BASIS_ID
    labels = basis["parameter_labels"]
    assert list(audit.LABELS) == labels
    scales = np.array(basis["fisher_scales"])
    q = np.array(basis["eigenvectors"])
    eig = np.array(basis["eigenvalues"])
    assert np.all(scales > 0) and np.all(np.diff(eig) <= 0)
    np.testing.assert_allclose(q.T @ q, np.eye(20), atol=1e-13)
    np.testing.assert_allclose((q * eig) @ q.T, basis["curvature_matrix"], atol=1e-13)
    tables = defaultdict(list)
    hashes = {str(path): audit.sha256(path)}
    fixed_path = Path("Results/ml_eigenmodes/ml_dataset_v3_flight_simple_50ms_psf160/sweep_fixed_nuisance/fim_matrix.csv")
    companion = pd.read_csv(fixed_path, index_col=0, float_precision="round_trip")
    assert list(companion.index) == list(companion.columns) == basis["source_provenance"]["fim_display_labels"]
    scaled_fixed = scales[:, None] * companion.to_numpy() * scales
    curvature = np.array(basis["curvature_matrix"])
    transport_difference = np.linalg.norm(scaled_fixed-curvature) / np.linalg.norm(curvature)
    assert transport_difference < 3e-7
    hashes[str(fixed_path)] = audit.sha256(fixed_path)
    reference = None
    inventory = []
    for cohort in ("S10-E01", "S10-E02", "S12-E01", "S12-E02"):
        for index, seed in enumerate((11, 23, 47), 1):
            rid = f"{cohort}-R{index:03}"
            folder = ROOT / cohort[:3] / cohort / rid
            manifest = read(folder / "run_manifest.json")
            cfg = read(folder / "run_config_resolved.json")
            assert cfg["seed"] == seed and cfg["run_id"] == rid
            for file in ("run_manifest.json", "run_config_resolved.json"):
                hashes[str(folder / file)] = audit.sha256(folder / file)
            resume = cfg.get("resume_checkpoint")
            inventory.append(dict(run_id=rid, seed=seed, epoch_zero_based=manifest["best_epoch"],
                                  remote_relative_path=str(folder.relative_to(ROOT) / "checkpoint_best.pt"),
                                  remote_best_candidate=str(Path(resume).with_name("checkpoint_best.pt")) if resume else "",
                                  local_import_present=(folder / "checkpoint_best.pt").is_file()))
            if cohort.startswith("S10"):
                continue
            assert cfg["evaluate_test"] is False and manifest["test_evaluated"] is False
            assert manifest["prepared_dataset"]["prepared_dataset_hash"] == basis["nominal_provenance"]["prepared_dataset_hash"]
            recipe = manifest["noisy_validation_recipe"]
            contract = (recipe["content_sha256"], manifest["pair_eval_manifest"]["content_identity"]["sha256"],
                        cfg["image_scaling_resolved"], manifest["split_registry"]["content_sha256"])
            metrics = read(folder / "metrics.json")["validation"]
            with np.load(folder / "evaluation_predictions.npz") as data:
                ids = data["pair_record_id"]
                bins = data["distance_bin_label"]
                y = data["y_true_z"].astype(float)
                e = mse_error(data)
                assert y.shape == (1024, 20) and len(np.unique(ids)) == 1024
                assert set(data["eval_slice"]) == {"heldout_science_seen_nuisance"}
            if reference is None:
                reference = (contract, ids, y)
            assert contract == reference[0]
            np.testing.assert_array_equal(ids, reference[1])
            np.testing.assert_array_equal(y, reference[2])
            physical = e * scales
            for name, values in (("rmse", np.sqrt(np.mean(physical**2, axis=0))),
                                 ("mae", np.mean(abs(physical), axis=0))):
                np.testing.assert_allclose(values, [metrics[f"physical_per_parameter_{name}"][p] for p in labels], rtol=2e-7, atol=0)
            modes = project(e, q)
            energy = (modes**2).sum(0)
            target = (project(y, q)**2).sum(0)
            parts = modes * q[0] * scales[0] * 1000
            np.testing.assert_allclose(parts.sum(1), physical[:, 0]*1000, atol=1e-10)
            moment = parts.T @ parts / len(y)
            def add(name, **row):
                tables[name].append(dict(run_id=rid, cohort=cohort, seed=seed, **row))
            for k in range(20):
                add("eigenmode_residual_energy", strong_rank=k+1, eigenvalue=eig[k], residual_sum_z2=energy[k],
                    target_sum_z2=target[k], residual_fraction=energy[k]/energy.sum(), target_fraction=target[k]/target.sum(),
                    rmse_z=np.sqrt(energy[k]/len(y)))
                tail = slice(-k-1, None)
                add("weak_subspace_projections", weak_dimension=k+1, residual_fraction=energy[tail].sum()/energy.sum(),
                    target_fraction=target[tail].sum()/target.sum())
            for group, sl in GROUPS.items():
                add("mode_group_rmse", group=group, rmse_z=np.sqrt(np.mean(modes[:, sl]**2)))
                for other, sj in GROUPS.items():
                    add("separation_mode_covariance", group=group, other_group=other,
                        uncentered_moment_mas2=moment[sl, sj].sum(),
                        same_mode_diagonal_mas2=moment.diagonal()[sl].sum() if group == other else 0.)
            sep = physical[:, 0]*1000
            add("frozen_metrics", global_rmse_z=np.sqrt(np.mean(e**2)), separation_rmse_mas=np.sqrt(np.mean(sep**2)),
                separation_scatter_mas=sep.std(), weak6_fraction=energy[-6:].sum()/energy.sum())
    for sub in ("tables", "figures"):
        (OUT/sub).mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/"tables"/f"{name}.csv", index=False)
    pd.DataFrame(inventory).to_csv(OUT/"artifact_inventory.csv", index=False)
    pilot_pairs(ids, bins).to_csv(OUT/"tables/pilot_pairs.csv", index=False)
    frame = pd.DataFrame(tables["frozen_metrics"])
    values = frame.drop(columns="run_id").set_index(["cohort","seed"])
    (values.loc["S12-E02"]-values.loc["S12-E01"]).to_csv(OUT/"tables/matched_seed_deltas.csv")
    values.groupby(level="cohort").agg(["mean","std"]).to_csv(OUT/"tables/cohort_summary.csv")
    fig, axes = panels(["A   Frozen photon noise", "B   Frozen photon noise"], [1,1])
    for ax, metric, label in zip(axes, ["global_rmse_z","separation_rmse_mas"], ["Global scaled RMSE","Separation RMSE (mas)"]):
        wide = frame.pivot(index="seed", columns="cohort", values=metric)
        wide.columns = ["Augmentation", "+ consistency"]
        for seed, style in zip((11, 23, 47), ("-", "--", ":")):
            ax.plot([0, 1], wide.loc[seed], color=".35", ls=style, label=f"Seed {seed}")
        for x, (marker, color) in enumerate((("o", BLUE), ("^", ORANGE))):
            ax.scatter(np.full(len(wide), x), wide.iloc[:, x], color=color, marker=marker, s=20, zorder=3)
        ax.set_xticks([0, 1], wide.columns)
        ax.set_xlim(-.18, 1.18)
        ax.set_ylabel(label)
    axes[1].legend(fontsize=7)
    for ext in ("pdf","png"):
        fig.savefig(OUT/"figures"/f"ml_regression_photon_noise.{ext}", dpi=160)
    shutil.copyfile(Path(__file__).with_suffix(".md"), OUT/"README.md")
    info = dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                script_sha256=audit.sha256(Path(__file__)), python=sys.version, numpy=np.__version__, platform=platform.platform(),
                computation="CPU float64", basis=BASIS_ID, hashes=hashes, export_inputs=export["files"],
                transport_relative_frobenius=transport_difference, selected_checkpoints=inventory, noise_recipe=recipe, pair_manifest=contract[1], scaler=contract[2], split=contract[3])
    (OUT/"followup_manifest.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
