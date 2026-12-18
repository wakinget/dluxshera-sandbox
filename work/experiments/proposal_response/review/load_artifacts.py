"""Read completed, local SHERA review products with source provenance."""

import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import BadZipFile

from IPython.display import Image, Markdown, display
import numpy as np
import pandas as pd


class ArtifactError(ValueError):
    """A present artifact failed parsing, stability or numerical validation."""


@dataclass(frozen=True)
class Bundle:
    root: Path
    files: tuple[str, ...]
    markers: tuple[str, ...] = ()
    optional: bool = False


def bundle(root, files, markers="", optional=False):
    return Bundle(root, tuple(files.split()), tuple(markers.split()), optional)


def baseline_bundles(a05, c01, c05, history, source):
    """Explicit allowlist of archived products. Files in active run trees are ignored."""
    return {
        "a05_images": bundle(a05, """
            parameter_inventory.csv jacobians/dp/image_jacobian.npz
            jacobians/no_dp/image_jacobian.npz figures/A05-F03_field_information.png
            """, "jacobians/manifest.json"),
        "a05_fisher": bundle(a05 / "fisher", """
            dp.npz no_dp.npz nested_uncertainties.csv parameter_uncertainties.csv regional_information.csv
            """, "manifest.json"),
        "a05_checks": bundle(a05 / "final_checks", """
            observability.csv parameter_information.csv parity_information.csv
            pupil_audit.json pupil_audit.png
            """, "run.json verification.txt"),
        "a05_retrieval": bundle(a05 / "retrieval", """
            pilot_actual_final.csv pilot_convergence.csv pilot_slow_parameters.csv
            native_alpha_cen_summary.json native_alpha_cen_convergence.npz
            """, "sources.json"),
        "a05_register": bundle(source / "A05_adora_methodology", "evidence_register.md"),
        "c05_history": bundle(c05 / "review", """
            historical_draws.csv historical_retrieval_summary.csv target_registry_summary.csv
            retrieval_results.csv fisher_results.csv binary_psf_montage.png
            """),
        "c05_grid": bundle(c05, """
            followup_review/fisher_grid.csv followup_review/fisher_pa_envelopes.csv
            followup_review/fisher_extrema.csv followup_review/spectral_check.csv
            followup_review/field_check.csv
            """, "fisher_angles/manifest.json"),
        "c05_response_pupil": bundle(c05 / "response_pupil", "manifest.json", optional=True),
        "c05_response_roi": bundle(c05 / "response_roi", "manifest.json", optional=True),
        "c05_noisy": bundle(c05, """
            followup_review/noisy_trials.csv followup_review/noisy_aggregate.csv
            followup_review/target_forward.csv followup_review/target_psfs.png
            """, """noisy_pilot/manifest.json noisy_expansion/manifest.json
            target_XI_BOO_noisy/manifest.json target_36_OPH_noisy/manifest.json
            target_ALPHA_CEN_noisy/manifest.json"""),
        "c01_budget": bundle(c01, """
            C01-T01_budget_traceability.csv C01-T06_margin_scenarios.csv
            budget_category_reconciliation.csv margin_term_leverage.csv
            budget_arithmetic.json foldout_totals_local.json C01-F05_margin_sensitivity.png
            """, "verification.txt"),
        "c01_history": bundle(c01, """
            C01-T02_historical_groups.csv historical_endpoints.csv detector_refresh_comparison.csv
            early_detector_summary.csv C01-F02_historical_wfe.png C01-F03_historical_detector.png
            """, "verification.txt"),
        "c01_temporal": bundle(c01, """
            C01-T05_temporal_curves.csv illustrative_schedule.csv
            """, "verification.txt"),
        "c01_register": bundle(source / "C01_instrument_performance", """
            evidence_register.csv C01-T03_wfe_definitions.csv C01-T04_detector_comparison.csv
            C01-T05_temporal_evidence.csv model_fidelity.csv
            """),
        "c01_detector": bundle(c01 / "detector_sensitivity/ensemble", """
            map_manifest.csv realized_map_statistics.csv sensitivity/individual_realizations.csv
            sensitivity/aggregate_statistics.csv sensitivity/bootstrap_rms_intervals.csv
            sensitivity/additivity.csv sensitivity/parameter_subsets.csv
            nonlinear_verification/retrieval_results.csv pointing_diversity/pointing_biases.csv
            pointing_diversity/strategy_summary.csv pointing_diversity/field_coverage.csv
            historical_bridge/bridge.csv spatial_structure/summary.csv spatial_structure/biases.csv
            figures/C01-D07_evidence.csv figures/C01-D01_mismatch_images.png
            figures/C01-D04_local_vs_nonlinear.png figures/C01-D06_persistent_residuals.png
            """, """manifest.json verification.json nonlinear_verification/manifest.json
            pointing_diversity/manifest.json historical_bridge/manifest.json
            spatial_structure/manifest.json""", optional=True),
        "historical_eigen": bundle(history / "full_fidelity_zernike_eigen_policy_review_20260623_135131",
                                   "eigen_policy_comparison/eigen_policy_separation_summary.csv "
                                   "eigen_policy_comparison/matched_physical_vs_eigen_summary.csv", optional=True),
        "historical_archive": bundle(history, """
            standard_family_refresh_20260722_134504/no_ke_standard/family_actual_final_by_root.csv
            detector_ke_standard_final_20260728_170334/family_actual_final_by_root.csv
            """, optional=True),
    }


def stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_stable(path, expected):
    before = stamp(path)
    if before != expected:
        raise ArtifactError(f"Artifact changed since inventory: {path}")
    data = path.read_bytes()
    if stamp(path) != before:
        raise ArtifactError(f"Artifact changed during read: {path}")
    return data


class Review:
    def __init__(self, root, output, bundles, extensions, documents):
        self.root = root
        self.output = output
        self.paths = {}
        self.snapshot = {}
        self.rows = []
        self.extensions = extensions
        for name, spec in bundles.items():
            self._inventory_bundle(name, spec)
        for name, directory in extensions.items():
            self._inventory_extension(name, directory)
        for name, path in documents.items():
            status = "optional · available" if path and path.is_file() else "optional · unavailable"
            # Source document paths need not appear in a notebook or an exported inventory.
            self.rows.append([name, "local document reference", status, True, "", None, None])
        self.inventory = pd.DataFrame(self.rows, columns=[
            "bundle", "artifact", "status", "optional", "completion_reference", "bytes", "mtime_ns",
        ])
        for subdir in ("tables", "figures"):
            (output / subdir).mkdir(parents=True, exist_ok=True)

    def relative(self, path):
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def _inventory_bundle(self, name, spec):
        markers = [spec.root / file for file in spec.markers]
        absent_markers = [path for path in markers if not path.is_file()]
        present = [file for file in (*spec.markers, *spec.files) if (spec.root / file).is_file()]
        for file in (*spec.markers, *spec.files):
            path = spec.root / file
            status = "available"
            fingerprint = None
            if file not in present:
                status = "incomplete · missing artifact" if present else (
                    "pending" if spec.optional else "missing"
                )
            elif absent_markers:
                status = "incomplete · completion record absent"
            else:
                fingerprint = stamp(path)
                if file in spec.markers and path.suffix == ".json":
                    self._decode(path, read_stable(path, fingerprint), json.loads)
                self.paths[name, file] = path
                self.snapshot[path] = fingerprint
            self.rows.append([name, self.relative(path), status, spec.optional,
                              ", ".join(spec.markers), *(fingerprint[1:] if fingerprint else (None, None))])

    def _inventory_extension(self, name, directory):
        manifest = directory / "review_manifest.json"
        if not manifest.is_file():
            status = "incomplete · completion record absent" if directory.is_dir() else "pending"
            self.rows.append([name, self.relative(manifest), status, True, "", None, None])
            return
        fingerprint = stamp(manifest)
        entry = self._decode(manifest, read_stable(manifest, fingerprint), json.loads)
        if not isinstance(entry, dict) or entry.get("version") != 1:
            raise ArtifactError(f"Expected review manifest version 1: {manifest}")
        if entry.get("status") != "complete":
            self.rows.append([name, self.relative(manifest), "incomplete", True, "", None, None])
            return
        files = entry.get("artifacts")
        if not isinstance(files, list) or not files or any(
            not isinstance(file, str) or Path(file).suffix not in {".csv", ".png"}
            or not (directory / file).resolve().is_relative_to(directory.resolve())
            for file in files
        ):
            raise ArtifactError(f"Expected relative CSV/PNG review products: {manifest}")
        if any(not (directory / file).is_file() for file in files):
            for file in files:
                self.rows.append([name, self.relative(directory / file),
                                  "incomplete · missing listed product", True, manifest.name, None, None])
            return
        self._inventory_bundle(name, Bundle(directory, tuple(files), (manifest.name,), True))
        if self.snapshot[manifest] != fingerprint:
            raise ArtifactError(f"Completion record changed during inventory: {manifest}")

    @staticmethod
    def _decode(path, content, decode):
        try:
            return decode(content)
        except (ValueError, KeyError, EOFError, BadZipFile, csv.Error) as error:
            raise ArtifactError(f"Malformed artifact {path}: {error}") from error

    @staticmethod
    def _csv(data):
        rows = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(rows, [])
        if not header or len(header) != len(set(header)):
            raise ValueError("empty or duplicate column labels")
        for row in rows:
            if row and len(row) != len(header):
                raise ValueError(f"row {rows.line_num} has {len(row)} fields; expected {len(header)}")
        return pd.read_csv(BytesIO(data))

    def read(self, group, file, columns=()):
        path = self.paths.get((group, file))
        if path is None:
            return None
        content = read_stable(path, self.snapshot[path])
        if path.suffix == ".csv":
            frame = self._decode(path, content, self._csv)
            missing = set(columns).difference(frame.columns)
            if missing or frame.empty:
                raise ArtifactError(f"Invalid table {path}: empty={frame.empty}, missing columns={sorted(missing)}")
            return frame
        if path.suffix == ".json":
            return self._decode(path, content, json.loads)
        if path.suffix == ".npz":
            def unpack(data):
                with np.load(BytesIO(data), allow_pickle=False) as archive:
                    return dict(archive)
            arrays = self._decode(path, content, unpack)
            if missing := set(columns).difference(arrays):
                raise ArtifactError(f"Missing arrays in {path}: {sorted(missing)}")
            return arrays
        if path.suffix == ".png":
            if not content.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ArtifactError(f"Malformed PNG signature: {path}")
            return content
        return content.decode("utf-8")

    def table(self, group, file, columns=None, preview=14):
        data = self.read(group, file, columns or ())
        if data is None:
            self.unavailable(group, file)
        else:
            display(Markdown(f"**{file}** · {len(data)} rows"))
            display((data if columns is None else data[columns]).head(preview))
        return data

    def preview(self, group, file):
        data = self.read(group, file)
        if data is None:
            self.unavailable(group, file)
        else:
            display(Markdown(f"Saved figure · `{self.relative(self.paths[group, file])}`"))
            display(Image(data=data, width=760))

    def unavailable(self, group, file=""):
        rows = self.inventory[self.inventory.bundle.eq(group)]
        if file:
            rows = rows[rows.artifact.str.endswith(file)]
        statuses = ", ".join(sorted(set(rows.status) - {"available"})) or "input unavailable"
        display(Markdown(f"**{group}** · {file} {statuses}."))

    def supplement(self, group):
        files = [file for name, file in self.paths if name == group and file != "review_manifest.json"]
        if not files:
            self.unavailable(group)
        else:
            display(Markdown(self.read(group, "review_manifest.json").get("scope", "")))
            for file in files:
                if file.endswith(".csv"):
                    self.table(group, file)
                else:
                    self.preview(group, file)

    def export(self, frame, name, folder="tables"):
        frame.to_csv(self.output / folder / f"{name}.csv", index=False)

    def verify_snapshot(self):
        for path, expected in self.snapshot.items():
            if stamp(path) != expected:
                raise ArtifactError(f"Artifact changed during review: {path}")
