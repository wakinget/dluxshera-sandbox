"""Summarize compact runtime records using only the Python standard library."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

FILENAME = "runtime_telemetry.jsonl"
SCHEMA_VERSION = "dluxshera_ml_runtime_telemetry/1"


def summarize(path: Path) -> dict:
    if path.is_dir():
        path = path / FILENAME
    result = {"path": str(path), "measured_epochs": 0, "segments": []}
    segments = {}
    epochs = {}
    skipped = 0
    try:
        with path.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    skipped += 1
                    break
                try:
                    record = json.loads(line)
                    if record["schema_version"] != SCHEMA_VERSION:
                        skipped += 1
                        continue
                    segment_id = record["segment_id"]
                    if record["record_type"] == "segment":
                        segments[segment_id] = record
                    elif record["record_type"] == "epoch" and segment_id in segments:
                        epochs[record["epoch"]] = record
                    else:
                        skipped += 1
                except (ValueError, KeyError, TypeError):
                    skipped += 1
    except FileNotFoundError:
        return {**result, "status": "missing"}
    result.update(status="available", measured_epochs=len(epochs), ignored_records=skipped)
    grouped = {segment_id: [] for segment_id in segments}
    for epoch, row in sorted(epochs.items()):
        grouped[row["segment_id"]].append(row)
    for segment_id, segment in segments.items():
        rows = grouped[segment_id]
        durations = [row["epoch_seconds"] for row in rows]
        first = next((row for row in rows if row["epoch"] == segment["start_epoch"]), None)
        later = [row["epoch_seconds"] for row in rows if row["epoch"] > segment["start_epoch"]]
        wait_fractions = [
            row["train_dataloader_wait_seconds"] / row["train_seconds"]
            for row in rows
            if row["train_seconds"] > 0
        ]
        throughput = [
            row["train_pairs_per_second"] for row in rows
            if row["train_pairs_per_second"] is not None
        ]
        result["segments"].append({
            "segment_id": segment_id,
            "slurm_job_id": segment["slurm_job_id"],
            "start_epoch": segment["start_epoch"],
            "measured_epochs": len(rows),
            "gpu_name": segment["torch_cuda_device_name"],
            "gpu_allocation_type": segment["gpu_allocation_type"],
            "gpu_capacity_mib": segment["gpu_capacity_mib"],
            "median_epoch_seconds": median(durations) if durations else None,
            "epoch_seconds_range": [min(durations), max(durations)] if durations else None,
            "first_epoch_seconds": first["epoch_seconds"] if first is not None else None,
            "later_median_epoch_seconds": median(later) if later else None,
            "median_train_dataloader_wait_fraction": median(wait_fractions) if wait_fractions else None,
            "median_train_pairs_per_second": median(throughput) if throughput else None,
            **{
                key: max((row[key] for row in rows if row[key] is not None), default=None)
                for key in ("gpu_peak_allocated_mib", "gpu_peak_reserved_mib")
            },
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Run directories or telemetry files.")
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.paths], indent=2))


if __name__ == "__main__":
    main()
