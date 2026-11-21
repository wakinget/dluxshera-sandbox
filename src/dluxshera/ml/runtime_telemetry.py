"""Main-process measurements for pairwise training."""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from uuid import uuid4

import torch

FILENAME = "runtime_telemetry.jsonl"
SCHEMA_VERSION = "dluxshera_ml_runtime_telemetry/1"
MIB = 1024**2


class BatchTiming:
    """Measure batch delivery and time spent in the caller between deliveries."""

    def __init__(self):
        self.wait_seconds = 0.0
        self.first_wait_seconds = None
        self.step_seconds = 0.0
        self.batches = 0

    def iterate(self, loader):
        started = time.perf_counter()
        iterator = iter(loader)
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                return
            delivered = time.perf_counter()
            wait = delivered - started
            self.wait_seconds += wait
            if self.batches == 0:
                self.first_wait_seconds = wait
            yield batch
            started = time.perf_counter()
            self.step_seconds += started - delivered
            self.batches += 1


class RuntimeTelemetry:
    """Append records from one training invocation to the logical run's file."""

    def __init__(self, path: Path, device: torch.device, *, metadata: dict):
        self.path = path
        self.device = device
        self.segment_id = uuid4().hex
        self.writable = True
        self.cuda = device.type == "cuda" and torch.cuda.is_available()

        properties = None
        if self.cuda:
            try:
                properties = torch.cuda.get_device_properties(device)
            except (AttributeError, RuntimeError, NotImplementedError, AssertionError):
                pass
        capacity = getattr(properties, "total_memory", None)
        uuid = getattr(properties, "uuid", None)
        uuid = None if uuid is None else str(uuid)
        name = getattr(properties, "name", metadata.get("torch_cuda_device_name"))
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible_devices = visible.split(",") if visible else []
        index = device.index or 0
        visible_id = visible_devices[index] if self.cuda and index < len(visible_devices) else None
        allocation = None
        if self.cuda:
            if (
                "MIG" in (name or "").upper()
                or (visible_id or "").startswith("MIG-")
                or (uuid or "").startswith("MIG-")
            ):
                allocation = "mig"
            elif "A100" in (name or "").upper() and capacity is not None and capacity > 70 * 1024**3:
                allocation = "full_gpu"
            else:
                allocation = "unknown"

        # A trailing fragment from a killed writer must never become a record.
        # Limit repair to segment startup; ordinary epoch writes only append.
        try:
            if path.exists():
                with path.open("r+b") as handle:
                    existing = handle.read()
                    if existing and not existing.endswith(b"\n"):
                        handle.truncate(existing.rfind(b"\n") + 1)
        except OSError as exc:
            self._write_failed(exc)
        self.append(
            "segment",
            **{**metadata, "torch_cuda_device_name": name},
            gpu_capacity_mib=None if capacity is None else capacity / MIB,
            gpu_uuid=uuid,
            gpu_allocation_type=allocation,
            cuda_visible_devices=visible,
            slurm_job_gpus=os.environ.get("SLURM_JOB_GPUS"),
            slurm_step_gpus=os.environ.get("SLURM_STEP_GPUS"),
        )

    def _write_failed(self, exc: OSError) -> None:
        self.writable = False
        warnings.warn(f"Runtime telemetry disabled for {self.path}: {exc}", RuntimeWarning)

    def append(self, record_type: str, **fields) -> None:
        if self.writable:
            record = {
                "schema_version": SCHEMA_VERSION,
                "record_type": record_type,
                "segment_id": self.segment_id,
                **fields,
            }
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            except OSError as exc:
                self._write_failed(exc)

    def reset_gpu_peaks(self) -> bool:
        if self.cuda:
            try:
                torch.cuda.reset_peak_memory_stats(self.device)
                return True
            except (AttributeError, RuntimeError, NotImplementedError, AssertionError):
                pass
        return False

    def gpu_peaks(self, reset: bool) -> dict:
        allocated = reserved = None
        if reset:
            try:
                allocated = torch.cuda.max_memory_allocated(self.device) / MIB
                reserved = torch.cuda.max_memory_reserved(self.device) / MIB
            except (AttributeError, RuntimeError, NotImplementedError, AssertionError):
                pass
        return {"gpu_peak_allocated_mib": allocated, "gpu_peak_reserved_mib": reserved}
