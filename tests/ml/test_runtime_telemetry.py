from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from dluxshera.ml import runtime_telemetry
from dluxshera.ml.runtime_telemetry import BatchTiming, MIB, RuntimeTelemetry


@pytest.mark.parametrize("values", [[], [1, 2, 3]])
def test_batch_timing(monkeypatch, values):
    # Include iterator construction in the first wait. Subsequent waits and steps
    # have distinct lengths so accidentally timing the caller twice is visible.
    now = 0

    class Loader:
        def __iter__(self):
            nonlocal now
            now += 10
            return self.batches()

        def batches(self):
            nonlocal now
            for value in values:
                now += value
                yield value

    monkeypatch.setattr(runtime_telemetry.time, "perf_counter", lambda: now)
    timing = BatchTiming()
    for value in timing.iterate(Loader()):
        now += 2 * value
    assert timing.batches == len(values)
    assert timing.first_wait_seconds == (11 if values else None)
    assert timing.wait_seconds == (16 if values else 0)
    assert timing.step_seconds == 2 * sum(values)


@pytest.mark.parametrize("mode", ["available", "unsupported", "unavailable"])
def test_cuda_peak_accounting_and_mig_capacity(tmp_path, monkeypatch, mode):
    import json

    device = torch.device("cuda:1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,MIG-example")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: mode != "unavailable")
    properties = Mock(return_value=SimpleNamespace(
        name="NVIDIA A100", total_memory=20 * 1024 * MIB, uuid="MIG-example"
    ))
    reset = Mock(side_effect=NotImplementedError() if mode == "unsupported" else None)
    allocated = Mock(return_value=512 * MIB)
    reserved = Mock(return_value=768 * MIB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", reserved)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=AssertionError))
    path = tmp_path / runtime_telemetry.FILENAME
    telemetry = RuntimeTelemetry(path, device, metadata={})
    peaks = telemetry.gpu_peaks(telemetry.reset_gpu_peaks())
    segment = json.loads(path.read_text())
    if mode == "unavailable":
        reset.assert_not_called()
        properties.assert_not_called()
        assert segment["gpu_capacity_mib"] is None
    else:
        reset.assert_called_once_with(device)
        properties.assert_called_once_with(device)
        assert segment["gpu_capacity_mib"] == 20 * 1024
        assert segment["gpu_allocation_type"] == "mig"
    if mode == "available":
        allocated.assert_called_once_with(device)
        reserved.assert_called_once_with(device)
        assert peaks == {"gpu_peak_allocated_mib": 512, "gpu_peak_reserved_mib": 768}
    else:
        allocated.assert_not_called()
        reserved.assert_not_called()
        assert peaks == {"gpu_peak_allocated_mib": None, "gpu_peak_reserved_mib": None}


def test_compact_telemetry_copy(tmp_path: Path):
    from work.experiments.ml.train_from_study import _copy_compact_outputs

    run = tmp_path / "run"
    run.mkdir()
    path = run / runtime_telemetry.FILENAME
    path.write_text('{"example":true}\n')
    destination = tmp_path / "persist"
    assert _copy_compact_outputs(run, destination) == [path.name]
    assert (destination / path.name).read_bytes() == path.read_bytes()
    script = Path(__file__).resolve().parents[2] / "work/experiments/ml/hpc/run_study_training.sh"
    assert f"    {path.name} " in script.read_text()
