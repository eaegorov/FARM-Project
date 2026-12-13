"""Telemetry cadence cannot delay completion or a shorter stage deadline."""
import json
import os
import sys

import pytest

from farm_runtime import process


def run(tmp_path, monkeypatch, code, timeout=None):
    monkeypatch.setattr(process, '_gpu_device_memory_mb', lambda: {})
    monkeypatch.setattr(process, '_gpu_usage_mb', lambda pids: {})
    return process.run_monitored_process([sys.executable, '-c', code], cwd=tmp_path,
        env=dict(os.environ), stdout_path=tmp_path / 'stdout.log',
        stderr_path=tmp_path / 'stderr.log', telemetry_path=tmp_path / 'telemetry.jsonl',
        interval_seconds=3., timeout_seconds=timeout)


@pytest.mark.parametrize('exit_code', [0, 7])
def test_short_process_finishes_before_the_next_telemetry_tick(tmp_path, monkeypatch, exit_code):
    result = run(tmp_path, monkeypatch,
        f'import sys; print("done"); print("diagnostic", file=sys.stderr); sys.exit({exit_code})')
    assert result.returncode == exit_code and not result.timed_out
    assert result.duration_seconds < 1.5  # Deliberately far below the 3s cadence.
    assert (tmp_path / 'stdout.log').read_text() == 'done\n'
    assert (tmp_path / 'stderr.log').read_text() == 'diagnostic\n'
    for line in (tmp_path / 'telemetry.jsonl').read_text().splitlines():
        assert json.loads(line)['elapsed_seconds'] >= 0


def test_deadline_shorter_than_telemetry_interval_still_terminates_promptly(tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, 'import time; time.sleep(5)', timeout=.1)
    assert result.timed_out and result.returncode != 0
    assert result.duration_seconds < 1.5
