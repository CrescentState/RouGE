from __future__ import annotations

import os

import pytest

from Setup.startup import (
    REQUEST_FIELDS,
    TELEMETRY_FIELDS,
    ApiAlreadyRunningError,
    ApiInstanceLock,
    append_capped_row,
    gpu_allocation_message,
    should_log_request,
)


def test_instance_lock_rejects_duplicate_server(tmp_path):
    lock_path = tmp_path / "api.lock"
    first = ApiInstanceLock(lock_path).acquire()
    try:
        with pytest.raises(ApiAlreadyRunningError, match="Another RouGE API process"):
            ApiInstanceLock(lock_path).acquire()
    finally:
        first.close()

    replacement = ApiInstanceLock(lock_path).acquire()
    replacement.close()


def test_instance_lock_reports_readable_owner_pid(tmp_path):
    lock_path = tmp_path / "api.lock"
    first = ApiInstanceLock(lock_path).acquire()
    try:
        with pytest.raises(
            ApiAlreadyRunningError, match=f"recorded PID: {os.getpid()}"
        ):
            ApiInstanceLock(lock_path).acquire()
    finally:
        first.close()

    assert not (tmp_path / "api.lock.pid").exists()


def test_gpu_allocation_message_contains_recovery_settings():
    message = gpu_allocation_message(
        "INT8", free_vram_mb=256, context_size=4096, batch_size=512
    )

    assert "Free GPU memory: 256 MB" in message
    assert "ROUGE_CONTEXT_SIZE=2048" in message
    assert "ROUGE_BATCH_SIZE=256" in message


def test_should_log_request_excludes_offline_judgments():
    assert should_log_request("normal:int8") is True
    assert should_log_request("VRAM-gated:leaf") is True
    assert should_log_request("offline:judge") is False
    assert should_log_request(None) is True
    assert should_log_request("") is True


def test_append_capped_row_bounds_file_size(tmp_path):
    log = tmp_path / "metrics.csv"
    row = lambda index: {"timestamp": index, "request_id": f"r{index}",
                         "baseline_mode": "m", "engine": "INT8",
                         "latency_seconds": 0.1}
    for index in range(50):
        append_capped_row(log, REQUEST_FIELDS, row(index), max_bytes=10**9)
    assert len(log.read_text(encoding="utf-8").splitlines()) == 51
    append_capped_row(log, REQUEST_FIELDS, row(50), max_bytes=1, keep_rows=5)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(REQUEST_FIELDS)
    assert len(lines) == 1 + 5
    assert lines[-1].startswith("50,r50")
