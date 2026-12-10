"""Startup guards and diagnostics for the GPU model server."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import IO


class ApiAlreadyRunningError(RuntimeError):
    """Raised before model loading when another API owns the GPU lock."""


def should_log_request(baseline_mode: str | None) -> bool:
    """Offline traffic (quality judgments) must not pollute server metrics."""
    return not (baseline_mode or "").startswith("offline:")


TELEMETRY_FIELDS = ["timestamp", "used_vram_mb", "free_vram_mb", "power_w", "temp_c", "gpu_util_pct"]
REQUEST_FIELDS = ["timestamp", "request_id", "baseline_mode", "engine", "latency_seconds"]


def append_capped_row(
    path: str | Path,
    fieldnames: list[str],
    row: dict,
    max_bytes: int = 5_000_000,
    keep_rows: int = 20000,
) -> None:
    """Append one CSV row, keeping the file bounded.

    Unbounded logs (telemetry appends once per second) would otherwise grow
    forever; past max_bytes the file is rewritten to header + tail rows.
    Never raises: logging must not break serving.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        if path.stat().st_size > max_bytes:
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text(
                "\n".join([lines[0]] + lines[-keep_rows:]) + "\n", encoding="utf-8"
            )
    except OSError:
        pass


class ApiInstanceLock:
    """Cross-platform process lock preventing duplicate model residency."""

    def __init__(self, path: str | Path | None = None):
        default_path = Path(tempfile.gettempdir()) / "rouge-model-server.lock"
        self.path = Path(path or os.getenv("ROUGE_API_LOCK_PATH", default_path))
        # Windows byte-range locks also block reads of the locked lock file,
        # so the owner PID lives in a sidecar written only after acquisition.
        self.pid_path = self.path.with_name(self.path.name + ".pid")
        self._stream: IO[str] | None = None

    def acquire(self) -> "ApiInstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                if self.path.stat().st_size == 0:
                    stream.write("0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as exc:
            owner = "unknown"
            try:
                owner = self.pid_path.read_text(encoding="utf-8").strip() or "unknown"
            except OSError:
                try:
                    stream.seek(0)
                    owner = stream.read().strip() or "unknown"
                except OSError:
                    # The held byte-range lock also blocks reading the PID
                    # back on Windows when no sidecar exists yet.
                    owner = "unknown (owner PID unavailable while the lock is held)"
            stream.close()
            raise ApiAlreadyRunningError(
                "Another RouGE API process is already loading or hosting the models "
                f"(recorded PID: {owner}). Use the existing server instead of starting "
                "a second copy."
            ) from exc

        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        self._stream = stream
        try:
            self.pid_path.write_text(str(os.getpid()), encoding="utf-8")
        except OSError:
            pass
        return self

    def close(self) -> None:
        if self._stream is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._stream.seek(0)
                msvcrt.locking(self._stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        finally:
            self._stream.close()
            self._stream = None
            try:
                if self.pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    self.pid_path.unlink()
            except OSError:
                pass


def gpu_allocation_message(
    engine_name: str,
    *,
    free_vram_mb: int | None,
    context_size: int,
    batch_size: int,
) -> str:
    free_text = "unknown" if free_vram_mb is None else f"{free_vram_mb} MB"
    return (
        f"Failed to initialize the {engine_name} llama.cpp context. Free GPU memory: "
        f"{free_text}; context: {context_size}; batch: {batch_size}. Check that another "
        "RouGE/LLM process is not using the GPU. If only one server is running, retry "
        "with ROUGE_CONTEXT_SIZE=2048 and/or ROUGE_BATCH_SIZE=256."
    )
