"""Record the hardware and execution environment used for measured timings."""

import os
import platform
from pathlib import Path


def execution_host() -> dict:
    cpu = platform.processor() or None
    proc = Path("/proc/cpuinfo")
    if proc.is_file():
        for line in proc.read_text(encoding="utf-8").splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name" and value.strip():
                cpu = value.strip()
                break
    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu": cpu,
        "cpu_model": cpu,
        "logical_cpus_available": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "measurement_source": "ci" if os.environ.get("GITHUB_ACTIONS") == "true" else "local",
        "device": "CPU",
    }
