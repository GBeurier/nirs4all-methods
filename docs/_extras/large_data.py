"""Relative speed on large data, from ``benchmarks/campaign/large_data/measure.py``."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

SCHEMA = "nirs4all-methods.large-data.v1"
RESULTS = Path(__file__).resolve().parents[2] / "benchmarks/campaign/large_data/results.json"
SHORT = 0.005  # seconds: below, the call from the language hides the calculation
NOTE = (
    "Above ×1, n4m is faster. These figures are indicative: each run used one core of a "
    "computer that was busy with other work."
)


def _factor(value: float) -> str:
    """Give one significant digit, two from 1 to 2, as the measurement allows."""
    if 1 <= value < 2:
        return f"×{value:.1f}"
    return f"×{float(f'{value:.0e}'):,.10g}"


def ratio(row: dict, limit: float) -> str | None:
    """Compare the processor times of the package and of n4m on one data set."""
    native, reference = row["native"], row["reference"]
    done = native["status"] == "ok", reference["status"] == "ok"
    if all(done):
        if max(native["cpu_s"], reference["cpu_s"]) < SHORT:
            return "both too short to compare"
        return _factor(reference["cpu_s"] / max(native["cpu_s"], 1e-6))
    if done[0] and reference["status"] == "timeout":
        return f"more than {_factor(limit / max(native['cpu_s'], 1e-6))}"
    if done[1] and native["status"] == "timeout":
        return f"less than {_factor(reference['cpu_s'] / limit)}"
    return None


@cache
def _results(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_bytes())
    if data["schema"] != SCHEMA:
        raise ValueError(f"{path} has the schema {data['schema']}, expected {SCHEMA}")
    return data


def speed_table(method: str, path: Path = RESULTS) -> str:
    """Return the Markdown table of one method, empty without a measured package."""
    data = _results(path)
    lines = []
    for row in (data or {"methods": {}})["methods"].get(method, {}).values():
        value = ratio(row, data["limit_s"])
        if value:
            package = " ".join(filter(None, (row["reference"]["package"], row["reference"]["version"])))
            size = f"{row['n']:,} samples × {row['p']:,} variables"
            lines.append(f"| {size} | {package} | {value} | {row['note'].replace('|', '/')} |")
    if not lines:
        return ""
    head = ["| Simulated data | Compared with | Speed of n4m | Remarks |", "|---|---|---|---|"]
    return "\n".join([*head, *lines]) + "\n\n" + NOTE
