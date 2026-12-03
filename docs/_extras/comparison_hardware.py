"""Presentation of local hardware metadata and reproducible CPU scaling."""

import math
import os
import statistics


def timing_hardware(receipt, *, archived=False):
    host = receipt.get("host", {})
    source = host.get("measurement_source")
    if source == "ci":
        return {"source": "ci"}
    stated = os.environ.get("N4M_TIMING_MACHINE") if source is None and not archived else None
    cpu = stated or host.get("cpu_model") or host.get("cpu")
    if source is None and not (archived or stated):
        return {"source": "unknown"}
    if not cpu or cpu.casefold() == (host.get("architecture") or "").casefold():
        return {"source": "unknown"}
    return {
        "source": "archive" if archived else "local",
        "cpu": cpu,
        "os": host.get("os"),
        "logicalCpus": host.get("logical_cpus_available") or host.get("cpu_count_logical"),
        "threadsPerCell": host.get("threads_per_cell"),
        "concurrentCells": host.get("concurrent_cells"),
    }


def attach_hardware(view, receipt, *, archived=False):
    hardware = timing_hardware(receipt, archived=archived)
    for method in view["methods"]:
        for scenario in method["scenarios"]:
            scenario.setdefault("hardware", hardware)


def add_thread_scaling(view, receipt):
    """Add only measured speedups with two observed medians and a matching output."""
    by_method = {m["id"]: m for m in view["methods"]}
    hardware = receipt.get("host", {})
    if hardware.get("measurement_source") != "local":
        return
    if receipt["schema_version"] != 1 or receipt["build"]["library_revision"] != receipt["release_sha"]:
        raise ValueError("CPU timing receipt does not identify the measured native build")
    for cell in receipt["cells"]:
        if cell.get("status") != "pass" or cell["output_comparison"]["status"] != "pass":
            continue
        method = by_method.get(cell["catalog_id"])
        if method is None:
            continue
        case = cell["scenario"]
        measurements = cell["timings"]
        medians = []
        for field, cpu_count in (("one_cpu", 1), ("four_cpus", 4)):
            record = measurements[field]
            samples = [seconds for block in record["raw_seconds"] for seconds in block]
            if (len(set(record["cpu_ids"])) != cpu_count or not samples
                    or any(not math.isfinite(value) or value <= 0 for value in samples)
                    or not math.isclose(statistics.median(samples), record["median_seconds"], rel_tol=1e-8)):
                raise ValueError(f"Invalid CPU allocation or timing samples for {case['id']}")
            medians.append(record["median_seconds"])
        one, four = medians
        speedup = cell["speedup_t1_over_t4"]
        if not (one > 0 and four > 0 and math.isclose(speedup, one / four, rel_tol=1e-8)):
            raise ValueError(f"Invalid thread scaling timing for {case['id']}")
        scaling = {"cpu": hardware["cpu_model"], "speedup": speedup,
                   "oneCpuMedianSeconds": one, "fourCpuMedianSeconds": four,
                   "fourCpuWorkersReported": len(measurements["four_cpus"]["openmp_worker_affinity_probe"])}
        scenario = next((r for r in method["scenarios"] if r["id"] == case["id"]), None)
        if scenario is None:
            name = case.get("distribution", "synthetic").replace("_", " ")
            scenario = {
                "id": case["id"], "label": f"CPU scaling · {name} · {case['train_rows']} × {case['features']}",
                "libraries": [], "variants": [],
                "basisNote": "Fixed-build timing on the same fit and prediction workload.",
            }
            method["scenarios"].append(scenario)
            view["scenarioCount"] += 1
        scenario["scaling"] = scaling
