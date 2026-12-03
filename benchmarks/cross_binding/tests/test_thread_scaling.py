from __future__ import annotations

import pytest

from benchmarks.cross_binding.qualify_thread_scaling import select_cpus, timing_env


def test_cpu_selection_keeps_one_hardware_thread_per_reported_core():
    groups = [
        {"package": 0, "numa_node": 1, "core": 0, "cpu_ids": [8, 24]},
        {"package": 0, "numa_node": 0, "core": 0, "cpu_ids": [0, 16]},
        {"package": 0, "numa_node": 0, "core": 1, "cpu_ids": [1, 17]},
        {"package": 0, "numa_node": 0, "core": 2, "cpu_ids": [2, 18]},
        {"package": 0, "numa_node": 0, "core": 3, "cpu_ids": [3, 19]},
    ]
    assert select_cpus(groups) == [0, 1, 2, 3]
    assert select_cpus(groups, [19, 17, 0, 2]) == [19, 17, 0, 2]
    with pytest.raises(ValueError, match="distinct reported cores"):
        select_cpus(groups, [0, 16, 1, 3])
    with pytest.raises(ValueError, match="one package and NUMA node"):
        select_cpus(groups, [0, 1, 2, 8])


def test_scaling_overrides_ambient_openmp_controls(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "24")
    monkeypatch.setenv("GOMP_CPU_AFFINITY", "4-24")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "24")
    env = timing_env([0, 1, 2, 3])
    assert env["OMP_NUM_THREADS"] == env["OMP_THREAD_LIMIT"] == "4"
    assert env["OMP_PLACES"] == "{0},{1},{2},{3}"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert "GOMP_CPU_AFFINITY" not in env
