"""The CUDA compute-variant receipt identifies one build by witnessed native execution and carries no timing."""

from copy import deepcopy

import numpy as np
import pytest

from benchmarks.cross_binding.qualify_compute_variants import (
    BASELINE,
    CUDA,
    CUDA_VARIANT,
    VARIANTS,
    cuda_issues,
    environment,
    require_build_revision,
    verify_cuda_receipt,
)
from benchmarks.cross_binding.qualify_predict import store_array

REVISION = "a" * 40
PROVIDER = "5" * 64


def operand(stamp, library, **extra):
    return {
        "status": "measured", "library_revision": REVISION, "effective_threads": 1,
        "build_capabilities": f"n4m-build-capabilities-v1;{stamp}",
        "native_library_sha256": library * 64, "endpoint_sha256": "7" * 64, "output": {"sha256": "8" * 64},
        "linked_libraries": [{"soname": "libcublas.so.12", "sha256": PROVIDER},
                             {"soname": "libn4m.so.2", "sha256": library * 64}],
        **extra,
    }


def row(scenario="pls-normal-tall-v1"):
    edges = [("native_cuda", "native_c_abi")] + (
        [] if scenario.startswith("aom") else [("native_cuda", "sklearn"), ("native_c_abi", "sklearn")])
    return {
        "scenario": {"id": scenario},
        "operands": {
            BASELINE: operand("blas=0;openmp=0;cuda=0", "1"),
            CUDA: operand("blas=0;openmp=0;cuda=1", "2", kernel_witness={
                "symbol": "cublasDgemm_v2", "status": "observed", "provider_sha256": PROVIDER}),
        },
        "comparisons": [{"left": left, "right": right, "status": "pass"} for left, right in edges],
    }


def issues(change, scenario="pls-normal-tall-v1"):
    cell = deepcopy(row(scenario))
    change(cell)
    return cuda_issues(cell, REVISION)


@pytest.mark.parametrize("scenario", ["pls-normal-tall-v1", "pcr-heavy-tall-v1", "aom-ridge-normal-tall-v1"])
def test_a_witnessed_untimed_cuda_cell_identifies_its_build(scenario):
    assert issues(lambda cell: None, scenario) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["operands"][CUDA].update(timing={"median_ms": 1.0}), "must not carry timing"),
        (lambda c: c["operands"][BASELINE].update(timing={"median_ms": 1.0}), "must not carry timing"),
        (lambda c: c["operands"][CUDA].update(build_capabilities="n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"),
         "cuda has incomplete"),
        (lambda c: c["operands"][CUDA].update(library_revision="b" * 40), "cuda has incomplete"),
        (lambda c: c["operands"][CUDA]["kernel_witness"].update(status="unwitnessed"), "no cuBLAS call"),
        (lambda c: c["operands"][CUDA]["kernel_witness"].update(symbol="LAPACKE_dsyevd"), "no cuBLAS call"),
        (lambda c: c["operands"][CUDA]["kernel_witness"].update(provider_sha256="6" * 64), "no cuBLAS call"),
        (lambda c: c["operands"][CUDA].update(native_library_sha256="1" * 64), "distinct build"),
        (lambda c: c["comparisons"].pop(), "failed, missing or duplicate"),
        (lambda c: c["comparisons"][0].update(status="fail"), "failed, missing or duplicate"),
    ],
    ids=["cuda-timing", "portable-timing", "cpu-stamp", "other-revision", "unwitnessed", "lapacke-symbol",
         "unlinked-provider", "portable-library", "missing-edge", "failed-edge"],
)
def test_receipt_cells_that_do_not_identify_the_build_are_refused(change, message):
    assert any(message in issue for issue in issues(change))


def test_only_the_cuda_variant_selects_a_device_and_the_cpu_variants_stay_as_published(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert environment(CUDA_VARIANT, "GPU-1")["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    assert all("CUDA_VISIBLE_DEVICES" not in environment(variant) for variant in VARIANTS.values())
    assert all(variant.cuda == 0 for variant in VARIANTS.values()) and CUDA_VARIANT.cuda == 1
    assert list(VARIANTS) == ["native_c_abi", "native_blas", "native_openmp", "native_blas_openmp"]


def test_a_build_revision_needs_the_endpoint_report_and_the_library_bytes(tmp_path):
    library = tmp_path / "libn4m.so"
    library.write_bytes(b"\x00" + REVISION.encode() + b"\x00")
    require_build_revision(REVISION, REVISION, library)
    with pytest.raises(ValueError, match="endpoint reports revision"):
        require_build_revision(REVISION, "b" * 40, library)
    with pytest.raises(ValueError, match="does not embed"):
        require_build_revision("b" * 40, "b" * 40, library)
    with pytest.raises(ValueError, match="full commit hash"):
        require_build_revision(REVISION[:8], REVISION[:8], library)


def test_cuda_receipt_recomputes_the_recorded_delta(tmp_path):
    cell = row("aom-ridge-normal-tall-v1")
    cell["status"] = "pass"
    output = store_array(tmp_path, np.array([[1.0], [3.0]]))
    for operand in cell["operands"].values():
        operand["output"] = output
    cell["scenario"]["inputs"] = {"x_train": output}
    cell["comparisons"][0].update(metric="rmse_rel", tolerance=1e-8, value=0.0)
    receipt = {"schema_version": 1, "profile": "linux-cuda-compute-variants", "source_dirty": False,
               "release_sha": REVISION, "cells": [cell],
               "cuda_device": {"name": "Test GPU", "compute_cap": "8.9", "driver_version": "1.0"}}
    path = tmp_path / "cuda.json"
    verify_cuda_receipt(path, receipt, "1" * 64)
    with pytest.raises(ValueError, match="another library build"):
        verify_cuda_receipt(path, receipt, "3" * 64)
    cell["comparisons"][0]["value"] = 1e-9
    with pytest.raises(ValueError, match="differs from its stored outputs"):
        verify_cuda_receipt(path, receipt)
