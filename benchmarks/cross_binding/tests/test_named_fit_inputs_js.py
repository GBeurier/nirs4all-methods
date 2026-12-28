"""Run the Node tests of the named fit-input materialization (no WASM)."""

import subprocess
from pathlib import Path

import pytest

from benchmarks.cross_binding.tests.test_multi_target_prediction_identity import NODE

TESTS = Path(__file__).resolve().parent


def test_named_fit_input_materialization_refusals():
    if NODE is None:
        pytest.skip("Node.js 18 or newer is required")
    result = subprocess.run(
        [NODE, "--test", str(TESTS / "named_fit_inputs.test.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "# pass 12" in result.stdout or "ℹ pass 12" in result.stdout
