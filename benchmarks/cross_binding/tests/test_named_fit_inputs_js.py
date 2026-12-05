"""Run the Node tests of the named fit-input materialization (no WASM)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent


def test_named_fit_input_materialization_refusals():
    node = os.environ.get("N4M_NODE") or shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    result = subprocess.run(
        [node, "--test", str(TESTS / "named_fit_inputs.test.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "# pass 12" in result.stdout or "ℹ pass 12" in result.stdout
