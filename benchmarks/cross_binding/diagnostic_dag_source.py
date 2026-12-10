"""Locate the DAG-ML host adapters used by Methods diagnostic qualification."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def dag_source() -> Path:
    """Return the explicitly selected DAG-ML source checkout or immutable export."""
    source = os.environ.get("DAG_ML_SOURCE")
    if not source:
        raise RuntimeError("Set DAG_ML_SOURCE to the matching DAG-ML checkout or source export")
    return Path(source).resolve(strict=True)


def use_dag_source(path: Path) -> None:
    """Select the DAG-ML source for host adapters and subprocesses."""
    root = path.resolve(strict=True)
    adapter = sys.modules.get("methods_procedure_python_controller")
    expected = root / "examples/adapters/methods_procedure_python_controller.py"
    if adapter is not None and Path(adapter.__file__).resolve() != expected.resolve():
        raise RuntimeError("Start a fresh process to qualify another DAG-ML adapter revision")
    os.environ["DAG_ML_SOURCE"] = str(root)
