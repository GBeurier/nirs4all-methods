"""Trace release checkout identity through the two wheel build hooks."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path("bindings/python/scripts")
BUILD = SCRIPTS / "build_libn4m_in_wheel.sh"


def configure(tmp_path: Path, command: list[str]) -> subprocess.CompletedProcess[str]:
    """Capture the real hook's configure arguments in a disposable, Git-free tree."""
    (tmp_path / SCRIPTS).mkdir(parents=True)
    for script in (BUILD, SCRIPTS / "prepare_wheel_packages.sh"):
        shutil.copy(ROOT / script, tmp_path / script)
    # No package installs or compiler needed. Stop at the first configure.
    cmake = tmp_path / "cmake"
    cmake.write_text(
        '#!/bin/sh\n[ "$1" = --version ] && exit 0\nprintf "%s\\n" "$@"\nexit 19\n'
    )
    cmake.chmod(0o755)
    return subprocess.run(
        command,
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}:{os.defpath}", "PYTHON_BIN": "true"},
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("workflow", "job", "module"),
    [("release-wheels", "matrix", "n4m"), ("release-python", "wheels", "pls4all")],
)
def test_release_stamp_uses_checkout(
    tmp_path: Path, workflow: str, job: str, module: str
) -> None:
    config = yaml.safe_load((ROOT / f".github/workflows/{workflow}.yml").read_text())
    steps = config["jobs"][job]["steps"]
    [source] = [step for step in steps if step.get("id") == "source"]
    output = tmp_path / "outputs"
    subprocess.run(
        ["bash", "-ec", source["run"]],
        cwd=ROOT,
        env={**os.environ, "GITHUB_SHA": "0" * 40, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    assert output.read_text().strip() == f"sha={sha}"
    [env] = [s["env"] for s in steps if "CIBW_BEFORE_ALL" in s.get("env", {})]
    key = "${{ steps.source.outputs.sha }}"
    result = configure(tmp_path, shlex.split(env["CIBW_BEFORE_ALL"].replace(key, sha)))
    assert result.returncode == 19, result.stderr
    assert f"-DN4M_BUILD_GIT_REVISION:STRING={sha}" in result.stdout.splitlines()
    assert f'check_wheel_revision.py" {module} {key}' in env["CIBW_TEST_COMMAND"]


@pytest.mark.parametrize(
    "args", [["--revision"], ["--revision", ""], ["--revision", "abc123"]]
)
def test_release_requires_full_sha(tmp_path: Path, args: list[str]) -> None:
    result = configure(tmp_path, ["bash", str(BUILD), *args])
    assert result.returncode == 2
    assert "full Git commit SHA" in result.stderr


def test_local_source_without_git(tmp_path: Path) -> None:
    result = configure(tmp_path, ["bash", str(BUILD)])
    assert result.returncode == 19, result.stderr
    assert "-DN4M_BUILD_GIT_REVISION:STRING=" in result.stdout.splitlines()
