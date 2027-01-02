# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""An explicit libn4m override is exclusive: it loads that request or fails.

``N4M_LIB_PATH`` (and, for ``pls4all``, ``PLS4ALL_LIB_PATH``) names a file or a
directory. The loader must resolve candidates only inside that request and must
never fall back to a bundled (``*.libs`` / ``lib/``), development or system
library, otherwise a process silently runs a different native runtime than the
one it declared. Standard discovery still applies when the override is unset.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import n4m
import pytest
from n4m import _ffi

_PROBE = """
import hashlib, json, os
try:
    import n4m
except Exception as exc:
    print(json.dumps({"status": "refused", "type": type(exc).__name__, "error": str(exc)}))
else:
    path = n4m.library_path()
    print(json.dumps({
        "status": "loaded",
        "library_path": path,
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "abi": list(n4m.abi_version()),
    }))
"""


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _loaded_library() -> Path:
    path = Path(_ffi.library_path())
    if not path.is_file():
        pytest.skip("the loaded libn4m path is not a regular file on this host")
    return path


def _wheel_like_site(tmp_path: Path, default_lib: Path) -> Path:
    """A site dir with this n4m package and a compatible bundled default library.

    Mirrors an auditwheel-repaired install: ``nirs4all_methods.libs/`` holds a
    compatible libn4m that standard discovery would pick up.
    """
    site = tmp_path / "site"
    shutil.copytree(
        Path(n4m.__file__).resolve().parent,
        site / "n4m",
        ignore=shutil.ignore_patterns("__pycache__", "lib"),
    )
    libs = site / "nirs4all_methods.libs"
    libs.mkdir()
    shutil.copy2(default_lib, libs / "libn4m-bundled.so.2")
    return site


def _probe(site: Path, cwd: Path, **env_overrides: str | None) -> dict:
    env = dict(os.environ)
    env.pop("PLS4ALL_LIB_PATH", None)
    env["PYTHONPATH"] = str(site)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    completed = subprocess.run(
        [sys.executable, "-s", "-c", _PROBE],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------- #
# Candidate confinement (no native load needed)
# --------------------------------------------------------------------------- #


def test_override_file_is_the_only_candidate(tmp_path, monkeypatch):
    target = tmp_path / "libn4m.so.2.25.0"
    target.write_bytes(b"not loaded here")
    monkeypatch.setenv("N4M_LIB_PATH", str(target))
    assert _ffi._candidate_paths() == [target]


def test_override_directory_is_searched_only_inside(tmp_path, monkeypatch):
    for name in ("libn4m.so", "libn4m.so.2", "libn4m.so.2.26.0", "README.txt"):
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setenv("N4M_LIB_PATH", str(tmp_path))
    candidates = _ffi._candidate_paths()
    assert candidates == [
        tmp_path / "libn4m.so",
        tmp_path / "libn4m.so.2",
        tmp_path / "libn4m.so.2.26.0",
    ]


def test_relative_override_is_made_absolute(tmp_path, monkeypatch):
    # A bare name would otherwise make dlopen search the system path.
    (tmp_path / "libn4m.so").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("N4M_LIB_PATH", "libn4m.so")
    assert _ffi._candidate_paths() == [tmp_path / "libn4m.so"]


def test_empty_override_means_standard_discovery(tmp_path, monkeypatch):
    fake_pkg = tmp_path / "n4m"
    (fake_pkg / "lib").mkdir(parents=True)
    (fake_pkg / "lib" / "libn4m.so.2").write_bytes(b"x")
    monkeypatch.setattr(_ffi, "_PKG_DIR", fake_pkg)
    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    unset = _ffi._candidate_paths()
    monkeypatch.setenv("N4M_LIB_PATH", "")
    assert _ffi._candidate_paths() == unset
    assert fake_pkg / "lib" / "libn4m.so.2" in unset


@pytest.mark.parametrize(
    ("layout", "reason"),
    [
        ("missing", "the requested path does not exist"),
        ("empty_dir", "the requested directory contains no file matching"),
        ("not_a_library", "no requested candidate is a loadable, ABI-compatible libn4m"),
    ],
)
def test_unusable_override_refuses_without_fallback(tmp_path, monkeypatch, layout, reason):
    if layout == "missing":
        request = tmp_path / "absent" / "libn4m.so"
    elif layout == "empty_dir":
        request = tmp_path / "empty"
        request.mkdir()
    else:
        request = tmp_path / "libn4m.so"
        request.write_bytes(b"this is not an ELF/Mach-O/PE image")
    loaded_before = _ffi._loaded_path
    monkeypatch.setenv("N4M_LIB_PATH", str(request))
    with pytest.raises(FileNotFoundError) as excinfo:
        _ffi._load()
    message = str(excinfo.value)
    assert f"explicit N4M_LIB_PATH={str(request)!r}" in message
    assert reason in message
    assert "unset it to use standard discovery" in message
    # Nothing outside the request was tried, and the module identity is intact.
    assert str(loaded_before) not in message
    assert _ffi._loaded_path == loaded_before


# --------------------------------------------------------------------------- #
# Real library, fresh process, compatible bundled default visible
# --------------------------------------------------------------------------- #


def test_missing_override_is_not_shadowed_by_bundled_default(tmp_path):
    site = _wheel_like_site(tmp_path, _loaded_library())
    missing = tmp_path / "pinned" / "libn4m.so"
    result = _probe(site, tmp_path, N4M_LIB_PATH=str(missing))
    assert result["status"] == "refused", result
    assert result["type"] == "FileNotFoundError"
    assert "the requested path does not exist" in result["error"]
    assert "nirs4all_methods.libs" not in result["error"]


def test_unset_override_uses_bundled_default(tmp_path):
    loaded = _loaded_library()
    site = _wheel_like_site(tmp_path, loaded)
    result = _probe(site, tmp_path, N4M_LIB_PATH=None)
    assert result["status"] == "loaded", result
    assert result["library_path"] == str(site / "nirs4all_methods.libs" / "libn4m-bundled.so.2")
    assert result["sha256"] == _sha256(loaded)


def test_explicit_file_and_directory_load_exactly_the_request(tmp_path):
    loaded = _loaded_library()
    site = _wheel_like_site(tmp_path, loaded)
    pinned_dir = tmp_path / "pinned"
    pinned_dir.mkdir()
    pinned = pinned_dir / "libn4m.so.2"
    shutil.copy2(loaded, pinned)
    for request in (pinned, pinned_dir):
        result = _probe(site, tmp_path, N4M_LIB_PATH=str(request))
        assert result["status"] == "loaded", result
        assert result["library_path"] == str(pinned)
        assert result["sha256"] == _sha256(loaded)


@pytest.mark.skipif(os.name == "nt", reason="needs a C compiler that builds ELF or Mach-O")
def test_incompatible_explicit_library_refuses(tmp_path):
    # A library that reports the previous ABI minor, as an older release does.
    source = tmp_path / "older.c"
    source.write_text(
        "#include <stdint.h>\n"
        f"uint32_t n4m_get_abi_version_major(void) {{ return {_ffi.ABI_VERSION_MAJOR}; }}\n"
        f"uint32_t n4m_get_abi_version_minor(void) {{ return {_ffi.ABI_VERSION_MINOR - 1}; }}\n"
        "uint32_t n4m_get_abi_version_patch(void) { return 0; }\n"
        "int n4m_check_abi_compatibility(uint32_t major, uint32_t minor) {\n"
        "    return major != n4m_get_abi_version_major() || minor > n4m_get_abi_version_minor();\n"
        "}\n",
        encoding="utf-8",
    )
    old = tmp_path / "libn4m.so.2"
    subprocess.run(["cc", "-shared", "-fPIC", "-o", old, source], check=True)
    site = _wheel_like_site(tmp_path, _loaded_library())
    result = _probe(site, tmp_path, N4M_LIB_PATH=str(old))
    assert result["status"] == "refused", result
    assert "ABI mismatch: library reports ABI" in result["error"]
    assert (
        f"requires ABI {_ffi.ABI_VERSION_MAJOR}.x with minor >= {_ffi.ABI_VERSION_MINOR}"
        in result["error"]
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="only an ELF file accepts extra bytes"
)
def test_alternate_explicit_library_loads_with_its_identity(tmp_path):
    # Same code, other bytes: the digest must come from the requested file.
    alternate = tmp_path / "libn4m-alternate.so.2"
    alternate.write_bytes(_loaded_library().read_bytes() + b"alternate")
    site = _wheel_like_site(tmp_path, _loaded_library())
    result = _probe(site, tmp_path, N4M_LIB_PATH=str(alternate))
    assert result["status"] == "loaded", result
    assert result["library_path"] == str(alternate)
    assert result["sha256"] == _sha256(alternate) != _sha256(_loaded_library())


# --------------------------------------------------------------------------- #
# pls4all honours the same exclusive override contract
# --------------------------------------------------------------------------- #


def test_pls4all_override_is_exclusive(tmp_path, monkeypatch):
    pls_ffi = pytest.importorskip("pls4all._ffi")
    target = tmp_path / "libn4m.so.2"
    target.write_bytes(b"x")
    other = tmp_path / "other"
    other.mkdir()
    (other / "libn4m.so").write_bytes(b"x")
    monkeypatch.setenv("PLS4ALL_LIB_PATH", str(target))
    monkeypatch.setenv("N4M_LIB_PATH", str(other))
    assert pls_ffi._candidate_paths() == [target]
    monkeypatch.delenv("PLS4ALL_LIB_PATH")
    assert pls_ffi._candidate_paths() == [other / "libn4m.so"]
    monkeypatch.setenv("N4M_LIB_PATH", str(tmp_path / "absent.so"))
    with pytest.raises(ImportError, match="the requested path does not exist"):
        pls_ffi._load_library()


def test_pls4all_discovers_native_build_in_renamed_checkout(tmp_path):
    pls_ffi = pytest.importorskip("pls4all._ffi")
    checkout = tmp_path / "methods-checkout"
    source = checkout / "bindings/python/src"
    shutil.copytree(
        Path(pls_ffi.__file__).parent,
        source / "pls4all",
        ignore=shutil.ignore_patterns("__pycache__", "lib"),
    )
    header = checkout / "cpp/include/n4m/n4m_version.h"
    header.parent.mkdir(parents=True)
    header.touch()
    built = checkout / "build/dev-release/cpp/src"
    built.mkdir(parents=True)
    library = Path(pls_ffi.lib._name)
    staged = shutil.copy2(library, built / library.name)
    env = {**os.environ, "PYTHONPATH": str(source)}
    env.pop("PLS4ALL_LIB_PATH", None)
    env.pop("N4M_LIB_PATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-s",
            "-c",
            "from pls4all._ffi import lib; print(lib._name)",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == Path(staged)
