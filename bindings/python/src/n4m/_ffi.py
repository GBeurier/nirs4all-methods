# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Single point of access to libn4m via :mod:`ctypes`.

The module discovers the shared library on import and binds ``argtypes`` /
``restype`` for every exported symbol declared in ``n4m.h``. The auto-
generated declarations live in :mod:`._ffi_decls` and are produced by
``scripts/generate_ffi_decls.py``.

Explicit override: when ``N4M_LIB_PATH`` is set to a non-empty value it is
the *only* source of candidates. A file path loads exactly that file; a
directory path tries the ``libn4m`` files inside that directory (in the
deterministic order below) and nothing else. If the requested path is absent,
contains no ``libn4m``, or every candidate is unloadable or ABI-incompatible,
import fails with a diagnostic naming the request — the loader never falls back
to a bundled, development or system library, so the runtime identity of a
process is exactly what the caller asked for.

Discovery order when ``N4M_LIB_PATH`` is unset or empty (highest priority
first), first ABI-compatible candidate wins:

  1. (reserved: the explicit ``N4M_LIB_PATH`` override described above).
  2. ``<site-packages>/<dist>.libs/`` — the sibling directory that
     ``auditwheel`` (Linux), ``delocate`` (macOS) and ``delvewheel``
     (Windows) graft the repaired, content-addressed library into. The
     Python *package* is ``n4m`` but the *distribution* is
     ``nirs4all-methods``, so the repaired dir is ``nirs4all_methods.libs``
     — never ``n4m.libs``. We therefore glob **all** ``*.libs`` siblings
     rather than assuming the package name.
  3. ``<package_dir>/lib/`` — wheel layout when libn4m is bundled directly
     as package data (the cibuildwheel fallback when no repair tool runs).
  4. Development fallback: ``<repo>/build/{dev-release,dev-debug,...}/cpp/src``.
  5. System search path (``ctypes.util.find_library`` / DLL search path).

The library is matched by glob (``libn4m*.so*`` / ``libn4m*.dylib`` /
``n4m*.dll`` / ``libn4m*.dll``) so a versioned SONAME (e.g.
``libn4m.so.1.10.0``) or an auditwheel-hashed name (``libn4m-7c4d2a1f.so.1``)
is picked up without hard-coding a version string.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from pathlib import Path

from . import _ffi_decls
from ._errors import check

_PKG_DIR = Path(__file__).resolve().parent

# Match the N4M_ABI_VERSION_* macros in cpp/include/n4m/n4m_version.h.
# Bumped additively with each minor ABI change; kept in sync with the header
# (see scripts/bump_version.sh, which fails --check on drift).
ABI_VERSION_MAJOR = 2
ABI_VERSION_MINOR = 28
ABI_VERSION_PATCH = 0
ABI_VERSION_STRING = f"{ABI_VERSION_MAJOR}.{ABI_VERSION_MINOR}.{ABI_VERSION_PATCH}"

# auditwheel renames the bundled library to ``libn4m-<8hexhash>.so.2``, so we
# accept ``libn4m*.so*`` in addition to the plain SONAME forms. On Windows the
# MSVC DLL is ``n4m.dll`` (CMake OUTPUT_NAME "n4m", no lib prefix); MinGW
# produces ``libn4m.dll``. Match both.
_LIB_PATTERNS = ("libn4m*.so*", "libn4m*.dylib", "n4m*.dll", "libn4m*.dll")

_loaded_path: Path | None = None


def _glob_libs(directory: Path) -> list[Path]:
    """Return all libn4m candidates under ``directory``, sorted for determinism."""
    found: list[Path] = []
    if not directory.is_dir():
        return found
    for pattern in _LIB_PATTERNS:
        found.extend(sorted(directory.glob(pattern)))
    return found


def _sibling_libs_dirs() -> list[Path]:
    """All ``*.libs`` sibling dirs of the package (auditwheel/delocate/delvewheel).

    The repair tools name the dir after the *distribution* (``nirs4all-methods``
    -> ``nirs4all_methods.libs``), not the package (``n4m``), so we glob every
    ``*.libs`` sibling rather than assuming a name.
    """
    parent = _PKG_DIR.parent
    dirs = [d for d in parent.glob("*.libs") if d.is_dir()]
    # Prefer THIS distribution's own repaired dir ("nirs4all-methods" ->
    # "nirs4all_methods.libs") over any other package's "*.libs" sibling that
    # might also contain an ABI-compatible libn4m and shadow ours.
    dirs.sort(key=lambda d: (d.name != "nirs4all_methods.libs", d.name))
    return dirs


_OVERRIDE_ENV = "N4M_LIB_PATH"


def _explicit_override() -> str | None:
    """The non-empty ``N4M_LIB_PATH`` request, or ``None`` when discovery applies."""
    env = os.environ.get(_OVERRIDE_ENV)
    return env if env else None


def _override_candidates(request: str) -> list[Path]:
    """Candidates confined to an explicit request (file, or files in a directory).

    The request is made absolute so ``dlopen`` treats it as a path and never
    consults the system search path for a bare name such as ``libn4m.so``.
    """
    requested = Path(os.path.abspath(request))
    if requested.is_file():
        return [requested]
    return _glob_libs(requested)


def _candidate_paths() -> list[Path]:
    # (1) Explicit override: a non-empty N4M_LIB_PATH replaces discovery
    #     entirely. It is never mixed with bundled/dev/system candidates.
    request = _explicit_override()
    if request is not None:
        return _override_candidates(request)

    paths: list[Path] = []

    # (2) auditwheel/delocate/delvewheel sibling ``<dist>.libs/``.
    for libs_dir in _sibling_libs_dirs():
        paths.extend(_glob_libs(libs_dir))

    # (3) Direct wheel layout: package_data ships libn4m under n4m/lib/.
    paths.extend(_glob_libs(_PKG_DIR / "lib"))

    # (4) Developer convenience: repo-root build directories.
    here = _PKG_DIR
    for _ in range(8):
        here = here.parent
        if not here or here == here.parent:
            break
        for preset in (
            "dev-release",
            "dev-debug",
            "blas-omp",
            "ci-linux-gcc12-release",
        ):
            paths.extend(_glob_libs(here / "build" / preset / "cpp" / "src"))

    # (5) System search path.
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        sys_path = ctypes.util.find_library("n4m")
        if sys_path:
            paths.append(Path(sys_path))
    elif sys.platform == "win32":
        for name in ("n4m.dll", "libn4m.dll"):
            paths.append(Path(name))
    return paths


def _reported_abi(lib: ctypes.CDLL) -> str:
    """ABI triple a loaded library reports about itself, for diagnostics."""
    try:
        parts = []
        for name in ("major", "minor", "patch"):
            fn = getattr(lib, f"n4m_get_abi_version_{name}")
            fn.argtypes = []
            fn.restype = ctypes.c_uint32
            parts.append(str(int(fn())))
        return ".".join(parts)
    except (AttributeError, OSError):
        return "unknown"


def _try_candidate(path: Path) -> tuple[ctypes.CDLL | None, OSError | None]:
    """Load ``path`` and accept it only if it is an ABI-compatible libn4m."""
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:  # pragma: no cover - host-specific
        return None, exc
    # Verify ABI compatibility before binding the full declaration table: an
    # older library lacks newer symbols, and reporting that as a missing symbol
    # would hide the real reason. The loaded library must expose MAJOR == ours
    # and MINOR >= ours; ``n4m_check_abi_compatibility`` returns N4M_OK (0).
    try:
        check_fn = lib.n4m_check_abi_compatibility
    except AttributeError as exc:
        # A globbed candidate may be some other shared object that loaded but
        # is not libn4m. Treat that like a load failure.
        return None, OSError(f"not a usable libn4m ({exc})")
    check_fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    check_fn.restype = ctypes.c_int
    status = check_fn(ABI_VERSION_MAJOR, ABI_VERSION_MINOR)
    if status != 0:
        return None, OSError(
            f"ABI mismatch: library reports ABI {_reported_abi(lib)} and rejected "
            f"header v{ABI_VERSION_STRING} (status {status}); this binding requires "
            f"ABI {ABI_VERSION_MAJOR}.x with minor >= {ABI_VERSION_MINOR}"
        )
    try:
        _ffi_decls.apply_argtypes(lib)
    except (AttributeError, OSError) as exc:
        return None, OSError(f"not a usable libn4m ({exc})")
    return lib, None


def _load() -> ctypes.CDLL:
    global _loaded_path
    errors: list[tuple[Path, OSError]] = []
    request = _explicit_override()
    candidates = _candidate_paths()
    for path in candidates:
        lib, error = _try_candidate(path)
        if lib is None:
            errors.append((path, error))
            continue
        _loaded_path = path
        return lib

    requirement = f"libn4m (ABI {ABI_VERSION_MAJOR}.x, >= {ABI_VERSION_STRING})"
    searched = (
        "\n".join(f"  - {p}: {e}" for p, e in errors) or "  (no candidates found)"
    )
    if request is not None:
        requested = Path(os.path.abspath(request))
        if not requested.exists():
            reason = "the requested path does not exist"
        elif requested.is_dir() and not candidates:
            reason = (
                "the requested directory contains no file matching "
                + ", ".join(_LIB_PATTERNS)
            )
        elif not candidates:
            reason = "the requested path is neither a regular file nor a directory"
        else:
            reason = "no requested candidate is a loadable, ABI-compatible libn4m"
        raise FileNotFoundError(
            f"{requirement} could not be loaded from the explicit "
            f"{_OVERRIDE_ENV}={request!r} ({requested}): {reason}.\n"
            f"Tried:\n{searched}\n"
            f"{_OVERRIDE_ENV} restricts loading to that file or directory; bundled, "
            f"development and system libraries are not considered while it is set. "
            f"Point it at a compatible libn4m, or unset it to use standard discovery."
        )
    raise FileNotFoundError(
        f"{requirement} could not be loaded.\n"
        f"Tried:\n{searched}\n"
        f"Set {_OVERRIDE_ENV} to the absolute path of libn4m.so / libn4m.dylib / n4m.dll."
    )


lib: ctypes.CDLL = _load()
"""The loaded libn4m handle. Argtypes/restype are already bound."""


def library_path() -> str:
    """Path of the loaded library (for diagnostics)."""
    return str(_loaded_path) if _loaded_path is not None else ""


def _method_result_string_vector(result: ctypes.c_void_p, key: bytes) -> list[str]:
    name = key.decode()
    count = ctypes.c_int64()
    check(lib.n4m_method_result_get_string_vector_size(result, key, ctypes.byref(count)), name)
    values = []
    for index in range(count.value):
        data, size = ctypes.c_char_p(), ctypes.c_int64()
        check(
            lib.n4m_method_result_get_string_vector_entry(
                result, key, index, ctypes.byref(data), ctypes.byref(size)
            ),
            name,
        )
        values.append(ctypes.string_at(data, size.value).decode("utf-8"))
    return values


__all__ = [
    "ABI_VERSION_MAJOR",
    "ABI_VERSION_MINOR",
    "ABI_VERSION_PATCH",
    "ABI_VERSION_STRING",
    "lib",
    "library_path",
]
