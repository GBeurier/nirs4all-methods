# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Which packaged runtime a staged case replays its WASM archive on.

A preview packages one default runtime at ``runtime/``: every WASM archive of a preview that names no
other runtime was measured on it. Archives measured on a different Core or Methods build keep a
packaged copy of that build next to the default, at ``runtimes/<id>/{core,methods}``, listed in
``runtimes/index.json`` with the five asset digests every Core WASM run records in its own
``run.json``. A case then names its runtime with ``wasmRuntime: <id>`` beside ``wasmReplay``.

The id is only a stable directory name. What a case replays on is never inferred from its host, id,
time or position: it is the packaged runtime whose five digests equal the ones the archive recorded
when it was measured, and a case that names a runtime must be measured on exactly that one.

A preview that packages no ``runtimes/`` and declares no ``wasmRuntime`` keeps the original contract:
every WASM archive must be measured on ``runtime/``.

This module is stdlib-only so the site publisher can share the validation with the stager.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

FIELD = "wasmRuntime"
DEFAULT_ROOT = "runtime"
EXTRA_ROOT = "runtimes"
REGISTRY = f"{EXTRA_ROOT}/index.json"
SCHEMA = "n4m-wasm-replay-runtimes-v1"
# Recorded run.runtime digest -> the packaged asset it identifies, under ``runtime/`` or ``runtimes/<id>/``.
ASSETS = MappingProxyType({
    "coreSdkModuleSha256": "core/src/index.js",
    "coreWasmModuleSha256": "core/native/nirs4all_core_wasm_native.js",
    "coreWasmSha256": "core/native/nirs4all_core_wasm_native_bg.wasm",
    "methodsModuleSha256": "methods/index.js",
    "methodsWasmSha256": "methods/n4m.wasm",
})
RUNTIME_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
SHA256 = re.compile(r"[a-f0-9]{64}")
# A runtime is Core plus Methods. The page's import map supplies ``yaml`` once for every runtime.
PACKAGED_PARTS = ("core", "methods")


def _digest(root: Path, asset: str, label: str) -> str:
    path = root / asset
    # A regular file that stays inside the runtime directory: neither the asset nor a directory above it is a link out.
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{label}: missing packaged WASM replay runtime asset")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_digests(root: Path, label: str) -> dict[str, str]:
    """The five asset digests of a runtime directory, keyed like the ones a WASM run records."""
    return {key: _digest(root, asset, f"{label}/{asset}") for key, asset in ASSETS.items()}


def runtime_id(value, where: str) -> str:
    if not isinstance(value, str) or not RUNTIME_ID.fullmatch(value):
        raise ValueError(f"{where}: invalid WASM replay runtime id {value!r}")
    return value


def wasm_archives(case: Mapping) -> list[str]:
    """The archives of a case that the page replays in WebAssembly."""
    return ([case["native"]] if case.get("language") == "JavaScript" else []) + (
        [case["wasmReplay"]] if "wasmReplay" in case else [])


def _unique_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{REGISTRY}: duplicate key {sorted({key for key in keys if keys.count(key) > 1})}")
    return dict(pairs)


def read_registry(preview: Path) -> dict[str, dict[str, str]]:
    """The registered extra runtimes (id -> asset digests); empty when the preview packages only ``runtime/``."""
    path = preview / REGISTRY
    if (preview / EXTRA_ROOT).is_symlink():
        raise ValueError(f"{EXTRA_ROOT}/: not a directory")
    if not path.is_symlink() and not path.exists():
        if (preview / EXTRA_ROOT).exists():
            raise ValueError(f"{EXTRA_ROOT}/ is packaged without {REGISTRY}")
        return {}
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{REGISTRY}: not a regular file")
    try:
        document = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"{REGISTRY}: not valid JSON ({error})") from error
    if not isinstance(document, dict) or set(document) != {"schema", "runtimes"} or document["schema"] != SCHEMA:
        raise ValueError(f"{REGISTRY}: expected exactly schema {SCHEMA} and runtimes")
    runtimes = document["runtimes"]
    if not isinstance(runtimes, dict) or not runtimes:
        raise ValueError(f"{REGISTRY}: lists no runtime")
    for identifier, record in runtimes.items():
        runtime_id(identifier, REGISTRY)
        assets = record.get("assets") if isinstance(record, dict) and set(record) == {"assets"} else None
        if (not isinstance(assets, dict) or set(assets) != set(ASSETS)
                or not all(isinstance(value, str) and SHA256.fullmatch(value) for value in assets.values())):
            raise ValueError(f"{REGISTRY}: {identifier} must record exactly the digests of {sorted(ASSETS)}")
    if list(runtimes) != sorted(runtimes):
        raise ValueError(f"{REGISTRY}: runtimes are not in canonical (sorted) order")
    return {identifier: dict(record["assets"]) for identifier, record in runtimes.items()}


@dataclass(frozen=True)
class Packaged:
    """The default runtime and the registered extra runtimes of one preview, verified against their files."""

    default: dict[str, str] | None
    extras: dict[str, dict[str, str]]

    def candidates(self, recorded: Mapping) -> list[str | None]:
        """Every packaged runtime (``None`` is the default) whose five digests equal the recorded ones."""
        observed = {key: recorded.get(key) for key in ASSETS}
        return [*([None] if self.default == observed else []),
                *(identifier for identifier, digests in self.extras.items() if digests == observed)]


def load(preview: Path, replays: bool) -> Packaged:
    """Read ``runtime/`` (when some case replays in WebAssembly) and the registry, and check them against the files.

    Refuses: a registry that is not canonical, lists a duplicate id, or does not match the directories one for one;
    a directory or asset that is missing, a symbolic link, or whose digest differs from the registry; and two
    runtimes (the default included) with the same five digests, which would make a recorded runtime ambiguous.
    """
    extras = read_registry(preview)
    default = asset_digests(preview / DEFAULT_ROOT, DEFAULT_ROOT) if replays else None
    if extras:
        directory = preview / EXTRA_ROOT
        listed = sorted(child.name for child in directory.iterdir())
        if listed != sorted([*extras, "index.json"]):
            raise ValueError(f"{EXTRA_ROOT}/ holds {listed}, not exactly {sorted([*extras, 'index.json'])}")
    seen: dict[tuple, str] = {}
    if default is not None:
        seen[tuple(sorted(default.items()))] = DEFAULT_ROOT
    for identifier, registered in extras.items():
        root = preview / EXTRA_ROOT / identifier
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"{EXTRA_ROOT}/{identifier}: not a directory")
        actual = asset_digests(root, f"{EXTRA_ROOT}/{identifier}")
        if differing := [key for key in ASSETS if actual[key] != registered[key]]:
            raise ValueError(f"{EXTRA_ROOT}/{identifier}: {ASSETS[differing[0]]} differs from its registered digest")
        if previous := seen.get(tuple(sorted(actual.items()))):
            raise ValueError(f"{EXTRA_ROOT}/{identifier}: same assets as {previous}; a measured runtime has one id")
        seen[tuple(sorted(actual.items()))] = f"{EXTRA_ROOT}/{identifier}"
    return Packaged(default, extras)


def route(catalog: Mapping, packaged: Packaged, recorded: Mapping[str, Mapping], *, assign: bool) -> dict[str, int]:
    """Check (and with ``assign``, record) the runtime of every WASM replay of ``catalog``.

    ``recorded`` maps each WASM archive path of the catalog to the ``run.runtime`` it recorded. A case that names no
    runtime must be measured on the default one; with ``assign`` a case measured on exactly one registered runtime
    gets ``wasmRuntime`` instead of a refusal. All archives of a case share one runtime, because the page loads one.
    Returns the number of cases per runtime (``None`` of the default is reported as ``runtime``).
    """
    used: dict[str, int] = {}
    for method, entry in catalog.items():
        for case in entry["cases"]:
            where = f"{method}/{case['id']}"
            paths = wasm_archives(case)
            declared = case.get(FIELD)
            if declared is not None:
                runtime_id(declared, f"{where} {FIELD}")
                if not paths:
                    raise ValueError(f"{where}: {FIELD} names a runtime but the case has no WASM replay archive")
                if declared not in packaged.extras:
                    raise ValueError(f"{where}: {FIELD} {declared} is not a packaged WASM replay runtime")
            owners = set()
            for path in paths:
                matches = packaged.candidates(recorded[path])
                if declared is not None:
                    if declared not in matches:
                        raise ValueError(f"{path}: recorded WASM runtime differs from the runtime {declared} that {where} names")
                    owners.add(declared)
                elif None in matches:
                    owners.add(None)
                elif assign and matches:
                    owners.add(matches[0])
                elif matches:
                    raise ValueError(f"{path}: measured on the packaged runtime {matches[0]}, which {where} does not name")
                else:
                    raise ValueError(f"{path}: packaged WASM replay runtime differs from the measured runtime")
            if len(owners) > 1:
                raise ValueError(f"{where}: its WASM archives were measured on different runtimes")
            if not owners:
                continue
            (owner,) = owners
            if owner is not None and assign:
                case[FIELD] = owner
            used[owner or DEFAULT_ROOT] = used.get(owner or DEFAULT_ROOT, 0) + 1
    if unused := sorted(set(packaged.extras) - set(used)):
        raise ValueError(f"{EXTRA_ROOT}/: no case replays on {unused}")
    return dict(sorted(used.items()))


def stage_runtimes(stage: Path, sources: Mapping[str, Path]) -> dict[str, dict[str, str]]:
    """Copy measured runtimes to ``runtimes/<id>/`` and (re)write the registry in canonical order.

    A source is a runtime root holding ``core/`` and ``methods/`` (``node_modules`` is not packaged). An id that is
    already packaged, or a source that is not a plain tree of the five measured assets, is refused. Whether any case
    replays on the copy, and that its digests are distinct, is checked by ``load`` and ``route``.
    """
    registered = read_registry(stage)
    for identifier, source in sources.items():
        runtime_id(identifier, "--wasm-runtime")
        if identifier in registered:
            raise ValueError(f"{EXTRA_ROOT}/{identifier}: already packaged")
        source = Path(source)
        if source.is_symlink() or not source.is_dir():
            raise ValueError(f"--wasm-runtime {identifier}: {source} is not a directory")
        digests = asset_digests(source, f"--wasm-runtime {identifier}")
        for part in PACKAGED_PARTS:
            if any(child.is_symlink() for child in (source / part).rglob("*")
                   if "node_modules" not in child.relative_to(source).parts):
                raise ValueError(f"--wasm-runtime {identifier}: {part}/ contains a symbolic link")
            shutil.copytree(source / part, stage / EXTRA_ROOT / identifier / part,
                            ignore=shutil.ignore_patterns("node_modules"))
        registered[identifier] = digests
    document = {"schema": SCHEMA, "runtimes": {identifier: {"assets": registered[identifier]}
                                              for identifier in sorted(registered)}}
    if registered:
        (stage / REGISTRY).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return registered


def recorded_runtime(archive: Path) -> dict:
    """The ``run.runtime`` of an n4a container, read without Core (the container is a zip with a ``run.json``)."""
    try:
        with zipfile.ZipFile(archive) as container:
            return json.loads(container.read("run.json")).get("runtime", {})
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"{archive.name}: no readable run.json ({error})") from error


def verify_preview(preview: Path, catalog: Mapping, recorded: Callable[[Path], Mapping] = recorded_runtime) -> dict:
    """Publisher-side check of a finished preview; ``{}`` when it keeps the original single-runtime contract.

    A preview with no registry and no ``wasmRuntime`` is not re-measured here (the stager verified it against
    ``runtime/``). One that packages extra runtimes must route every WASM replay exactly, with no assignment.
    """
    declared = any(FIELD in case for entry in catalog.values() for case in entry["cases"])
    registered = read_registry(preview)
    if not registered and not declared:
        return {}
    paths = {path for entry in catalog.values() for case in entry["cases"] for path in wasm_archives(case)}
    packaged = load(preview, True)
    route(catalog, packaged, {path: recorded(preview / path) for path in sorted(paths)}, assign=False)
    return {identifier: {ASSETS[key]: value for key, value in digests.items()}
            for identifier, digests in packaged.extras.items()}
