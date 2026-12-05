# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the SDK qualification in the pinned reference runtime.

The direct prediction evidence runs in the interpreter that ``parity/environments/env-py-sklearn-1.4``
describes (NumPy 1.26.4, SciPy 1.11.4, scikit-learn 1.4.2). The Python SDK qualification must record the
same reference versions, but the SDK environment carries NumPy 2.x and scikit-learn 1.9.x. This module builds
an isolated dependency overlay: one symlink per top-level entry of the SDK ``site-packages`` except the
pinned packages and the packages that require NumPy 2. Put the overlay on ``PYTHONPATH`` and run it with the
pinned interpreter. The pinned interpreter keeps its own NumPy, SciPy and scikit-learn, because the overlay
cannot shadow them, and ``check`` proves that against the lock.

    python -m benchmarks.cross_binding.pinned_reference_runtime build --sdk-site-packages SP --out OVERLAY
    python -m benchmarks.cross_binding.pinned_reference_runtime check --python PINNED --overlay OVERLAY
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "parity" / "environments" / "env-py-sklearn-1.4" / "requirements.lock"
# Distribution names whose files must come from the pinned interpreter alone.
PINNED = ("numpy", "scipy", "scikit_learn", "sklearn", "joblib", "threadpoolctl")
# Packaging tools and the editable-install hooks of the SDK environment. The SDK source goes on PYTHONPATH.
TOOLING = ("pip", "setuptools", "pkg_resources", "wheel", "_distutils_hack", "distutils-precedence", "__editable__",
           "__pycache__")
# The JAX stack imports NumPy 2 only attributes while it is imported, and the SDK imports it from its
# component serializer. Without it the SDK takes its ImportError path, and no prediction route uses it.
NUMPY2_ONLY = ("jax", "jaxlib", "flax", "optax", "orbax", "chex")


def normalize(name: str) -> str:
    return re.split(r"-\d|\.dist-info|\.libs|\.py$|\.pth$", name, maxsplit=1)[0].replace("-", "_").casefold()


def classify(entry: str) -> str | None:
    """Return why a site-packages entry stays out of the overlay, or None when it belongs in."""
    stem = normalize(entry)
    if stem in PINNED:
        return "pinned"
    if any(stem == normalize(tool) or stem.startswith(normalize(tool)) for tool in TOOLING):
        return "tooling"
    if stem in NUMPY2_ONLY or stem.startswith("orbax"):
        return "numpy2-only"
    return None


def build(site_packages: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    linked, excluded = [], {}
    for entry in sorted(site_packages.iterdir()):
        reason = classify(entry.name)
        if reason:
            excluded[entry.name] = reason
            continue
        (out / entry.name).symlink_to(entry.resolve())
        linked.append(entry.name)
    manifest = {"schema": "n4m-pinned-reference-overlay-v1", "source": str(site_packages),
                "linked": len(linked), "excluded": excluded}
    (out / "overlay.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def read_lock(path: Path = LOCK) -> dict[str, str]:
    pins = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([0-9][^\s#]*)", line.strip())
        if match:
            pins[normalize(match.group(1))] = match.group(2)
    return pins


PROBE = """
import importlib.metadata as md, json, sys
import numpy, scipy, sklearn, joblib, threadpoolctl
print(json.dumps({"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
 "scikit_learn": sklearn.__version__, "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__,
 "files": {m.__name__: m.__file__ for m in (numpy, scipy, sklearn, joblib, threadpoolctl)}}))
"""


def check(python: Path, overlay: Path | None, lock: Path = LOCK) -> dict:
    """Import the pinned packages through the overlay and require the lock versions from the interpreter itself."""
    import os

    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    if overlay:
        present = sorted(entry.name for entry in overlay.iterdir() if classify(entry.name) == "pinned")
        if present:
            raise ValueError(f"the overlay contains pinned packages that would shadow the interpreter: {present}")
        env["PYTHONPATH"] = str(overlay)
    result = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True, env=env, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[-800:])
    seen = json.loads(result.stdout)
    pins = read_lock(lock)
    wrong = {name: (seen[name], version) for name, version in pins.items() if name in seen and seen[name] != version}
    if wrong:
        raise ValueError(f"the interpreter differs from the lock: {wrong}")
    if overlay:
        shadowed = {name: path for name, path in seen["files"].items() if Path(path).resolve().is_relative_to(overlay.resolve())}
        if shadowed:
            raise ValueError(f"the overlay shadows pinned packages: {shadowed}")
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--sdk-site-packages", type=Path, required=True)
    build_parser.add_argument("--out", type=Path, required=True)
    check_parser = commands.add_parser("check")
    check_parser.add_argument("--python", type=Path, required=True)
    check_parser.add_argument("--overlay", type=Path)
    check_parser.add_argument("--lock", type=Path, default=LOCK)
    args = parser.parse_args()
    if args.command == "build":
        manifest = build(args.sdk_site_packages, args.out)
        print(json.dumps({key: manifest[key] for key in ("linked",)} | {"excluded": len(manifest["excluded"])}))
        return 0
    print(json.dumps(check(args.python, args.overlay, args.lock), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
