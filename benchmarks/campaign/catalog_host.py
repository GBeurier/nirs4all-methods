"""Measure direct Methods calls and pipelines in one installed SDK."""

import argparse
import json
import subprocess
from pathlib import Path

from catalog.hosts import Host
from catalog.run import run_suite

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("crosswalk", "runner", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--sdk", default="rust", choices=("rust", "python", "r", "octave", "wasm")
    )
    parser.add_argument("--methods", nargs="+", help="Smoke test selected IDs only")
    args = parser.parse_args()
    if args.sdk == "python":
        from catalog.catalog_runner import manifest, python_runner

        with python_runner(args.runner) as runner:
            return run_suite(args, manifest(), runner)
    if args.sdk == "wasm":
        from catalog.browser import Browser

        browser = Browser(args.runner, HERE / "catalog/catalog_wasm.mjs")
        return run_suite(args, browser.manifest, browser)
    inventory = json.loads(subprocess.check_output([args.runner, "--manifest"]))
    runner = args.runner
    if args.sdk in ("r", "octave"):
        entry = HERE / (
            "catalog_host.R" if args.sdk == "r" else "catalog/catalog_octave.m"
        )
        runner = Host(args.sdk, args.runner, entry, inventory)
    return run_suite(args, inventory, runner)


if __name__ == "__main__":
    raise SystemExit(main())
