"""Run the catalog of Core in the installed R SDK.

Core runs its catalog in Rust, Python, Octave and a page. Its R package has no
numerical path, so the direct arm of R belongs to this campaign: the worker is
`catalog_host.R`. The arguments and the records are those of `run.py` in
`tests/parity/catalog` of Core, which must be on `PYTHONPATH`.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def installed_host(sdk, runner, entry, manifest):
    """The persistent workers of an installed SDK, R or Octave."""
    from hosts import Host

    host = Host(sdk, runner, Path(entry), manifest)
    if sdk == "r":
        host.command = ["Rscript", "--vanilla", entry]
    return host


def main():
    import run

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("crosswalk", "runner", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    # `run_suite` records the revision of the repository of `entry`.
    args.entry = Path(os.environ["RS"]) / "DESCRIPTION"
    args.sdk, args.baseline, args.generic = "r", False, False
    manifest = json.loads(subprocess.check_output([args.runner, "--manifest"]))
    host = installed_host("r", args.runner, HERE / "catalog_host.R", manifest)
    return run.run_suite(args, manifest, host)


if __name__ == "__main__":
    raise SystemExit(main())
