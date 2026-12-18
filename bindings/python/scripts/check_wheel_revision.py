# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Check the installed wheel's actual native library in cibuildwheel."""

import argparse
import ctypes
import re
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=("n4m", "pls4all"))
    parser.add_argument("revision")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("Expected a full Git commit SHA")

    package = distribution("nirs4all-methods" if args.module == "n4m" else "pls4all")
    library = import_module(f"{args.module}._ffi").lib
    path = Path(library._name).resolve()
    if not any(
        entry.locate().resolve() == path
        for entry in package.files or ()
        if entry.name == path.name
    ):
        raise SystemExit(f"The installed wheel does not own {path}")
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    actual = library.n4m_get_git_revision()
    if actual != args.revision.encode("ascii"):
        raise SystemExit(
            f"{path} reports revision {actual!r}, expected {args.revision}"
        )
    print(f"Verified {path} at {args.revision}")


if __name__ == "__main__":
    main()
