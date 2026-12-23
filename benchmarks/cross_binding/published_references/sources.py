# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Authors' code that has no package index: pinned by SHA-256, never committed, fetched on demand.

The files live in ``published-sources/`` of the qualification directory (``runtime.qualification_root()``, by default
``.qualification-envs`` beside the checkouts; ``N4M_PUBLISHED_SOURCES`` overrides this one directory). Populate it with
``python -m benchmarks.cross_binding.published_references.sources`` (an optional argument names another directory).
A file with other bytes is refused before an interpreter starts, so a result always names the exact published code
that produced it.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from benchmarks.cross_binding.published_references import runtime


@dataclass(frozen=True)
class Source:
    path: str
    url: str
    sha256: str
    provenance: str


SOURCES = {
    source.path: source
    for source in (
        Source(
            "airpls/airPLS.m",
            "https://raw.githubusercontent.com/zmzhang/airPLS/8a2f69d994745cbbc2d8fad1119c403d2fb2ce57/airPLS.m",
            "548208af065551d759b6a5902e3d7e442a92c28e2ec311b42158d0bccce538aa",
            "Zhang, Chen & Liang 2010, authors' MATLAB airPLS.m, github.com/zmzhang/airPLS commit 8a2f69d9 (LGPL)",
        ),
        Source(
            "airpls/airPLS.R",
            "https://raw.githubusercontent.com/zmzhang/airPLS_R/9f91b92338196483fba1c9423f117dc67d56d35a/R/airPLS.R",
            "9fbd2cfc732d4c0d11bf5fb0dcd9f577d0e6744bf7a4ef9859215ad805b1eaed",
            "Liang, Zhang & Chen, authors' R package airPLS 3.0.0, github.com/zmzhang/airPLS_R commit 9f91b923 (LGPL)",
        ),
        Source(
            "warping/WarpingTB.zip",
            "https://sid.erda.dk/share_redirect/B83t79Rsim/WarpingTB.zip",
            "3b3778c14d0d6d8146ab7ee72633ab2d62ffc2c3aa2c65de826e3b60fd0c583f",
            "Tomasi, van den Berg & Andersson 2004, authors' MATLAB WarpingTB (cow.m 2007-08-21, DMW.m), University of Copenhagen",
        ),
        Source(
            "icoshift/icoshift3.zip",
            "https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip",
            "6953fead9d6ca84f2e9ef6c41d09bf67abc1ecb194f8d45c21403245a690336b",
            "Savorani, Tomasi & Engelsen 2010, authors' MATLAB icoshift 3.0, University of Copenhagen",
        ),
        Source(
            "ios/spxy.m",
            "https://raw.githubusercontent.com/zmzhang/IOS/65736004cf246d384de4fa52bf6e128c800f5c85/spxy.m",
            "2710458edf2dc385e389c475a1f87cd5db4a424be2b35251e4c1175bd8f8eaec",
            "IOS spxy.m at commit 65736004cf246d384de4fa52bf6e128c800f5c85",
        ),
        Source(
            "rminer/metrics.R",
            "https://raw.githubusercontent.com/cran/rminer/9ba96300dc2d1f81f89b5e5ae0f1526881900ac1/R/metrics.R",
            "e07d03eb9b870e3aef4b844922e5206e06430a131d2c36ec187fb6ac7919ffb1",
            "Cortez, R package rminer 1.5.0 on CRAN, file R/metrics.R without the modelling dependencies (GPL-2)",
        ),
    )
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def directory() -> Path:
    """``N4M_PUBLISHED_SOURCES`` or ``published-sources`` of the qualification directory."""
    return Path(
        os.environ.get("N4M_PUBLISHED_SOURCES")
        or runtime.qualification_root() / "published-sources"
    )


def locate(path: str) -> Path:
    """The pinned file ``path`` under :func:`directory`; absent or altered bytes are refused."""
    root = directory()
    file = root / path
    if not file.is_file():
        raise ValueError(
            f"{file} is missing ({SOURCES[path].provenance}); run python -m "
            f"benchmarks.cross_binding.published_references.sources {root}"
        )
    if _sha256(file.read_bytes()) != SOURCES[path].sha256:
        raise ValueError(
            f"{file} has an unexpected SHA-256 (expected {SOURCES[path].sha256})"
        )
    return file


def available(path: str) -> bool:
    try:
        locate(path)
    except ValueError:
        return False
    return True


def fetch(directory: Path) -> None:
    """Download every pinned file into ``directory``, refusing bytes that do not match their SHA-256."""
    for source in SOURCES.values():
        with urllib.request.urlopen(source.url, timeout=60) as response:
            data = response.read()
        if _sha256(data) != source.sha256:
            raise ValueError(f"{source.url} returned unexpected bytes")
        target = directory / source.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]) if len(sys.argv) > 1 else directory())
