#!/usr/bin/env python3
"""Package reviewed Methods replay archives for GitHub Pages."""

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAGES_LIMIT = 1_000_000_000
REPLAY_HOST = 'id="pipeline-replay"'
ENCODING = 'data-archive-encoding="gzip"'


def pack_archive(source: Path) -> int:
    """Write a reversible transport copy and return the original byte count."""
    contents = source.read_bytes()
    target = source.with_suffix(".n4a.gz")
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(gzip.compress(contents, compresslevel=5, mtime=0))
    if gzip.decompress(temporary.read_bytes()) != contents:
        raise ValueError(f"{source}: packed archive does not restore the verified bytes")
    temporary.replace(target)
    return len(contents)


def pack_site(site: Path) -> tuple[int, int]:
    """Pack replay archives in a staged site after its scientific receipts are verified."""
    page = site / "pipeline-replay.html"
    markup = page.read_text(encoding="utf-8")
    if markup.count(REPLAY_HOST) != 1 or ENCODING in markup:
        raise ValueError("Expected the unpacked pipeline replay page")
    root = site / "_static" / "pipeline-preview"
    archives = sorted(root.rglob("*.n4a"))
    if not archives:
        raise ValueError("The reviewed site has no n4a archives")

    with ThreadPoolExecutor(max_workers=4) as executor:
        original_bytes = sum(executor.map(pack_archive, archives))

    # Count the tar headers and 512-byte padding along with the files.
    total = sum(
        512 + (item.stat().st_size + 511) // 512 * 512 if item.is_file() else 512
        for item in site.rglob("*")
    )
    removed = sum(512 + (item.stat().st_size + 511) // 512 * 512 for item in archives)
    packed_size = total - removed
    if packed_size > PAGES_LIMIT:
        raise ValueError(f"Packed Methods site exceeds the GitHub Pages limit: {packed_size} bytes")

    temporary = page.with_suffix(".tmp")
    temporary.write_text(markup.replace(REPLAY_HOST, f"{REPLAY_HOST} {ENCODING}"), encoding="utf-8")
    temporary.replace(page)
    for archive in archives:
        archive.unlink()
    return original_bytes, packed_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="Local staging directory of the reviewed site")
    args = parser.parse_args()
    try:
        archived, packed_size = pack_site(args.site)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not pack the Methods Pages site: {error}\n")
    print(f"Packed {archived:,} bytes of sealed archives. Estimated Pages tar size: {packed_size:,} bytes.")


if __name__ == "__main__":
    main()
