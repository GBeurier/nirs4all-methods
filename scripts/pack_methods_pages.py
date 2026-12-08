#!/usr/bin/env python3
"""Package reviewed Methods replay data for GitHub Pages."""

import argparse
import gzip
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAGES_LIMIT = 1_000_000_000
REPLAY_HOST = 'id="pipeline-replay"'
ENCODING = 'data-archive-encoding="gzip"'
RECEIPT_ENCODING = 'data-receipt-encoding="gzip"'


def pack_file(source: Path) -> int:
    """Write a reversible transport copy and return the original byte count."""
    contents = source.read_bytes()
    target = source.with_suffix(f"{source.suffix}.gz")
    if target.is_file():
        try:
            if gzip.decompress(target.read_bytes()) == contents:
                return len(contents)
        except (OSError, EOFError):
            pass
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(gzip.compress(contents, compresslevel=5, mtime=0))
    if gzip.decompress(temporary.read_bytes()) != contents:
        raise ValueError(f"{source}: packed archive does not restore the verified bytes")
    temporary.replace(target)
    return len(contents)


def pack_site(site: Path) -> tuple[int, int]:
    """Pack archives and SDK receipts after the staged site is verified."""
    page = site / "pipeline-replay.html"
    markup = page.read_text(encoding="utf-8")
    if markup.count(REPLAY_HOST) != 1 or ENCODING in markup or RECEIPT_ENCODING in markup:
        raise ValueError("Expected the unpacked pipeline replay page")
    root = site / "_static" / "pipeline-preview"
    archives = sorted(root.rglob("*.n4a"))
    if not archives:
        raise ValueError("The reviewed site has no n4a archives")

    # Keep the public index and the runtime package manifests readable at their URLs.
    receipts = []
    for path in root.rglob("*.json"):
        parts = path.relative_to(root).parts
        if len(parts) > 1 and parts[0] not in {"runtime", "runtimes"}:
            receipts.append(path)
    packed = archives + receipts
    with ThreadPoolExecutor(max_workers=4) as executor:
        original_bytes = sum(executor.map(pack_file, packed))

    cache = site / ".doctrees"
    build_info = site / ".buildinfo"
    # Count the tar headers and 512-byte padding along with the files.
    total = sum(
        512 + (item.stat().st_size + 511) // 512 * 512 if item.is_file() else 512
        for item in site.rglob("*")
        if item != build_info and not item.is_relative_to(cache)
    )
    removed = sum(512 + (item.stat().st_size + 511) // 512 * 512 for item in packed)
    packed_size = total - removed
    if packed_size > PAGES_LIMIT:
        raise ValueError(f"Packed Methods site exceeds the GitHub Pages limit: {packed_size} bytes")

    if cache.is_dir():
        shutil.rmtree(cache)
    build_info.unlink(missing_ok=True)
    temporary = page.with_suffix(".tmp")
    temporary.write_text(
        markup.replace(REPLAY_HOST, f"{REPLAY_HOST} {ENCODING} {RECEIPT_ENCODING}"),
        encoding="utf-8",
    )
    temporary.replace(page)
    for path in packed:
        path.unlink()
    return original_bytes, packed_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="Local staging directory of the reviewed site")
    args = parser.parse_args()
    try:
        archived, packed_size = pack_site(args.site)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not pack the Methods Pages site: {error}\n")
    print(f"Packed {archived:,} bytes of replay data. Estimated Pages tar size: {packed_size:,} bytes.")


if __name__ == "__main__":
    main()
