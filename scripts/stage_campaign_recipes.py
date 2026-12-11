#!/usr/bin/env python3
"""Extract exact recipe files named by the campaign's SDK run digests."""

import argparse
import gzip
import json
import os
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

FORMATS = {".json", ".yaml", ".yml"}
ZIP_RECIPES = {"recipe.json", "recipe.yaml", "recipe.yml"}


def embedded_recipes(record):
    """Read serialized pipeline bytes preserved in SDK execution receipts."""
    if isinstance(record, dict):
        recipe = record.get("recipe")
        format_name = record.get("recipe_format")
        if isinstance(recipe, str) and format_name in ("json", "yaml"):
            yield recipe.encode("utf-8"), f".{format_name}"
        for value in record.values():
            if isinstance(value, (dict, list)):
                yield from embedded_recipes(value)
    elif isinstance(record, list):
        for value in record:
            if isinstance(value, (dict, list)):
                yield from embedded_recipes(value)


def extract(campaign: Path, sources: list[Path], out: Path) -> tuple[int, int, int]:
    """Write one copy of each matching payload, preserving its original bytes."""
    data = json.loads(gzip.decompress(campaign.read_bytes()))
    wanted = {
        run["recipe_sha256"]
        for scope in data["scopes"]
        for run in scope["runs"]
        if run["mode"] == "sdk" and run.get("recipe_sha256")
    }
    found = {}
    out.mkdir(parents=True, exist_ok=True)

    def store(payload: bytes, suffix: str) -> None:
        digest = sha256(payload).hexdigest()
        if digest in wanted and digest not in found:
            (out / f"{digest}{suffix}").write_bytes(payload)
            found[digest] = len(payload)

    for source in sources:
        if not source.is_dir():
            raise ValueError(f"Recipe source is not a directory: {source}")
        for folder, dirs, names in os.walk(source):
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and d != "site-packages"
            )
            for name in sorted(names):
                path = Path(folder, name)
                if (
                    path.suffix in FORMATS
                    and "recipe" in str(path.relative_to(source)).casefold()
                ):
                    store(path.read_bytes(), path.suffix)
                elif path.suffix == ".json" and any(
                    label in path.stem for label in ("sdk", "summary", "measurement")
                ):
                    record = path.read_bytes()
                    if b'"recipe_format"' in record and b'"recipe_sha256"' in record:
                        for payload, suffix in embedded_recipes(json.loads(record)):
                            store(payload, suffix)
                elif path.suffix == ".n4a":
                    try:
                        with ZipFile(path) as archive:
                            for member in archive.namelist():
                                recipe = PurePosixPath(member)
                                if recipe.name in ZIP_RECIPES:
                                    store(archive.read(member), recipe.suffix)
                                elif recipe.name == "run.json":
                                    for payload, suffix in embedded_recipes(
                                        json.loads(archive.read(member))
                                    ):
                                        store(payload, suffix)
                    except (BadZipFile, FileNotFoundError):
                        # The tree can also contain non-ZIP .n4a versions or transient outputs.
                        continue
    return len(found), len(wanted), sum(found.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path, action="append")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    found, total, size = extract(args.campaign, args.source, args.out)
    print(f"{found}/{total} unique SDK recipes ({size:,} bytes)")


if __name__ == "__main__":
    main()
