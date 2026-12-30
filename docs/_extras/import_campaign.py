"""Copy the results of a finished campaign into the inputs of the site."""

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

from sdk_campaign import SDK_NAMES

REPO = Path(__file__).resolve().parents[2]
CAMPAIGN = "anchored-campaign.json.gz"
FILES = (CAMPAIGN, "reference-problems.json.gz", *(f"reference-{sdk}.json.gz" for sdk in SDK_NAMES))


def problems(folder: Path, repo: Path = REPO) -> list[str]:
    """List every reason why the site would refuse these results."""
    sums = dict(line.split()[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
    if sums.keys() != set(FILES):
        return [f"SHA256SUMS lists other files: {sorted(sums.keys() ^ set(FILES))}"]
    changed = [name for name in FILES if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sums[name]]
    if changed:
        return [f"The files differ from SHA256SUMS: {changed}"]
    data = json.loads(gzip.decompress((folder / CAMPAIGN).read_bytes()))
    found = [] if data.get("complete") else ["The campaign is not complete. Read the log of its publish step."]
    for key, name in (("reference_model_sha256", "reference_model.json"), ("register_sha256", "discrepancy_register.json")):
        if data[key] != hashlib.sha256((repo / "parity" / name).read_bytes()).hexdigest():
            found.append(f"parity/{name} changed after the campaign. Run its publish step again with the present file.")
    if not any("executed_in" in run for scope in data["scopes"] for run in scope["runs"] if run["mode"] == "sdk"):
        print("Warning: no run says where it was called. The site will show 'Not recorded'.", file=sys.stderr)
    return found


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: import_campaign.py CAMPAIGN_OUTPUT_FOLDER", file=sys.stderr)
        return 2
    folder = Path(sys.argv[1])
    if found := problems(folder):
        print("Nothing was imported.", *found, sep="\n- ", file=sys.stderr)
        return 1
    target = REPO / "docs/benchmarks/mf1"
    for name in (*FILES, "SHA256SUMS"):
        shutil.copyfile(folder / name, target / name)
    model = (REPO / "parity/reference_model.json").read_bytes()
    (target / "reference-model.json.gz").write_bytes(gzip.compress(model, mtime=0))
    print(f"Imported {len(FILES)} files into {target.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
