"""Join repeated phase-one measurements to declared CLI operands by exact digest."""

import json
import math
from collections import defaultdict
from statistics import median

from campaign import library, read, sha

from benchmarks.cross_binding import reference_model

PROTOCOL = "n4m.cli-adapter-pair.v1"


def check_samples(samples, count):
    for arm in ("native", "reference"):
        clocks = samples[arm]
        if (
            len(clocks["warmup_ms"]) != 1
            or len(clocks["samples_ms"]) != count
            or not all(
                math.isfinite(x) and x > 0
                for x in clocks["warmup_ms"] + clocks["samples_ms"]
            )
        ):
            raise ValueError(f"{arm}: incomplete or invalid paired clock")


def trials(root, count):
    """Retain the warm-up only if the outputs match in every trial."""
    for path in sorted(root.iterdir()):
        grouped = defaultdict(list)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["method"], row["scenario"], row["fixture_sha256"]
                grouped[key].append(row)
        for key, rows in grouped.items():
            if [r["trial"] for r in rows] != list(range(count + 1)):
                raise ValueError(f"{path.name}: incomplete set for {key}")
            first = rows[0]
            for arm in first["runs"]:
                if arm["role"] != "reference":
                    continue
                ids = [a["id"] for a in first["runs"] if a["role"] == "native"] + [
                    arm["id"]
                ]
                if len(ids) != 2:
                    continue
                samples = {}
                runs = []
                for name, identifier in zip(("native", "reference"), ids, strict=True):
                    observed = [
                        a for r in rows for a in r["runs"] if a["id"] == identifier
                    ]
                    if len(observed) != len(rows) or any(
                        any(
                            a.get(k) != observed[0].get(k)
                            for k in (
                                "sha256",
                                "role",
                                "implementation",
                                "language",
                                "version",
                            )
                        )
                        for a in observed[1:]
                    ):
                        print("Unstable output or identity", key, identifier)
                        break
                    runs.append(observed[0])
                    samples[name] = dict(
                        warmup_ms=[observed[0]["elapsed_ms"]],
                        samples_ms=[a["elapsed_ms"] for a in observed[1:]],
                    )
                else:
                    if any(
                        (r["library"], r["revision"])
                        != (first["library"], first["revision"])
                        for r in rows
                    ):
                        raise ValueError(f"Build changed during replay: {key}")
                    yield (
                        key,
                        runs,
                        samples,
                        first["library"],
                        first["revision"],
                        path.name,
                    )


def composed_clocks(cli):
    from benchmarks.cross_binding.remeasure_cli_pairs import digest

    for row in read(cli / "raw/composed.json")["cases"]:
        key = row["method"], row["scenario"], row["fixture_sha256"]
        arms = [dict(a, sha256=digest(a["output"])) for a in row["runs"]["cli"]]
        yield (
            key,
            arms,
            row["clock_samples"],
            arms[0]["native_library_sha256"],
            row["revision"],
            "composed",
        )


def merge(timings, cli, root, scopes):
    from itertools import chain

    identity = read(cli / "identity.json")
    count = identity["samples"]
    if count < 5:
        raise ValueError("The repeated campaign needs at least five samples")
    indexed = {
        (s["method"], s["scenario"], s["fixture_sha256"]): s
        for s in scopes
        if not s.get("sdk")
    }
    methods = defaultdict(dict)
    for method, pairs in timings["methods"].items():
        for pair in pairs:
            key = method, pair["fixture"], pair["fixture_sha256"]
            methods[method][key, pair["reference"]] = pair
    hashes = {
        build: sha(library(build))
        for build in ("dev-release", "analysis-all", "analysis-fanova")
    }
    for key, arms, samples, lib, revision, lane in chain(
        trials(root, count), composed_clocks(cli)
    ):
        if key not in indexed:
            raise ValueError(f"Unknown fixture: {key}")
        scope = indexed[key]
        recorded = {a["id"]: a for a in scope["runs"]}
        native, reference = arms
        ref = recorded.get(reference["id"])
        if not ref or ref.get("reference_role") not in {
            reference_model.PRIMARY,
            reference_model.SECONDARY,
        }:
            continue
        if (
            revision != scope["revision"]
            or lib != hashes[recorded[native["id"]].get("build", "dev-release")]
        ):
            raise ValueError(f"Build mismatch: {key}")
        if any(
            recorded[a["id"]]["output_sha256"] != a["sha256"]
            or any(
                a.get(k) != recorded[a["id"]].get(k)
                for k in ("implementation", "language", "role", "version")
            )
            for a in arms
        ):
            print("Different CLI output or identity", key, reference["id"])
            continue
        check_samples(samples, count)
        pair = dict(
            fixture=key[1],
            fixture_sha256=key[2],
            native=native["id"],
            reference=reference["id"],
            native_output=native["sha256"],
            reference_output=reference["sha256"],
            samples=count,
            clock_samples=samples,
            native_library_sha256=lib,
            native_revision=revision,
            protocol=PROTOCOL,
            lane=lane,
            scope="Paired standalone qualification calls with adapter costs",
            native_route=native.get("transport", "Portable C++ via the CLI adapter"),
            reference_route=reference["implementation"],
        )
        for arm in ("native", "reference"):
            pair[arm + "_ms"] = median(samples[arm]["samples_ms"])
        methods[key[0]][key, reference["id"]] = pair
    return dict(
        timings, methods={m: list(pairs.values()) for m, pairs in methods.items()}
    )
