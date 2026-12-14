"""Repeat the live CLI adapters with a warm-up and retain per-trial output commitments."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from campaign import ARCHIVE, runtime


def draw_cases(args):
    """Time the calls yielding the projected values, including the actual draw replay."""
    import n4m
    from measure import HOST, document, elapsed

    from benchmarks.cross_binding import draws_published_campaign as projector
    from benchmarks.cross_binding import qualify_draws_published as draws

    cells = []
    for spec in draws.all_cases():
        (x, ref), rm = elapsed(spec.recorded)
        actual, nm = elapsed(spec.native, x, ref["records"])
        outputs = {
            arm: {
                k: np.asarray(values[k], float).reshape(-1).tolist()
                for k in ref["result"]
            }
            for arm, values in (("reference", ref["result"]), ("native", actual))
        }
        cells.append(
            dict(
                id=spec.id,
                method=spec.method,
                reference=spec.reference,
                reference_id=spec.reference_id,
                data=dict(seed=spec.data_seed, shape=list(spec.shape)),
                parameters=spec.params,
                uses_draws=True,
                status="measured",
                reference_versions=ref.get("versions", {}),
                outputs=outputs,
                timing=dict(native_ms=[nm], reference_ms=[rm]),
                checks={
                    k: draws.numeric_check(v, actual[k])
                    for k, v in ref["result"].items()
                },
            )
        )
        cells[-1]["status"] = (
            "pass"
            if all(c["within_tolerance"] for c in cells[-1]["checks"].values())
            else "fail"
        )
    artifact = dict(
        time_repeats=1,
        cells=cells,
        source_revision=args.revision,
        native_version=n4m.version(),
        host=HOST,
        tolerance=dict(atol=1e-12, rtol=1e-10),
    )
    cases = [
        projector.case(k, v, artifact) for k, v in projector.scopes(artifact).items()
    ]
    for row in cases:
        for run in row["runs"]["cli"]:
            if (
                run["implementation"]
                == "nirs4all.operators.augmentation.spectral.GaussianAdditiveNoise"
            ):
                run["version"] = run["versions"]["nirs4all"]
    return document(cases)


def selector_cases(args):
    """Clock the actual reference and matched native fit, never an independent RNG run."""
    from dataclasses import replace
    from unittest.mock import patch

    import realistic
    from measure import elapsed

    from benchmarks.cross_binding import qualify_selector_published as lane

    run_case = lane.run_case
    native_fit = lane.native_fit

    def paired(spec):
        clocks = {}

        def timed(arm, fn):
            def call(*a, **kw):
                result, ms = elapsed(fn, *a, **kw)
                clocks[arm] = [ms]
                return result

            return call

        with (
            patch.object(lane, "TIME_REPEATS", 0),
            patch.object(lane, "native_fit", timed("native_ms", native_fit)),
        ):
            cell = run_case(replace(spec, runner=timed("reference_ms", spec.runner)))
        cell["timing"] = dict(repeats=1, **clocks)
        return cell

    if args.label == "selectors-deterministic":
        import n4m
        from measure import HOST, document

        from benchmarks.cross_binding import selector_published_campaign as projector

        plan = lane.planned_cases(True, set())
        cells = [
            paired(spec)
            for spec in plan
            if not getattr(args, "timing_cases", None)
            or (spec.method, spec.id) in args.timing_cases
        ]
        artifact = dict(
            time_repeats=1,
            cells=cells,
            source_revision=args.revision,
            native_version=n4m.version(),
            host=HOST,
            tolerance=dict(atol=1e-12, rtol=1e-10),
        )
        return document(
            [
                projector.case(k, v, artifact)
                for k, v in projector.scopes(artifact).items()
            ]
        )

    with patch.object(lane, "run_case", paired):
        return realistic.selectors(args)


def run(label, revision, out, samples, selection=None):
    profile = "analysis-all" if label == "current-mixed" else "dev-release"
    os.environ.update(runtime(profile))
    import lanes
    import realistic

    args = SimpleNamespace(
        label=label.removeprefix("reflectance-"),
        revision=revision,
        out=out,
        profile=[profile, "analysis-fanova"]
        if label == "archived-diagnostics"
        else [profile],
        samples=1,
        archive=ARCHIVE,
        operation=label.removeprefix("archived-"),
        jobs=4,
        extra=["--secondary"] if label == "vsn-mba" else [],
    )
    if selection:
        args.timing_cases = {tuple(k) for k in json.loads(selection.read_text())[label]}
    if label == "draws-published":
        fn = draw_cases
    elif label in {"reflectance-selectors", "selectors-deterministic"}:
        fn = selector_cases
    elif label.startswith("reflectance-"):
        fn = realistic.supplemental_profiles
    elif label.startswith("archived-"):
        fn = lanes.archive
    elif label.startswith("s16-"):
        fn = lanes.s16_r if label == "s16-r" else lanes.s16_auswahl
    else:
        fn = lanes.special
    with out.open("w") as stream:
        for index in range(samples + 1):
            result = fn(args)
            print(
                label,
                index,
                len(result["cases"]),
                str(result["gaps"])[:450],
                flush=True,
            )
            for row in result["cases"]:
                runs = [
                    {
                        **{
                            k: v
                            for k, v in run.items()
                            if k
                            in (
                                "id",
                                "role",
                                "implementation",
                                "language",
                                "version",
                                "elapsed_ms",
                                "timing_scope",
                                "transport",
                            )
                        },
                        "sha256": sha256(
                            json.dumps(run["output"], sort_keys=True).encode()
                        ).hexdigest(),
                    }
                    for run in row["runs"]["cli"]
                    if run["role"] in ("native", "reference")
                ]
                print(
                    json.dumps(
                        dict(
                            trial=index,
                            method=row["method"],
                            scenario=row["scenario"],
                            fixture_sha256=row["fixture_sha256"],
                            revision=revision,
                            library=next(
                                (
                                    r["native_library_sha256"]
                                    for r in row["runs"]["cli"]
                                    if r["role"] == "native"
                                    and "native_library_sha256" in r
                                ),
                                os.environ["N4M_EXPECTED_LIBRARY_SHA256"],
                            ),
                            runs=runs,
                        )
                    ),
                    file=stream,
                )
            stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("revision")
    p.add_argument("out", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--samples", type=int, default=5)
    run(**vars(p.parse_args()))
