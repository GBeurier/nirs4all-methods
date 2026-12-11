# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Pair warm augmentation operations on the same archived calibration batch."""

import json
import math
import os
import platform
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from select import select
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from n4m import roles
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.augmentation_spline_reference import PACKAGES
from benchmarks.cross_binding.paired_operator_timing import (
    AUGMENTATION_PROTOCOL,
    ORDER,
    WARMUPS,
    paired_trials,
    repeated_call,
)
from benchmarks.cross_binding.qualification_fixture_inventory import store
from benchmarks.cross_binding.run_augmentation_qualification import (
    SPLINE_SMOOTHING,
    SharedReference,
    augmentation_estimator,
    augmentation_output,
    shared_witnesses,
    starter_witnesses,
)
from benchmarks.cross_binding.run_mixup_qualification import (
    independent_mix,
    mixture_witnesses,
)
from benchmarks.cross_binding.run_standalone_originals import mat, matrix_of
from benchmarks.cross_binding.sdk_mixture_route import lineage_output

BOUNDARY = (
    "One seeded augmentation of prepared calibration inputs. "
    "Includes the generated arrays and excludes transport, result extraction and parity checks."
)


def frozen_fixtures(scopes):
    """Reconstruct only fixtures whose exact stored dataset digest is reproduced."""
    expected = {(method, scenario): digest for method, scenario, digest in scopes}
    methods = sorted({method for method, _ in expected})
    spectra = (
        (w.method, w.scenario, w.inputs, w.alternatives)
        for w in (*starter_witnesses(methods), *shared_witnesses(methods))
    )
    with TemporaryDirectory(prefix="n4m-augmentation-fixtures-") as directory:
        root = Path(directory)
        for folder in ("datasets", "recipes"):
            (root / folder).mkdir()
        for operation, witnesses in (
            ("augmentation", spectra),
            ("mixture", mixture_witnesses()),
        ):
            for method, scenario, inputs, alternatives in witnesses:
                if (method, scenario) not in expected:
                    continue
                digest = expected[method, scenario]
                # The earlier starter archives used compact Python JSON and the
                # later collectors used the pretty-printed archive format.
                serializations = (
                    json.dumps(inputs),
                    json.dumps(inputs, indent=2) + "\n",
                )
                [data] = [
                    raw.encode()
                    for raw in serializations
                    if sha256(raw.encode()).hexdigest() == digest
                ]
                dataset = store(root, "datasets", data)
                routes = [
                    {
                        "route": "methods"
                        if item["role"] == "binding"
                        else "reference",
                        "dataset": dataset,
                        "recipe": store(
                            root, "recipes", json.dumps(item["recipe"]).encode()
                        ),
                    }
                    for item in alternatives
                ]
                yield (
                    (method, scenario, digest),
                    (
                        root,
                        {
                            "method": method,
                            "scenario": scenario,
                            "operation": operation,
                            "routes": routes,
                            "shared_primary_fixture": True,
                        },
                    ),
                )


@contextmanager
def worker(command):
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    ) as process:

        def receive():
            if not select([process.stdout], [], [], 60)[0]:
                raise TimeoutError(
                    f"{Path(command[0]).name} did not return a timing observation"
                )
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"{Path(command[0]).name} stopped before returning a timing observation"
                )
            return json.loads(line)

        def request(encoded):
            process.stdin.write(encoded + "\n")
            process.stdin.flush()
            return receive()

        try:
            yield receive()["identity"], request
            process.stdin.close()
            if process.wait(timeout=10):
                raise RuntimeError(f"{Path(command[0]).name} did not finish cleanly")
        finally:
            if process.poll() is None:
                process.kill()


@contextmanager
def pinned_cpu():
    available = os.sched_getaffinity(0)
    cpu = min(available)
    os.sched_setaffinity(0, {cpu})
    try:
        yield cpu
    finally:
        os.sched_setaffinity(0, available)


def measure_cli(args, case, inputs, recipes):
    """Execute a native C ABI operation and its independent equation once per arm and trial."""
    method, scenario = case["method"], case["scenario"]
    fit = inputs["fit"]
    x = np.asarray(fit["x"], dtype=fit["x_dtype"]).astype(np.float64)
    y = np.asarray(fit["y"], dtype=np.float32).astype(np.float64).reshape(-1, 1)
    nodes = {arm: recipe["pipeline"][1] for arm, recipe in recipes.items()}
    mixture = case["operation"] == "mixture"
    parameters = dict(nodes["methods"]["params"])
    if mixture:
        reference_parameters = nodes["reference"]["params"]
        if {
            key: value for key, value in parameters.items() if key != "return_lineage"
        } != reference_parameters:
            raise ValueError(
                "Mixture timing requires identical draws and neighborhood settings"
            )
        parameters["return_lineage"] = True
        reference = partial(independent_mix, x, y, reference_parameters)
        capture = partial(lineage_output, scenario, inputs)
    else:
        if parameters != nodes["reference"]["params"]:
            raise ValueError("Augmentation timing requires identical method settings")
        reference = augmentation_estimator(scenario, inputs, recipes["reference"])
        reference = (
            reference.prepare(x, axis=fit["axis"])
            if isinstance(reference, SharedReference)
            else partial(reference.compute, x)
        )
        capture = partial(augmentation_output, inputs)

    operands = {"X": mat(x)}
    if mixture:
        operands["Y"] = mat(y)
    elif roles.method_class(method).input_requirements()["axis"] != "none":
        operands["axis"] = fit["axis"]
    request = {
        "id": scenario,
        "op": "procedure",
        "method_id": method,
        "params": parameters,
        "inputs": operands,
        "operator_clock": True,
    }
    executable = args.probe.with_name("n4m_standalone_role_runner").resolve(strict=True)
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=1))
        cpu = stack.enter_context(pinned_cpu())
        identity, native_request = stack.enter_context(
            worker([str(executable), "--single-thread"])
        )
        if (
            Path(identity["library_path"]).resolve(),
            identity["git_revision"],
            identity["version"],
        ) != (
            args.library.resolve(),
            args.revision,
            args.version,
        ):
            raise ValueError(
                f"{method}: the timing worker loaded a different native build"
            )
        if method == SPLINE_SMOOTHING:
            interpreter = os.environ.get("N4M_SCIPY_FITPACK_PYTHON", sys.executable)
            module = "benchmarks.cross_binding.augmentation_spline_reference"
            reference_runtime, reference_request = stack.enter_context(
                worker([interpreter, "-m", module])
            )
            if any(
                reference_runtime[name] != required
                for name, required in PACKAGES.items()
            ):
                raise ValueError(
                    "The spline reference does not use the qualified FITPACK build"
                )
        else:
            reference_runtime = {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            }

        def output(values):
            return (
                capture(*values, "Declared calibration axis")
                if mixture
                else capture(values)
            )

        def native_call():
            result = native_request(encoded)
            if (
                result["id"] != scenario
                or result["status"] != "ok"
                or result["symbols"][0] != "n4m_procedure_run"
            ):
                raise ValueError(f"{method}: the native procedure failed: {result}")
            entries = result["outputs"]["result"]
            values = matrix_of(entries["X"]["value"])
            if mixture:
                values = (
                    values,
                    matrix_of(entries["Y"]["value"]),
                    np.asarray(entries["partner_indices"]["value"], dtype=np.int64),
                    matrix_of(entries["primary_weights"]["value"]),
                )
            if result["operator_calls"] != repeats:
                raise ValueError(
                    f"{method}: the native worker clocked another number of calls"
                )
            return output(values), result["operator_ms"] / repeats

        def reference_call():
            if method == SPLINE_SMOOTHING:
                measured = reference_request(spline_input)
                return output(measured["values"]), measured["operator_ms"]
            values, elapsed_ms = repeated_call(reference, repeats)
            return output(values), elapsed_ms

        repeats = 1
        encoded = json.dumps(request, allow_nan=False)
        spline_input = (
            json.dumps({"x": x.tolist(), "repetitions": 1}, allow_nan=False)
            if method == SPLINE_SMOOTHING
            else None
        )
        operations = {"native": native_call, "reference": reference_call}
        pilot = paired_trials(operations, 3)
        # Use the same call count on both arms. Bound the slower arm's block
        # duration while batching very short operations.
        fastest, slowest = sorted(
            median(ms for _, ms in runs[WARMUPS:]) for runs in pilot.values()
        )
        repeats = max(1, min(256, math.ceil(2 / fastest), math.floor(25 / slowest)))
        encoded = json.dumps(
            {**request, "operator_repetitions": repeats}, allow_nan=False
        )
        if method == SPLINE_SMOOTHING:
            spline_input = json.dumps(
                {"x": x.tolist(), "repetitions": repeats}, allow_nan=False
            )
        trials = paired_trials(operations, args.samples)

    with executable.open("rb") as stream:
        executable_digest = file_digest(stream, "sha256").hexdigest()
    return trials, {
        "protocol": AUGMENTATION_PROTOCOL,
        "order": ORDER,
        "calls_per_sample": repeats,
        "cpu_affinity": [cpu],
        "clock_samples": {
            arm: {
                "warmup_ms": [ms for _, ms in runs[:WARMUPS]],
                "samples_ms": [ms for _, ms in runs[WARMUPS:]],
            }
            for arm, runs in trials.items()
        },
        "native_threads": 1,
        "native_executable_sha256": executable_digest,
        "native_version": identity["version"],
        "native_call": "n4m_procedure_run",
        "reference_call": nodes["reference"]["operator"],
        "reference_runtime": reference_runtime,
    }
