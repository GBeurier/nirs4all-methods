# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Collected timing samples and their publication checks."""

import math
import re
from contextlib import contextmanager
from copy import deepcopy
from statistics import median
from time import perf_counter_ns

AUGMENTATION_PROTOCOL = "augmentation-calibration-operation-v2"
AUGMENTATION_SDK_SCHEMA = "nirs4all-methods.augmentation-sdk-timings.v1"
ORDER = "native-first then reference-first, alternating"
WARMUPS = 3
# The node boundary of a public SDK run: the binding or reference call, or the C ABI call.
SDK_NODE_TIMING = "Operator node calls inside the public nirs4all JSON recipe"
CPP_IN_PROCESS = "clocked inside the C++ process"


def repeated_call(operation, repetitions):
    """Keep the original call boundary while averaging a block of seeded calls."""
    duration = 0
    result = None
    for _ in range(repetitions):
        started = perf_counter_ns()
        observed = operation()
        duration += perf_counter_ns() - started
        result = observed
    return result, duration / 1e6 / repetitions


@contextmanager
def sdk_node_clock(method, operation, scenario, inputs, recipe):
    """Clock the tested node's own compute calls inside one public SDK run.

    Yields a list that receives the node milliseconds after the block. It stays
    empty when the arm has no separable node call, so the caller keeps the
    pipeline clock under the pipeline scope.
    """
    from benchmarks.cross_binding.profile_sdk_operator_timing import (
        Clock,
        Unsupported,
        instrumented,
        resolve,
    )

    measured = []
    try:
        _, spec = resolve(method, operation, scenario, inputs, deepcopy(recipe))
    except (Unsupported, KeyError, AttributeError, ImportError):
        spec = None
    if spec is None:
        yield measured
        return
    clock = Clock()
    with instrumented(clock, spec):
        yield measured
    node = sum(clock.total(label) for label in clock.calls if label.startswith("operator."))
    if node > 0 and not clock.spawned and not clock.precomputed:
        measured.append(node)


def timing_reference(route, public_route, output_sha256, public_ms):
    """Declare a faster timing baseline that reproduces the archived reference output bytes.

    The pairing already requires the baseline output to equal the archived
    reference digest, so both error bounds are zero.
    """
    if not (math.isfinite(public_ms) and public_ms > 0):
        raise ValueError("The archived public reference call has no positive clock")
    return {
        "route": route,
        "callable": route,
        "metric": "Output SHA-256 equality with the archived reference",
        "max_abs_error": 0.0,
        "max_relative_error": 0.0,
        "tolerance": 0.0,
        "output_sha256": output_sha256,
        "public_call_ms": public_ms,
        "public_call_route": public_route,
    }


def paired_trials(operations, samples, *, warmups=WARMUPS):
    """Alternate the leading arm and retain warm-ups and timed observations."""
    arms = tuple(operations)
    if len(arms) != 2 or samples < 3 or warmups < 1:
        raise ValueError(
            "A timing comparison requires two arms, warm-ups and at least three samples"
        )
    trials = {arm: [] for arm in arms}
    for trial in range(warmups + samples):
        order = arms[::-1] if trial % 2 else arms
        for arm in order:
            output, elapsed_ms = operations[arm]()
            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                raise ValueError(
                    f"{arm}: the operator did not return a positive finite duration"
                )
            trials[arm].append((output, elapsed_ms))
    return trials


def sample_spread(pair, arms, *, warmups=WARMUPS):
    """Require each published median to be derived from its recorded observations."""
    records = pair["clock_samples"]
    if set(records) != set(arms):
        raise ValueError("The timing receipt does not contain both clocks")
    spread = {}
    for arm in arms:
        record = records[arm]
        warm, samples = record["warmup_ms"], record["samples_ms"]
        if (
            len(warm) != warmups
            or len(samples) != pair["samples"]
            or not all(
                math.isfinite(value) and value > 0 for value in (*warm, *samples)
            )
        ):
            raise ValueError(f"{arm}: invalid clock observations")
        center = median(samples)
        if pair[f"{arm}_ms"] != center:
            raise ValueError(
                f"{arm}: the reported median disagrees with the clock observations"
            )
        spread[arm] = median(abs(value - center) for value in samples)
    return spread


def augmentation_cli_spread(pair):
    """Validate the matched standalone augmentation protocol before displaying a ratio."""
    if (
        pair.get("protocol") != AUGMENTATION_PROTOCOL
        or pair.get("order") != ORDER
        or not isinstance(pair.get("calls_per_sample"), int)
        or pair["calls_per_sample"] < 1
        or len(pair.get("cpu_affinity", ())) != 1
        or pair.get("native_threads") != 1
        or pair.get("native_call") != "n4m_procedure_run"
        or not pair.get("native_version")
        or not pair.get("reference_call")
        or not pair.get("reference_runtime")
        or not all(
            re.fullmatch(r"[a-f0-9]{64}", pair.get(field, ""))
            for field in ("native_executable_sha256", "native_library_sha256")
        )
        or not re.fullmatch(r"[a-f0-9]{40}", pair.get("native_revision", ""))
    ):
        raise ValueError(
            "The augmentation pair has no verified matched operation protocol"
        )
    return sample_spread(pair, ("native", "reference"))
