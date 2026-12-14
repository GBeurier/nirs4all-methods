"""Preserve individual phase 1 clock measurements from the paired timing tool."""

from functools import wraps

from benchmarks.cross_binding import remeasure_cli_pairs as timing


def with_clock_samples(pair):
    """Attach the clock samples after the existing operand digest checks."""

    @wraps(pair)
    def measured(scope, observations, *, warmups=1, **options):
        record = pair(scope, observations, warmups=warmups, **options)
        record["clock_samples"] = {
            arm: {
                "warmup_ms": [elapsed for _, elapsed in trials[:warmups]],
                "samples_ms": [elapsed for _, elapsed in trials[warmups:]],
            }
            for arm, trials in observations.items()
        }
        return record

    return measured


if __name__ == "__main__":
    timing.timing_pair = with_clock_samples(timing.timing_pair)
    timing.main()
