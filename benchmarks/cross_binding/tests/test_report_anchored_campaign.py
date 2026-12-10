"""The catalog can only receive verifiable comparisons against portable C++."""

import pytest

from benchmarks.cross_binding.report_anchored_campaign import project_scope


def case():
    runs = {}
    for mode in ("cli", "sdk"):
        runs[mode] = [
            {
                "id": f"{mode}-{role}",
                "role": role,
                "implementation": role,
                "mode": mode,
                "language": "C++" if role == "native" else "Python",
                "elapsed_ms": 1,
                "timing_scope": "fit and predict",
                "output": [1.0],
                "sdk_execution": {
                    "entry_point": "nirs4all.run",
                    "recipe_format": "json",
                    "recipe_sha256": "a" * 64,
                },
            }
            for role in ("native", "reference", "binding", "third_party")
        ]
    return {
        "method": "example",
        "scenario": "tall",
        "fixture_sha256": "b" * 64,
        "revision": "c" * 40,
        "host": {"cpu_model": "test"},
        "gaps": [],
        "runs": runs,
        "comparisons": [
            {
                "mode": mode,
                "left": f"{mode}-{left}",
                "right": f"{mode}-{right}",
                "status": "pass",
                "delta": 0,
                "atol": 1e-12,
            }
            for mode in runs
            for left, right in (
                ("native", "reference"),
                ("binding", "native"),
                ("third_party", "native"),
            )
        ],
    }


def test_keeps_only_public_attestation_for_same_mode_cpp_comparisons():
    result = project_scope(case())
    assert len(result["comparisons"]) == 6
    assert all(
        "output" not in row and len(row["output_sha256"]) == 64
        for row in result["runs"]
    )
    assert (
        next(row for row in result["runs"] if row["id"] == "sdk-native")["entry_point"]
        == "nirs4all.run"
    )


@pytest.mark.parametrize("operand", ["cli-reference", "sdk-native"])
def test_binding_cannot_compare_to_a_reference_or_another_mode(operand):
    fixture = case()
    edge = next(row for row in fixture["comparisons"] if row["left"] == "cli-binding")
    edge["right"] = operand
    with pytest.raises(ValueError, match="Invalid operands for native parity"):
        project_scope(fixture)
