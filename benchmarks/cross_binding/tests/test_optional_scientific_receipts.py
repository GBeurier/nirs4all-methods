"""Optional scientific evidence is tied to executed nodes and frozen inputs."""

from __future__ import annotations

import pytest

from benchmarks.cross_binding import qualify_dedicated_bindings as dedicated
from benchmarks.cross_binding.qualify_binding_roles import artifact


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("passing", None),
        ("skipped", "Missing enabled execution"),
        ("wrong_command", "Missing enabled execution"),
        ("wrong_fixture", "fixture bytes differ"),
    ],
)
def test_enabled_profiles_require_executed_reference_tests(tmp_path, case, error):
    method = "model_selection.mixed_effects"
    enabled = [dedicated.OPTIONAL_BACKENDS[method]]
    profiles = dedicated.optional_scientific_profiles(enabled)
    profile = profiles[method][0]
    fixture = profile["fixtures"][0]
    test_node = profile["test"].replace(":", "::", 1)
    result = "SKIPPED" if case == "skipped" else "PASSED"
    log = tmp_path / "execution.log"
    log.write_text(f"{test_node}[crossed_ml] {result} [100%]\n", encoding="utf-8")
    oracle = dedicated.ROOT / fixture
    if case == "wrong_fixture":
        oracle = tmp_path / "altered-reference.json"
        oracle.write_bytes(b"[]\n")
    data = {
        "scientific_profiles": profiles,
        "scientific_fixtures": {fixture: artifact(tmp_path, oracle)},
        "receipts": {
            f"python_{method}": {
                "command": [
                    "python",
                    "-m",
                    "pytest",
                    "-vv",
                    "test_other.py" if case == "wrong_command" else test_node,
                ],
                "log": artifact(tmp_path, log),
            },
        },
    }
    if error is None:
        dedicated.verify_optional_scientific_profiles(tmp_path, data, enabled)
    else:
        with pytest.raises(ValueError, match=error):
            dedicated.verify_optional_scientific_profiles(tmp_path, data, enabled)
