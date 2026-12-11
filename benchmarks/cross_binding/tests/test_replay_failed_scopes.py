# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
from benchmarks.cross_binding.replay_failed_scopes import operand


def test_replay_maps_r_runs_by_archived_identity():
    executions = {
        "cli": {
            "outputs_by_id": {
                "cli-cpp-dev-release": "cpp",
                "cli-methods-dev-release": "r",
            }
        },
        "sdk": {"not_executed": "R driver (sdk): failed"},
    }
    cpp = {"id": "cli-cpp-dev-release", "mode": "cli", "role": "native"}
    binding = {"id": "cli-methods-dev-release", "mode": "cli", "role": "binding"}
    missing = {"id": "sdk-cpp-dev-release", "mode": "sdk", "role": "native"}
    assert operand(cpp, executions) == "cpp"
    assert operand(binding, executions) == "r"
    assert operand(missing, executions) is None
