import json
from zipfile import ZipFile

import pytest

from comparison_archive_timings import project_archive_timings


@pytest.mark.parametrize(("dataset", "scope", "host", "comparable"), [
    ("same", "fit and report", "host-a", True),
    ("different", "fit and report", "host-a", False),
    ("same", "fit only", "host-a", False),
    ("same", None, "host-a", False),
    ("same", "fit and report", "host-b", False),
    ("same", "fit and report", None, False),
])
def test_archive_clocks_use_the_cpp_run_and_keep_unpaired_elapsed_times(tmp_path, dataset, scope, host, comparable):
    def archive(filename, role, elapsed, timing_scope, inputs="same", timing_host="host-a"):
        run = {
            "method": "test.method", "mode": "in-n4a", "role": role,
            "runtime": {"elapsed_ms": elapsed, "timing_scope": timing_scope, "timing_host": timing_host},
        }
        with ZipFile(tmp_path / filename, "w") as data:
            data.writestr("run.json", json.dumps(run))
            data.writestr("dataset.json", json.dumps({"input": inputs}))

    archive("binding.n4a", "binding", 3, None)
    archive("cpp.n4a", "methods", 10, "fit and report")
    archive("ref.n4a", "reference", 20, scope, dataset, host)

    binding = {"language": "Python"}
    reference = {"language": "Python"}
    cpp = {"language": "C++", "executionRoute": "native_c_abi"}
    scenario = {
        "id": "case", "canonicalReferenceOperand": "reference",
        "native": binding, "reference": reference, "variants": [cpp],
    }
    method = {"id": "test.method", "pipelineScenarios": [scenario]}
    case = {
        "id": "case", "native": "binding.n4a", "reference": "ref.n4a",
        "cppNative": {"archive": "cpp.n4a"}, "variantArchives": [{"path": "cpp.n4a"}],
    }
    project_archive_timings(tmp_path, {method["id"]: {"cases": [case]}}, [method])

    assert [row["milliseconds"] for row in (binding, cpp, reference)] == [3, 10, 20]
    assert all(row["timingSource"] == "archive" for row in (binding, cpp, reference))
    assert binding["timingComparable"] is False
    assert cpp["timingComparable"] is reference["timingComparable"] is comparable
