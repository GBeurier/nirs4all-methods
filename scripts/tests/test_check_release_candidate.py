"""Exercise exact-candidate checks when main repeats a qualified RC run."""

import pytest

from scripts import check_release_candidate


@pytest.mark.parametrize(
    ("status", "conclusion", "job_conclusions", "passes"),
    [
        ("in_progress", None, (), True),
        ("completed", "cancelled", ("success", "skipped", "cancelled"), True),
        ("completed", "cancelled", ("success", "failure", "cancelled"), False),
        ("completed", "cancelled", ("timed_out",), False),
        ("completed", "failure", ("failure",), False),
    ],
)
def test_main_repeat_of_successful_rc(monkeypatch, status, conclusion, job_conclusions, passes):
    sha = "1" * 40
    repo = "owner/methods"
    monkeypatch.setattr(check_release_candidate, "REQUIRED_CHECKS", {"ci.yml": ("build",)})
    runs = [
        {"id": 2, "head_sha": sha, "head_branch": "main", "status": status,
         "conclusion": conclusion, "html_url": "https://example.com/run/2"},
        {"id": 1, "head_sha": sha, "head_branch": "rc/release", "status": "completed",
         "conclusion": "success", "html_url": "https://example.com/run/1"},
    ]

    def api(path):
        if "/workflows/" in path:
            return {"workflow_runs": runs}
        if "/runs/1/" in path:
            return {"jobs": [{"name": "build", "conclusion": "success"}]}
        if "/runs/2/" in path:
            return {"jobs": [{"name": f"job-{index}", "conclusion": job}
                             for index, job in enumerate(job_conclusions)]}
        raise AssertionError(path)

    assert (check_release_candidate.failures_for(repo, sha, api) == []) is passes
