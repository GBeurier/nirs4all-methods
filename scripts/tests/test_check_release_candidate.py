"""Verify that release checks keep their exact-commit verdict across branch pushes."""

import pytest

from scripts import check_release_candidate


@pytest.mark.parametrize(
    ("runs", "failure"),
    [
        ([(1, "completed", "success"), (2, "in_progress", None)], None),
        ([(1, "completed", "success"), (2, "completed", "failure")], "failure"),
        ([(2, "in_progress", None)], "in_progress"),
    ],
)
def test_latest_completed_run_supplies_release_verdict(monkeypatch, runs, failure):
    revision = "a" * 40
    requested_jobs = []
    monkeypatch.setattr(check_release_candidate, "REQUIRED_CHECKS", {"verify.yml": ("verify",)})

    def api(path):
        if "/workflows/" in path:
            return {"workflow_runs": [
                {
                    "id": run_id,
                    "head_sha": revision,
                    "head_branch": "rc/release" if run_id == 1 else "main",
                    "status": status,
                    "conclusion": conclusion,
                    "html_url": f"https://example.invalid/{run_id}",
                }
                for run_id, status, conclusion in runs
            ]}
        requested_jobs.append(path)
        return {"jobs": [{"name": "verify", "conclusion": "success"}]}

    issues = check_release_candidate.failures_for("owner/methods", revision, api)

    if failure:
        assert issues == [f"verify.yml: {failure} (https://example.invalid/2)"]
        assert not requested_jobs
    else:
        assert not issues
        assert requested_jobs == ["repos/owner/methods/actions/runs/1/jobs?filter=latest&per_page=100"]
