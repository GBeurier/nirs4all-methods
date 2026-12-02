"""Release preflight checks against recorded GitHub response shapes."""

from __future__ import annotations

import unittest
from urllib.parse import urlparse

from scripts.check_release_candidate import REQUIRED_CHECKS, failures_for

SHA = "1" * 40


class ReleasePreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = {
            workflow: [
                {
                    "id": index,
                    "head_sha": SHA,
                    "head_branch": "rc/unit-test",
                    "status": "completed",
                    "conclusion": "success",
                    "html_url": f"https://example.invalid/runs/{index}",
                }
            ]
            for index, workflow in enumerate(REQUIRED_CHECKS)
        }
        self.jobs = {
            index: [{"name": job, "conclusion": "success"} for job in required]
            for index, required in enumerate(REQUIRED_CHECKS.values())
        }

    def api(self, path: str) -> dict:
        parts = urlparse(path).path.split("/")
        if parts[-1] == "runs":
            return {"workflow_runs": self.runs[parts[-2]]}
        return {"jobs": self.jobs[int(parts[-2])]}

    def test_exact_sha_with_all_checks(self) -> None:
        self.assertEqual(failures_for("test/repo", SHA, self.api), [])

    def test_missing_sha_and_failed_or_skipped_required_job(self) -> None:
        self.runs["catalog-validate.yml"][0]["head_sha"] = "2" * 40
        self.jobs[1] = [
            {"name": "harness-and-python-smoke", "conclusion": "success"},
            {"name": "js-wasm", "conclusion": "skipped"},
            {"name": "octave-mex", "conclusion": "failure"},
        ]
        failures = failures_for("test/repo", SHA, self.api)
        self.assertEqual(len(failures), 4)
        self.assertIn("catalog-validate.yml: missing push run", failures[0])
        self.assertIn("js-wasm: skipped", failures[1])
        self.assertIn("octave-mex: failure", failures[2])
        self.assertIn("r-binding: missing", failures[3])

    def test_newest_run_overrides_older_success(self) -> None:
        previous = self.runs["catalog-validate.yml"][0]
        self.runs["catalog-validate.yml"].append(
            {**previous, "id": 999, "status": "in_progress", "conclusion": None}
        )
        self.assertEqual(
            failures_for("test/repo", SHA, self.api),
            ["catalog-validate.yml: in_progress (https://example.invalid/runs/0)"],
        )


if __name__ == "__main__":
    unittest.main()
