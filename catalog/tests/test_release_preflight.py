"""Release preflight checks against recorded GitHub response shapes."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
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

    def test_main_fast_forward_uses_completed_exact_rc_run_while_pending(self) -> None:
        previous = self.runs["catalog-validate.yml"][0]
        main = {
            **previous,
            "id": 999,
            "head_branch": "main",
            "html_url": "https://example.invalid/runs/999",
            "status": "in_progress",
            "conclusion": None,
        }
        self.runs["catalog-validate.yml"].append(main)
        self.assertEqual(failures_for("test/repo", SHA, self.api), [])

        main.update(status="completed", conclusion="failure")
        self.assertEqual(
            failures_for("test/repo", SHA, self.api),
            ["catalog-validate.yml: failure (https://example.invalid/runs/999)"],
        )

        main.update(status="in_progress", conclusion=None)
        previous.update(conclusion="failure")
        self.assertEqual(
            failures_for("test/repo", SHA, self.api),
            ["catalog-validate.yml: failure (https://example.invalid/runs/0)"],
        )

    def test_release_requires_qualification_after_the_diagnostic_sweep(self) -> None:
        run = self.runs["nightly-parity.yml"][0]
        self.jobs[run["id"]][1]["conclusion"] = "failure"
        self.assertEqual(
            failures_for("test/repo", SHA, self.api),
            ["nightly-parity.yml / release-evidence-check: failure"],
        )

    def test_manual_runs_on_stable_tags_cannot_upload_release_assets(self) -> None:
        workflows = Path(__file__).resolve().parents[2] / ".github" / "workflows"
        tag_guard = (
            "github.event_name == 'push' "
            "&& startsWith(github.ref, 'refs/tags/v') "
            "&& !contains(github.ref_name, '-')"
        )
        proof = "needs.release-preflight.outputs.sha != ''"
        for name in ("source", "matlab"):
            with self.subTest(publisher=name):
                workflow = (workflows / f"release-{name}.yml").read_text(
                    encoding="utf-8"
                )
                guard = re.search(
                    r"(?m)^[ ]{8}if: \|\n((?:[ ]{10}[^\n]*\n)+)"
                    r"[ ]{8}uses: softprops/action-gh-release",
                    workflow,
                )
                self.assertIsNotNone(guard)
                self.assertEqual(
                    " ".join(guard[1].split()),
                    tag_guard.replace(" && startsWith", f" && {proof} && startsWith"),
                )

        workflow = (workflows / "release-r.yml").read_text(encoding="utf-8")
        guard = re.search(
            r"(?m)^  publish-release-asset:\n(?:[ ]{4}[^\n]*\n)+?"
            r"[ ]{4}if: \|\n((?:[ ]{6}[^\n]*\n)+)",
            workflow,
        )
        self.assertIsNotNone(guard)
        self.assertEqual(
            " ".join(guard[1].split()),
            f"{proof} && (({tag_guard}) || "
            "(github.event_name == 'workflow_dispatch' "
            "&& inputs.publish_release_asset))",
        )


class CatalogQualificationTest(unittest.TestCase):
    def test_strict_report_requires_catalog_qualification_and_preserves_partial_data(
        self,
    ) -> None:
        script = (
            Path(__file__).resolve().parents[1] / "scripts/report_profile_execution.py"
        )
        method = "example.model"
        witness = {
            "catalog_id": method,
            "operation": "fit_predict",
            "method": "example",
            "canonical_reference": "donor",
            "operands": {"donor": {"output": {"sha256": "2" * 64}, "status": "measured"}},
            "scenario": {"id": "example/registry"},
            "status": "pass",
        }
        crosswalk = {
            "methods": {
                method: {
                    "family": "examples",
                    "evidence": {
                        "kind": "registry",
                        "registry_ids": ["example"],
                        "profiles": [],
                        "remaining": [],
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "crosswalk.json"
            inputs.write_text(json.dumps(crosswalk), encoding="utf-8")
            gate_path = root / "coverage-v1.json"
            gate = {
                "release_sha": SHA,
                "qualified_methods": [method],
                "registry_checks": {},
            }
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            output = root / "catalog-execution-v1.json"
            command = [
                sys.executable,
                str(script),
                "--crosswalk",
                str(inputs),
                "--evidence-dir",
                directory,
                "--revision",
                SHA,
                "--output",
                str(output),
            ]
            receipt = {"release_sha": SHA, "source_dirty": False, "cells": []}
            for name in (
                "predict-evidence-v1.json",
                "family-evidence-v1.json",
                "registry-evidence-v1.json",
                "compute-variants-evidence-v1.json",
            ):
                (root / name).write_text(json.dumps(receipt), encoding="utf-8")

            diagnostic = subprocess.run(command, capture_output=True, check=False)
            self.assertEqual(diagnostic.returncode, 0, diagnostic.stderr)
            partial = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(partial["status"], "incomplete")
            row = partial["methods"][method]
            self.assertTrue(row["release_gate_accepted_method"])
            self.assertEqual(row["validation"]["status"], "pending")

            output.unlink()
            strict = subprocess.run(
                [*command, "--strict"], capture_output=True, check=False
            )
            self.assertEqual(strict.returncode, 1, strict.stderr)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), partial)

            receipt["cells"] = [witness]
            registry = root / "registry-evidence-v1.json"
            registry.write_text(json.dumps(receipt), encoding="utf-8")
            gate["registry_checks"][registry.name] = {
                "sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
                "status": "checked",
                "direct_reference_scenario_ids": [witness["scenario"]["id"]],
            }
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            strict = subprocess.run(
                [*command, "--strict"], capture_output=True, check=False
            )
            self.assertEqual(strict.returncode, 1, strict.stderr)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["status"], "incomplete"
            )

            synthetic = root / "synthetic-registry-evidence-v1.json"
            synth_cell = {
                **witness,
                "scenario": {"id": "example/synthetic-registry/tall-normal"},
            }
            synth_receipt = {**receipt, "status": "complete", "cells": [synth_cell]}
            synthetic.write_text(json.dumps(synth_receipt), encoding="utf-8")
            gate["registry_checks"][synthetic.name] = {
                "sha256": hashlib.sha256(synthetic.read_bytes()).hexdigest(),
                "status": "checked",
                "expected_cell_count": 1,
                "observed_cell_count": 1,
            }
            binding_receipt = {
                "source_revision": SHA,
                "native": {"revision": SHA},
                "source_status": [],
                "cells": [{"method_id": method, "route": "python", "status": "pass"}],
            }
            dedicated = root / "dedicated" / "binding-dedicated-evidence-v1.json"
            dedicated.parent.mkdir()
            bindings = root / "binding-role-evidence-v1.json"
            variants = root / "native-variant-registry-diagnostics-v1.json"
            variant_receipt = {
                "cells": [{"catalog_id": method, "operands": {"dev-release": {}}}],
            }
            for path, key, payload in (
                (bindings, "binding_check", binding_receipt),
                (dedicated, "dedicated_check", binding_receipt),
                (variants, "registry_variant_check", variant_receipt),
            ):
                path.write_text(json.dumps(payload), encoding="utf-8")
                gate[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            strict = subprocess.run(
                [*command, "--strict"], capture_output=True, check=False
            )
            self.assertEqual(strict.returncode, 1, output.read_text())
            partial = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(partial["methods"][method]["missing_bindings"],
                             ["js_wasm", "octave", "r", "rust_dynamic", "rust_linked"])

            for route in ("js_wasm", "octave", "r", "rust_dynamic", "rust_linked"):
                binding_receipt["cells"].append({"method_id": method, "route": route, "status": "pass"})
            bindings.write_text(json.dumps(binding_receipt), encoding="utf-8")
            gate["binding_check"]["sha256"] = hashlib.sha256(bindings.read_bytes()).hexdigest()
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            strict = subprocess.run(
                [*command, "--strict"], capture_output=True, check=False
            )
            self.assertEqual(strict.returncode, 1, output.read_text())
            pending = json.loads(output.read_text(encoding="utf-8"))["methods"][method]
            self.assertFalse(pending["direct_native_reference"])
            self.assertIn("direct native C ABI", pending["validation"]["reason"])

            witness["operands"] = {**witness["operands"], "native_c_abi": {
                "output": {"sha256": "3" * 64}, "status": "measured", "language": "C++",
                "library_revision": SHA, "native_library_sha256": "4" * 64,
            }}
            witness["comparisons"] = [{"left": "native_c_abi", "right": "donor", "status": "pass"}]
            registry.write_text(json.dumps(receipt), encoding="utf-8")
            gate["registry_checks"][registry.name]["sha256"] = hashlib.sha256(registry.read_bytes()).hexdigest()
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            strict = subprocess.run(
                [*command, "--strict"], capture_output=True, check=False
            )
            self.assertEqual(strict.returncode, 0, output.read_text())
            qualified = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(qualified["status"], "qualified")
            self.assertEqual(
                qualified["methods"][method]["validation"]["variants"],
                ["dev-release", "js_wasm", "octave", "python", "r", "rust_dynamic", "rust_linked"],
            )

            synth_cell["status"] = "oracle_error"
            synthetic.write_text(json.dumps(synth_receipt), encoding="utf-8")
            gate["registry_checks"][synthetic.name]["sha256"] = hashlib.sha256(
                synthetic.read_bytes()
            ).hexdigest()
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            strict = subprocess.run(
                [*command, "--strict"], capture_output=True, check=False
            )
            self.assertEqual(strict.returncode, 1, strict.stderr)
            failed = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                failed["methods"][method]["validation"]["status"], "failed"
            )


if __name__ == "__main__":
    unittest.main()
