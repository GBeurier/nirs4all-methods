"""Cross-runtime evidence must stay narrower than scientific parity."""

import math
import unittest
from copy import deepcopy

from cohort import digest, host_proofs, runtime_comparison


class TestCrossRuntime(unittest.TestCase):
    def test_saps_requires_heldout_and_rejects_old_drift(self):
        def compare(value):
            block = {
                "values": [[1]],
                "validation": {"sample_ids": ["b"], "values": [[0.95]]},
            }
            other = deepcopy(block)
            other["validation"]["values"][0][0] = value
            return runtime_comparison(
                "preprocessing.baselines.saps", "cv_refit_data", [block], [other]
            )

        self.assertTrue(compare(0.95 + 1e-14)["within_budget"])
        self.assertFalse(compare(0.95 + 1.23e-10)["within_budget"])
        for invalid in (math.nan, math.inf, True, None, "0.95", [0.95]):
            self.assertIsNone(compare(invalid))

    def test_detector_noise_accepts_the_last_digit_of_log10_only(self):
        block = {"parents": ["a"], "sample_ids": ["a"], "values": [[0.7]]}

        def compare(**change):
            return runtime_comparison(
                "augmentation.noise.detector_noise",
                "cv_refit_data",
                [block],
                [block | change],
            )

        self.assertTrue(compare(values=[[0.7 + 2e-16]])["within_budget"])
        self.assertFalse(compare(values=[[0.7 + 1e-14]])["within_budget"])
        self.assertIsNone(compare(parents=["b"]))

    def test_only_named_numeric_fields(self):
        method = "utilities.sweep"
        native = [
            {
                "sample_ids": ["a"],
                "outputs": [
                    {"kind": "scalar", "name": "selected_candidate_id", "value": 0.0},
                    {
                        "kind": "double_matrix",
                        "name": "candidate_scores",
                        "values": [[0, 0, 0.1, 0.7]],
                    },
                ],
            }
        ]
        other = deepcopy(native)
        scores = other[0]["outputs"][1]["values"][0]
        scores[-1] += 1e-15

        def compare():
            return runtime_comparison(method, "procedure", native, other)

        self.assertEqual(compare()["changed"], 1)
        self.assertTrue(compare()["within_budget"])
        self.assertNotEqual(digest(native), digest(other))
        scores[-2] += 1e-15
        self.assertIsNone(compare())
        scores[-2] = 0.1
        other[0]["outputs"][0]["value"] = 1e-15
        self.assertIsNone(compare())
        other[0]["outputs"][0]["value"] = 0
        other[0]["sample_ids"] = ["b"]
        self.assertIsNone(compare())

    def test_exact_metadata_and_restricted_operations(self):
        method = "models.transfer.di_pls"
        left = [{"sample_ids": ["a"], "values": [[0.0]]}]
        right = [{"sample_ids": ["a"], "values": [[1e-15]]}]
        self.assertIsNone(runtime_comparison(method, "procedure", left, right))
        for unlisted in ("model_selection.fanova", "model_selection.mixed_effects"):
            self.assertIsNone(runtime_comparison(unlisted, "procedure", left, right))
        for alternative in ([[-0.0]], [[0.0, 1e-15]], [[0.0], [1e-15]]):
            right[0]["values"] = alternative
            self.assertIsNone(
                runtime_comparison(method, "cv_refit_predict", left, right)
            )

    def test_host_proof_requires_both_transfers_and_prefers_exact(self):
        method = "models.transfer.di_pls"
        operation = "cv_refit_predict"
        score = runtime_comparison(
            method, operation, [{"values": [[1.0]]}], [{"values": [[1 + 1e-15]]}]
        )
        cell = {
            "fixture": "example",
            "method_id": method,
            "operation": operation,
            "matches_native": False,
            "cli_sha256": "wasm",
            "native_sha256": "rust",
            "cross_runtime": score,
        }
        records = []
        wasm = {
            "cells": [cell],
            "source_sha256": "catalog",
            "additional_direct": records,
        }

        def proof():
            matched, _ = host_proofs({"cohort": {"wasm": wasm}}, {}, {method})
            return matched[method].get("wasm")

        for design in ("bands", "dyadic"):
            self.assertIsNone(proof())
            records.append({**cell, "fixture": "example." + design})
        self.assertEqual(proof()["comparison"], "cross-runtime tolerance")
        records[1]["cross_runtime"] = {**score, "within_budget": False}
        self.assertIsNone(proof())
        records[1].update(
            matches_native=True, outputs={"wasm": "same"}, source_sha256="transfer"
        )
        self.assertEqual(proof()["values_sha256"], "same")
