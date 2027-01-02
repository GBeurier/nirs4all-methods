"""Non-numerical guards for the language-matched campaign."""

import unittest

import numpy as np
from cohort import digest
from project_sdk import join
from reference_tasks import fold_records, host
from sdk_runner import extract, ordered_transport, prepare


class TestPairing(unittest.TestCase):
    def test_resampler_preserves_descending_wavenumbers(self):
        axis = [9800.0, 9000.0, 7600.0, 6900.0, 5800.0]
        task = {
            "method": "preprocessing.resampling.resampler",
            "request": {
                "params": {"axis_unit": "cm-1", "target_wavelengths": [9700.0, 6100.0]},
                "inputs": {
                    "X": {"rows": 4, "cols": 5, "data": list(range(20))},
                    "axis": axis,
                },
                "roles": ["transform"],
            },
        }
        case, _, _ = prepare(task, {"inputs": {"axis": "required"}})
        source = case["dataset"]["dataset"]["sources"][0]
        self.assertEqual(source["axis_coordinates"]["wavelength"], axis)
        self.assertEqual(source["axis_units"]["wavelength"], "cm-1")
        binding = case["pipeline"]["steps"][0]["fit_inputs"]["axis"]
        self.assertEqual(binding, {"source": True, "unit": "cm-1"})

    def test_procedure_draws_survive_capture(self):
        from capture_host_inputs import measured, plan
        from n4m.roles import method_class

        method = "diagnostics.hdbscan"
        x = np.arange(24, dtype=float).reshape(12, 2)
        order = np.arange(10, -1, -1)
        model = method_class(method)(preset="hdbscan_generic", min_cluster_size=2)
        actual, _, events = measured(method, lambda: model.run(x, draws=[order]))
        [job] = plan(events, actual, {"labels": actual["labels"]})
        self.assertEqual(job["request"]["inputs"]["draws"], [order.tolist()])

    def test_typed_labels_do_not_enter_numeric_comparison(self):
        from measure import case

        runs = [
            dict(
                id=role,
                role=role,
                output=[dict(name="prediction_labels", values=[label])],
            )
            for role, label in (("native", "cedar"), ("variant", "fir"))
        ]
        differences = [dict(metric="Different class labels", delta=1, status="fail")]
        row = case(
            "models.classification.pls_lda",
            "labels",
            "digest",
            "rev",
            runs,
            comparisons=differences,
        )
        self.assertEqual(row["comparisons"], differences)

    def test_undefined_binding_pattern(self):
        from measure import edge, fields

        native = dict(id="owner", role="native", output=fields({"a": [np.nan, np.inf]}))
        for value, status in (
            ([np.nan, np.inf], "pass"),
            ([np.nan, -np.inf], "fail"),
            ([np.nan], "fail"),
        ):
            host = dict(id="host", role="binding", output=fields({"a": value}))
            result = edge("diagnostics.regression_metrics", host, native, "a")
            self.assertEqual(result["status"], status)
            self.assertEqual(result["metric"], "Nonfinite output mismatches · a")
        stock = dict(host, role="reference")
        self.assertEqual(
            edge("diagnostics.regression_metrics", native, stock, "a")["metric"], "a"
        )

    def test_registration(self):
        for language, expected in [
            ("Python · scikit-learn", "python"),
            ("R", "r"),
            ("GNU Octave", "octave"),
            ("Pascal", None),
        ]:
            self.assertEqual(host(dict(language=language)), expected)

    def test_operand_or_host_substitution(self):
        record = {"sdk": "python", "steps": [{"key": "probe", "operand_sha256": "a"}]}
        for language, signature in [("r", "a"), ("python", "b")]:
            with self.assertRaisesRegex(ValueError, "request or language"):
                join(
                    record,
                    {"probe": dict(sdk=language, operand_sha256=signature)},
                    "revision",
                )

    def test_signed_zero(self):
        self.assertNotEqual(digest([-0.0]), digest([0.0]))
        self.assertEqual(digest([2.0]), digest([2]))
        self.assertNotEqual(digest([2**53]), digest([2**53 + 1]))

    def test_sample_order(self):
        with self.assertRaisesRegex(ValueError, "order"):
            extract(
                [dict(sample_ids=["b", "a"], values=[[1], [2]])],
                "regressor",
                ["a", "b"],
            )
        with self.assertRaisesRegex(ValueError, "parent"):
            extract(
                [dict(parents=["b", "a"], values=[[1], [2]])], "augmenter", ["a", "b"]
            )
        with self.assertRaisesRegex(ValueError, "split"):
            extract(
                [dict(train_sample_ids=["a"], validation_sample_ids=["a"])],
                "splitter",
                ["a", "b"],
            )

    def test_sorting_in_sdk_preserves_observations(self):
        names = ["fit-1", "fit-2", "fit-10"]
        request = {"request": {}, "train_ids": names, "query_ids": names}
        ordered, inverse = ordered_transport(request)
        self.assertEqual(ordered["train_ids"], ordered["query_ids"])
        self.assertEqual([inverse[k] for k in sorted(ordered["train_ids"])], names)
        self.assertIs(ordered["request"], request["request"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ordered_transport(dict(request, train_ids=["a", "a"]))

    def test_probability_column_order(self):
        block = dict(
            sample_ids=["a"], classes=[0, 1], values=[[1]], probabilities=[[0.1, 0.9]]
        )
        self.assertEqual(
            extract([block], "classifier", ["a"])["predict_proba"], [[0.1, 0.9]]
        )
        with self.assertRaisesRegex(ValueError, "classes"):
            extract([dict(block, classes=[1, 0])], "classifier", ["a"])

    def test_filter_mask(self):
        mask = {"sample_ids": ["a", "b"], "keep": [False, True]}
        self.assertEqual(
            extract([dict(mask=mask, sample_ids=["b"])], "sample_filter", ["a", "b"])[
                "mask"
            ],
            [False, True],
        )
        with self.assertRaisesRegex(ValueError, "identity"):
            extract([dict(mask=mask, sample_ids=["a"])], "sample_filter", ["a", "b"])

    def test_fold_replay(self):
        req = {
            "inputs": {
                "X": {"rows": 5, "cols": 1, "data": [11.0, 12.0, 13.0, 14.0, 15.0]},
                "Y": {"rows": 5, "cols": 1, "data": [1.0, 2.0, 3.0, 4.0, 5.0]},
            }
        }

        def stock(x, y, seed):
            np.testing.assert_array_equal(x.ravel() - 10, y)
            return {"records": [x.ravel()]}

        fold_records(req, 7, stock)
        self.assertEqual(
            req["fold_draws"],
            [
                {"fold": 0, "fit": [1, 3], "records": [[12.0, 14.0]]},
                {"fold": 1, "fit": [0, 2, 4], "records": [[11.0, 13.0, 15.0]]},
            ],
        )


class TestAugmentation(unittest.TestCase):
    def test_row_draw_replay(self):
        from capture_sdk import jobs
        from measure import fields

        x = np.arange(12.0).reshape(4, 3)
        method = "augmentation.spectral.gauss_jitter"
        row = dict(method=method, runs={"cli": [dict(output=fields({"X": x}))]})
        calls = [
            dict(
                method_id=method,
                roles=["augmenter"],
                inputs={"X": {"rows": 1, "cols": 3, "data": v.tolist()}},
                params={"sigma_lo": i + 1},
            )
            for i, v in enumerate(x)
        ]
        replay = jobs(row, calls + calls)
        self.assertEqual([x["probe_row"] for x in replay], list(range(4)))
        for job in replay:
            self.assertEqual(job["request"]["inputs"]["X"]["data"], x.ravel().tolist())
        with self.assertRaisesRegex(ValueError, "draws changed"):
            jobs(row, calls + calls[::-1])

    def test_composite_metric_is_scored_by_the_selector_contract(self):
        from unittest.mock import patch

        from measure import edge, fields

        native = dict(id="owner", role="native", output=fields({"selected": [0, 1]}))
        binding = dict(native, id="octave", role="binding")
        with patch(
            "measure.score_output", return_value=dict(max_abs_diff=0.25)
        ) as score:
            row = edge(
                "selection.uve", binding, native, "Selected values absolute error"
            )
        score.assert_called_once()
        self.assertEqual(row["delta"], 0.25)


if __name__ == "__main__":
    unittest.main()


def test_a_hosted_reference_gives_four_runs_and_detects_a_wrong_parameter(monkeypatch):
    import copy

    from host_controllers import cases, chains, direct, measure

    # Execute both recipes on the same folds without starting an SDK host.
    monkeypatch.setattr("host_controllers.pipeline", direct)

    [(method, reference)] = cases("Python", ["models.regularized.ridge"])
    outputs, errors, verdict = measure(method, reference)
    assert not errors
    assert {form: list(runs) for form, runs in outputs.items()} == {
        "n4m": ["direct", "pipeline"],
        "reference": ["direct", "pipeline"],
    }
    assert len(verdict) == 4 and all(v["within"] for v in verdict.values())

    hosted = copy.deepcopy(chains(method, reference))
    hosted["reference"][0]["params"]["alpha"] *= 1.001
    verdict = measure(method, reference, hosted=hosted)[2]
    assert {name for name, v in verdict.items() if not v["within"]} == {
        "reference direct = pipeline",
        "n4m = reference, pipeline",
    }


def test_transform_support_preserves_feature_ids_and_cardinality():
    from project_sdk import support_reference

    stock = dict(values=[4.0, 1.0, 0.0, 5.0])
    columns = np.array([0, 1, 4, 5])
    assert support_reference(stock, columns)["values"] == columns.tolist()
    assert stock["values"] == [4, 1, 0, 5]
    for wrong in ([0, 1, 3, 5], [0, 1, 4]):
        assert support_reference(stock, np.array(wrong))["values"] != wrong
    for invalid in ([0, 1, 1], [1, 0], [1.5], [[1]]):
        with np.testing.assert_raises(ValueError):
            support_reference(stock, np.array(invalid))
    for invalid in ([1, 1], [1.5]):
        with np.testing.assert_raises(ValueError):
            support_reference(dict(values=invalid), columns)
