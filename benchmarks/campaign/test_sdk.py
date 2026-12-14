"""Non-numerical guards for the language-matched campaign."""

import unittest

import numpy as np
from cohort import digest
from project_sdk import join
from reference_tasks import fold_records, host
from sdk_runner import extract


class TestPairing(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
