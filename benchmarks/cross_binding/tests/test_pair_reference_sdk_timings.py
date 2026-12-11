from copy import deepcopy

from benchmarks.cross_binding.pair_reference_sdk_timings import substitutions


def test_paired_recipe_preserves_fold_and_fit_configuration():
    method = "models.pls.pls_regression"
    reference = [
        {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}},
        {
            "model": {
                "class": "wrapper",
                "params": {
                    "estimator": "sklearn.cross_decomposition.PLSRegression",
                    "fit_inputs": {},
                },
            }
        },
    ]
    binding = deepcopy(reference)
    binding[1]["model"]["params"]["estimator"] = f"n4m:{method}"
    assert substitutions(binding, reference, method) == 1
    binding[0]["params"]["n_splits"] = 2
    assert substitutions(binding, reference, method) is None
    binding[0]["params"]["n_splits"] = 3
    binding[1]["model"]["params"]["fit_inputs"]["blocks"] = [3, 3]
    assert substitutions(binding, reference, method) is None
