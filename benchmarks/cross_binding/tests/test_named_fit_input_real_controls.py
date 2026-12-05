"""Refusal controls on real archived inputs of the named fit-input route.

Each control takes an archived Python SDK regression of a staged matched preview, changes one fact
that the route relies on, and requires a refusal and no inferred value. The tests need the
qualification environment and are skipped without it:

* ``N4M_NAMED_INPUT_PREVIEW``  staged matched SDK preview root
* ``N4M_NAMED_INPUT_REVISION`` Methods revision of its source archives
* ``N4M_NAMED_INPUT_CORE``     Core JS SDK entry module that reads the archives
* ``N4M_NAMED_INPUT_METHODS``  Methods WASM ``index.js``
* ``N4M_NODE``                 Node.js (optional)
"""

import copy
import json
import os
import shutil
import subprocess
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.named_fit_input_policy import NAMED_PROFILE, named_plan
from benchmarks.cross_binding.pipeline_qualification import read_archives
from benchmarks.cross_binding.run_archived_wasm_named_predictions import OPERATIONS
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    methods_manifest,
    role_methods,
)

ENVIRONMENT = (
    "N4M_NAMED_INPUT_PREVIEW",
    "N4M_NAMED_INPUT_REVISION",
    "N4M_NAMED_INPUT_CORE",
    "N4M_NAMED_INPUT_METHODS",
)
MB_PLS = "models.multiblock.mb_pls"
PLS = "models.pls.pls_regression"
WEIGHTED = "models.regularized.weighted_pls"
GROUPED = "models.sparse.group_sparse_pls"
TRANSFER = "models.transfer.di_pls"
MISSING = "models.specialized.missing_aware_nipals"
GAP = "named_input_capability_gap"


@pytest.fixture(scope="module")
def real():
    if missing := [name for name in ENVIRONMENT if not os.environ.get(name)]:
        pytest.skip(
            f"set {', '.join(missing)} to run the controls on real archived inputs"
        )
    preview = Path(os.environ["N4M_NAMED_INPUT_PREVIEW"]).resolve(strict=True)
    node = os.environ.get("N4M_NODE") or shutil.which("node")
    args = Namespace(
        node=node, methods_sdk=Path(os.environ["N4M_NAMED_INPUT_METHODS"]).resolve()
    )
    core = Path(os.environ["N4M_NAMED_INPUT_CORE"]).resolve()
    revision = os.environ["N4M_NAMED_INPUT_REVISION"]
    index = json.loads((preview / "index.json").read_bytes())
    archives = {}
    for method in (MB_PLS, PLS, WEIGHTED, GROUPED, TRANSFER, MISSING):
        case = next(
            case
            for case in index[method]["cases"]
            if case.get("kind") == "prediction"
            and case.get("matchedReceipt")
            and case["native"].endswith("python-dev-release.n4a")
        )
        path = preview / case["native"]
        (record,) = read_archives([path], core, node)
        with zipfile.ZipFile(path) as package:
            archives[method] = (record, json.loads(package.read("dataset.json")))
    return Namespace(
        archives=archives,
        manifest=methods_manifest(args),
        roles=role_methods(revision),
        revision=revision,
        node=node,
    )


def mutated(real, method, recipe=None, params=None, dataset=None):
    """Return a deep copy of one real archive and its dataset with one fact changed."""
    record, data = (copy.deepcopy(item) for item in real.archives[method])
    learner = record["recipe"]["pipeline"][1]
    for key, value in (params or {}).items():
        if value is None:
            learner["params"].pop(key, None)
        else:
            learner["params"][key] = value
    for key, value in (recipe or {}).items():
        if value is None:
            record["recipe"].pop(key, None)
        else:
            record["recipe"][key] = value
    if dataset:
        dataset(data)
    return record, data


def plan(real, method, record, data):
    return named_plan(method, record, data, real.manifest, real.roles, real.revision)


def test_real_archives_map_unmodified(real):
    for method in (MB_PLS, GROUPED, TRANSFER, MISSING):
        record, data = mutated(real, method)
        assert plan(real, method, record, data)[0] is None


def test_control_1_a_fit_input_that_the_method_does_not_consume_is_refused(real):
    record, data = mutated(real, PLS, params={"blocks": [4, 4]})
    gap, detail = plan(real, PLS, record, data)
    assert gap == GAP and "neither a" in detail["reason"]


def test_control_2_an_unknown_param_is_refused_not_dropped(real):
    record, data = mutated(real, MB_PLS, params={"window": 3})
    gap, detail = plan(real, MB_PLS, record, data)
    assert gap == GAP and "not in the manifest" in detail["reason"]


def test_control_3_another_weighting_policy_is_refused_before_any_weight_is_derived(
    real,
):
    policy = {
        **real.archives[WEIGHTED][0]["recipe"]["fit_influence"],
        "mode": "inverse_variance",
    }
    record, data = mutated(real, WEIGHTED, recipe={"fit_influence": policy})
    gap, detail = plan(real, WEIGHTED, record, data)
    assert gap == GAP and "unsupported fit influence" in detail["reason"]


def test_control_4_a_required_operand_that_the_archive_lacks_is_not_invented(real):
    record, data = mutated(real, GROUPED, params={"feature_groups": None})
    gap, detail = plan(real, GROUPED, record, data)
    assert gap == GAP and "unarchived feature_groups" in detail["reason"]


def test_control_5_a_target_domain_without_its_archived_sidecar_is_refused(real):
    record, data = mutated(
        real, TRANSFER, dataset=lambda data: data.pop("target_domain")
    )
    gap, detail = plan(real, TRANSFER, record, data)
    assert gap == GAP and "no archived calibration_sidecar" in detail["reason"]


def test_control_6_an_unsupported_missing_value_policy_is_refused(real):
    record, data = mutated(real, MISSING, recipe={"na_policy": "drop"})
    gap, detail = plan(real, MISSING, record, data)
    assert gap == GAP and "missing-value policy drop" in detail["reason"]


def test_control_7_json_null_without_the_archived_ignore_policy_is_refused(real):
    record, data = mutated(real, MISSING, recipe={"na_policy": None})
    with pytest.raises(ValueError, match="na_policy ignore"):
        plan(real, MISSING, record, data)


def test_control_8_estimator_inputs_that_differ_from_the_archived_fingerprints_are_refused(
    real,
):
    def shift(data):
        data["fit"]["y"][0][0] += 1.0

    record, data = mutated(real, MB_PLS, dataset=shift)
    with pytest.raises(ValueError, match="same estimator inputs"):
        plan(real, MB_PLS, record, data)


def materialize(real, recipe, dataset):
    script = (
        "import { readFileSync } from 'node:fs';"
        "const { materialize } = await import(process.argv[1]);"
        "const [recipe, dataset] = JSON.parse(readFileSync(0, 'utf8'));"
        "try { materialize(recipe, dataset); process.stdout.write('accepted'); }"
        "catch (error) { process.stdout.write(error.message); }"
    )
    result = subprocess.run(
        [real.node, "--input-type=module", "-e", script, OPERATIONS.as_uri()],
        input=json.dumps([recipe, dataset]),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def js_recipe(method, **fit_inputs):
    return {
        "language": "JavaScript",
        "inputProfile": NAMED_PROFILE,
        "pipeline": [{"class": f"n4m:{method}", "params": {}}],
        "fit_inputs": fit_inputs,
    }


def test_control_9_block_sizes_that_do_not_partition_the_real_columns_are_refused(real):
    _, data = real.archives[MB_PLS]
    columns = len(data["fit"]["x"][0])
    assert "do not partition" in materialize(
        real, js_recipe(MB_PLS, blocks=[1, columns]), data
    )


def test_control_10_a_sidecar_that_shares_identities_with_the_fit_rows_is_refused(real):
    _, data = copy.deepcopy(real.archives[TRANSFER])
    data["target_domain"]["sample_ids"][0] = data["fit"]["sample_ids"][0]
    assert "overlap the partitions" in materialize(
        real, js_recipe(TRANSFER, X_target="target_domain"), data
    )
