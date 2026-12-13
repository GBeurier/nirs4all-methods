"""Published-reference adapters of the models and diagnostics methods.

Each adapter fits the native method through the C ABI and the published
implementation on the same inputs. The first cell of every (method, reference)
pair runs here: a primary must agree at the equivalence budget (or be outside
its declared domain), and a secondary must match the status declared in
``parity/reference_model.json``. A cell is skipped only when the package, R or
libn4m is truly absent.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.model_references import common, run

REPO = Path(__file__).resolve().parents[3]
LIBRARY = Path(
    os.environ.get(
        "N4M_LIB_PATH", REPO / "build" / "dev-release" / "cpp" / "src" / "libn4m.so"
    )
)

pytestmark = pytest.mark.skipif(
    not LIBRARY.exists()
    or not Path(common.RSCRIPT).exists()
    and shutil.which("Rscript") is None,
    reason="needs libn4m and an R installation",
)


def first_cells():
    seen = {}
    for family in run.FAMILIES:
        module = importlib.import_module(
            f"benchmarks.cross_binding.model_references.{family}"
        )
        for case in module.cases():
            declaration = reference_model.declaration(case.method)
            if case.role == "secondary" and not any(
                item["id"] == case.reference_id for item in declaration["secondaries"]
            ):
                continue
            scenario = (
                case.scenario
                if case.method
                in {"models.sparse.sparse_pls_da", "models.transfer.di_pls"}
                else None
            )
            seen.setdefault((case.method, case.reference_id, case.role, scenario), case)
    return list(seen.values())


CELLS = first_cells()


@pytest.fixture(scope="module", autouse=True)
def native_library():
    import sys

    os.environ["N4M_LIB_PATH"] = str(LIBRARY)
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))


@pytest.mark.parametrize("case", CELLS, ids=lambda case: case.id)
def test_adapter_matches_its_declared_status(case):
    cell = common.run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] != "error", cell.get("error")
    declaration = reference_model.declaration(case.method)
    if case.role == "variant":
        assert cell["status"] == "outside", cell
        return
    if case.role == "probe":
        return
    if case.role == "candidate":
        assert cell["status"] in {"within", "outside-domain"}, cell
        return
    if case.role == "primary":
        assert declaration["primary"]["id"] == case.reference_id
        if case.method == "models.sparse.sparse_pls_da":
            assert cell["status"] == "within", cell
        elif case.method == "models.transfer.di_pls":
            if "seed344" in case.scenario:
                assert cell["status"] == "outside-domain", cell
            elif "seed342" in case.scenario and cell["status"] == "outside-domain":
                assert "skipped nonzero target deflation" in cell["domain_note"], cell
            else:
                assert cell["status"] == "within", cell
        else:
            assert cell["status"] in {"within", "outside-domain", "warning"}, cell
        return
    declared = next(
        item for item in declaration["secondaries"] if item["id"] == case.reference_id
    )
    if declared["status"] == "equivalent":
        assert cell["status"] == "within", cell
    elif declared["status"] == "equivalent-on-domain":
        assert cell["status"] in {"within", "outside-domain"}, cell
    elif declared["status"] == "known-divergence":
        assert cell["status"] in {"outside", "outside-domain"}, cell


@pytest.mark.parametrize("scale", [True, False])
def test_archived_group_sparse_replay_uses_the_gpls_primary(tmp_path, scale):
    from n4m import roles

    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 8))
    Y = X[:, [0, 3]] + 0.3 * X[:, [7, 1]]
    query = rng.normal(size=(7, 8))
    groups = [2, 4, 9, 2, 4, 2, 9, 2]
    params = {
        "n_components": 2,
        "keep_groups": [2, 1],
        "mode": "canonical",
        "scale": scale,
    }
    driver = (
        REPO / "benchmarks/cross_binding/qualification_drivers/r_regression_reference.R"
    )
    job = tmp_path / "input.json"
    job.write_text(
        json.dumps(
            {
                "X": X.tolist(),
                "Y": Y.tolist(),
                "query": query.tolist(),
                "parameters": {**params, "feature_groups": groups},
            }
        ),
        encoding="utf-8",
    )
    # Load the replay operations without starting its command-line controller.
    script = """
    if (!requireNamespace("sgPLS", quietly = TRUE)) quit(status = 77L)
    args <- commandArgs(trailingOnly = TRUE)
    env <- new.env()
    functions <- c("named_matrix", "fit_gpls_reference", "predict_gpls_reference",
                   "fit_reference", "predict_reference")
    for (expr in parse(args[[1L]])) {
        if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
            as.character(expr[[2L]]) %in% functions)
            eval(expr, env)
    }
    job <- jsonlite::fromJSON(args[[2L]])
    options <- list(symbol = "r_reference.GroupSparsePLS", parameters = job$parameters)
    fit <- env$fit_reference(options, NULL, job$X, job$Y, NULL)
    stopifnot(inherits(fit$model, "gPLS"))
    pred <- env$predict_reference(options, fit, job$query)
    cat(jsonlite::toJSON(as.numeric(pred), digits = I(17)))
    """
    rscript = common.RSCRIPT if Path(common.RSCRIPT).exists() else "Rscript"
    result = subprocess.run(
        [rscript, "--vanilla", "-", str(driver), str(job)],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip("R sgPLS is unavailable")
    if not scale:
        assert result.returncode != 0
        assert "Stock predict.gPLS requires scale=TRUE." in result.stderr
        return
    assert result.returncode == 0, result.stderr
    expected = np.asarray(json.loads(result.stdout)).reshape(
        len(query), Y.shape[1], order="F"
    )
    native = roles.GroupSparsePLS(**params).fit(X, Y, feature_groups=groups)
    np.testing.assert_allclose(native.predict(query), expected, atol=1e-12, rtol=1e-10)


def test_jico_returns_fitted_direction_on_centered_design():
    x = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    y = 2.0 * x[:, 0] + x[:, 1]
    try:
        fit = common.run_r(
            "sparse_local_refs.R", {"X": x, "Xt": x, "y": y},
            {"kind": "jico", "gam": 1.0, "om": 1},
        )
    except common.SkipCell as error:
        pytest.skip(str(error))
    direction = fit["outputs"]["directions"].ravel()
    expected = np.array([2.0, 1.0]) / np.sqrt(5.0)
    np.testing.assert_allclose(
        np.abs(direction / np.linalg.norm(direction)), expected, atol=1e-12, rtol=1e-10
    )
