# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Invoke the R SDK and stock R commands on typed qualification fixtures."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.parity_timing import registry

DRIVER = Path(__file__).with_name("qualification_drivers") / "r_split_class_reference.R"
R_SPLITTERS = {
    "prospectr::kenStone with canonicalized initial pair",
    "twinning::twin with shared starting row",
}
R_CLASSIFIERS = {"pls::simpls.fit + MASS::lda", "pls::simpls.fit + MASS::qda"}
R_SELECTOR_ALTERNATIVES = {"plsvarsel", "mdatools", "enpls", "carsalgo"}


def stock_selector_body(adapter, n: int, p: int) -> str:
    if isinstance(
        adapter, (registry._PlsVarSelRReference, registry._EmcuvePlsVarSelReference)
    ):
        return (
            "suppressPackageStartupMessages({library(pls); library(plsVarSel)})\n"
            "scores_path <- tempfile(); on.exit(unlink(scores_path), add = TRUE)\n"
            + adapter._r_call(n, p)
        )
    if isinstance(adapter, registry._IplsBackwardReference):
        return f"""
starts <- seq(1L, ncol(X), by={adapter._w})
limits <- cbind(starts, pmin(starts + {adapter._w} - 1L, ncol(X)))
result <- mdatools::ipls(X, y, glob.ncomp={adapter._k}, int.limits=limits,
                        int.niter=max(1L, nrow(limits) - {adapter._min_intervals}), method="backward",
                        full=TRUE, cv=list("ven", 3), silent=TRUE)
selected <- as.integer(result$var.selected)
"""
    if isinstance(adapter, registry._IplsForwardReference):
        return f"""
starts <- seq(1L, ncol(X) - {adapter._w} + 1L, by={adapter._step})
limits <- cbind(starts, starts + {adapter._w} - 1L)
result <- mdatools::ipls(X, y, glob.ncomp={adapter._k}, int.limits=limits,
                        method="forward", cv=list("ven", 3), silent=TRUE)
selected <- as.integer(result$var.selected)
"""
    if isinstance(adapter, registry._CarsAlgoReference):
        return f"""
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
config <- carsAlgo::CARSAlgorithm(max_iter={adapter._iterations},
    N={adapter._monte_carlo_runs}, cv_folds={adapter._cv}, random_state={adapter._seed})
plot <- tempfile(fileext = ".jpg"); on.exit(unlink(plot), add = TRUE)
result <- carsAlgo::fit(config, X, y, max_components={adapter._components},
                       plot=TRUE, plot_path=plot)
selected <- as.integer(result$best_features)
"""
    if isinstance(adapter, registry._CarsEnplsReference):
        return f"""
set.seed(11L)
result <- enpls::enpls.fs(X, y, maxcomp={adapter._k}, cvfolds=3, reptimes=10, method="mc", ratio=0.8)
selected <- head(order(abs(result$variable.importance), decreasing=TRUE), {adapter._top_k})
"""
    raise ValueError(f"No declared stock R selector for {type(adapter).__name__}")


def plan(scenario: str, inputs: dict, recipe: dict, directory: Path) -> dict | None:
    step = recipe["pipeline"][0]
    fit, test = inputs["fit"], inputs["evaluate"]
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    y = np.asarray(fit["y"], dtype=np.float32).reshape(-1).tolist()
    folds = []
    if step.get("operator") in R_SPLITTERS:
        operation = "folds"
        params = step["params"]
        if step["method"] == "kennard_stone":
            count = params.get("n_train") or len(x) - int(
                np.ceil(len(x) * params["test_size"])
            )
            options = {"package": "prospectr", "count": count}
        else:
            start = int(np.random.default_rng(params["seed"]).random() * len(x))
            options = {
                "package": "twinning",
                "ratio": int(1.0 / params["test_size"]),
                "start": start + 1,
            }
    elif recipe["pipeline"][-1]["operator"] in R_CLASSIFIERS:
        operation = "classification"
        learner = recipe["pipeline"][-1]
        options = {
            "method": learner["operator"].rsplit("::", 1)[-1],
            "n_components": learner["params"]["n_components"],
        }
        folds = [
            {"train": (cal + 1).tolist(), "validation": (val + 1).tolist()}
            for cal, val in StratifiedKFold(**step["params"]).split(x, y)
        ]
    elif step.get("kind") == "selector" and step["method"].startswith("selection."):
        operation = "selection"
        spec = registry.get_method(step["registry_id"])
        alternative = step.get("alternative")
        source_dir = (
            directory / f"{step['registry_id']}-{scenario}-{alternative or 'canonical'}"
        )
        source_dir.mkdir()
        source = source_dir / "selector.R"
        if alternative:
            if alternative not in R_SELECTOR_ALTERNATIVES:
                return None
            adapter = dict(spec.extra_references)[alternative](**step["params"])
            body = "y <- as.numeric(Y[, 1L])\ngrDevices::pdf(NULL); on.exit(grDevices::dev.off(), add = TRUE)\n"
            body += stock_selector_body(adapter, *x.shape)
        else:
            adapter = spec.r_reference(**step["params"])
            if (
                not isinstance(adapter, registry._PlsMaskReference)
                or type(adapter).__name__ != step["operator"]
            ):
                raise ValueError(
                    f"{scenario}: the registered R selector differs from the fixture"
                )
            adapter.fit(x, np.asarray(y).reshape(-1, 1))
            body = (
                adapter._r_inputs(source_dir, *x.shape) + "\n" + adapter._r_selection()
            )
        source.write_text(
            "select_features <- function(X, Y) {\n"
            + body
            + "\nsort(unique(selected))\n}\n",
            encoding="utf-8",
        )
        options = {
            "method": step["method"],
            "package": adapter.library_name,
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    else:
        return None
    variant = step.get("alternative", "canonical")
    path = (
        directory
        / f"{scenario}-{step.get('method', options.get('method'))}-{variant}.json"
    )
    write_json(
        path,
        {
            "pipeline": [
                {"model": {"class": "r.qualification.reference", "params": options}}
            ]
        },
    )
    query = np.asarray(test["x"], dtype=np.float32).astype(np.float64)
    return {
        "scenario": scenario,
        "operation": operation,
        "recipe": str(path),
        "options": options,
        "x": x.tolist(),
        "y": y,
        "query": query.tolist(),
        "fit_ids": fit["sample_ids"],
        "query_ids": test["sample_ids"],
        "folds": folds,
    }


def run(jobs: list[dict], directory: Path, rscript: str) -> dict[str, dict]:
    if not jobs:
        return {}
    request = directory / "r-reference-request.json"
    write_json(request, jobs)
    measured = {}
    for mode in ("cli", "sdk"):
        response = directory / f"r-reference-{mode}.json"
        subprocess.run(
            [rscript, "--vanilla", str(DRIVER), mode, str(request), str(response)],
            check=True,
        )
        measured[mode] = json.loads(response.read_bytes())
    indexed = {}
    for job, cli, sdk in zip(jobs, measured["cli"], measured["sdk"], strict=True):
        key = job["recipe"]
        if "error" in cli or "error" in sdk:
            indexed[key] = {
                "error": {
                    mode: record.get("error")
                    for mode, record in (("cli", cli), ("sdk", sdk))
                }
            }
            continue
        path = Path(job["recipe"])
        text = path.read_text()
        expected = job["fit_ids" if job["operation"] == "folds" else "query_ids"]
        if cli["sample_ids"] != expected or sdk["sample_ids"] != expected:
            raise ValueError(f"{job['scenario']}: R used different sample identities")
        if sdk["recipe_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(
                f"{job['scenario']}: the R SDK executed different recipe bytes"
            )
        sdk["receipt"] = {
            "sdk_execution": {
                "entry_point": "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
                "recipe_format": "json",
                "recipe": text,
                "recipe_sha256": sdk["recipe_sha256"],
            }
        }
        indexed[key] = {"cli": cli, "sdk": sdk}
    return indexed
