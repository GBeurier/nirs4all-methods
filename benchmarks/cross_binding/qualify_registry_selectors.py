"""Measure standalone selected-column masks against independent R PLS profiles."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.spectral_estimator_probe import (
    SOURCE,
    find_probe,
    probe_transform,
)
from benchmarks.parity_timing import registry

ARTIFACT = "registry-selector-evidence-v1.json"
PROFILE = "direct-c-abi-registry-selection-v1"
PLS_PIN = "2.8-5"
INTERVAL_SELECTOR_METHOD = "selection.interval_select"
SYMBOLS = ["n4m_estimator_fit", "n4m_estimator_selected_indices"]
INTERVAL_SYMBOLS = [
    "n4m_feature_selection_interval_select",
    "n4m_method_result_get_int64_vector",
]
EDGE = {
    "left": "native_c_abi",
    "right": "reference",
    "metric": "elementwise_allclose",
    "rtol": 0.0,
    "atol": 0.0,
}
RANKS = {
    "variable_select_coef": "coefficient",
    "variable_select_sr": "selectivity_ratio",
    "variable_select_vip": "vip",
}
NO_FOLDS = {
    "spa",
    "vip_spa",
    "randomization",
    "wvc",
    "wvc_threshold",
    "variable_select",
}
PROFILES = {
    "bipls_select": {"interval_width": 4, "min_intervals": 2},
    "bve_select": {"n_steps": 8, "min_features": 4},
    "cars_select": {"n_iterations": 8, "min_features": 4},
    "emcuve_select": {
        "noise_features": 5,
        "n_ensembles": 5,
        "vote_threshold": 0.6,
        "noise_seed": 11,
    },
    "ga_select": {
        "n_generations": 5,
        "population_size": 10,
        "min_features": 4,
        "max_features": 12,
        "mutation_rate": 0.1,
        "seed": 11,
    },
    "interval_select": {"interval_width": 4, "interval_step": 2},
    "ipw_select": {"n_iterations": 5, "top_k": 5, "damping": 0.5, "weight_floor": 0.01},
    "irf_select": {
        "n_iterations": 15,
        "window_size": 4,
        "initial_intervals": 4,
        "top_k": 3,
        "seed": 11,
    },
    "iriv_select": {"max_rounds": 2, "fold": 3, "seed": 11},
    "pso_select": {
        "n_swarm": 8,
        "n_iterations": 8,
        "w": 0.729,
        "c1": 1.494,
        "c2": 1.494,
        "v_max": 4.0,
        "seed": 42,
    },
    "random_frog_select": {
        "n_iterations": 15,
        "initial_size": 8,
        "min_size": 4,
        "max_size": 12,
        "top_k": 5,
        "seed": 11,
    },
    "randomization_select": {
        "n_permutations": 31,
        "alpha": 0.1,
        "randomization_seed": 11,
    },
    "rep_select": {"n_steps": 7, "min_features": 4, "remove_count": 2},
    "scars_select": {
        "n_iterations": 8,
        "min_features": 4,
        "sample_fraction": 0.5,
        "seed": 11,
    },
    "shaving_select": {"n_steps": 7, "min_features": 4, "shave_fraction": 0.2},
    "sipls_select": {"interval_width": 4, "combination_size": 2},
    "spa_select": {"top_k": 5},
    "st_select": {"thresholds": [0.2, 0.1, 0.05], "min_selected": 4},
    "stability_select": {"top_k": 5},
    "t2_select": {"alpha_thresholds": [0.1, 0.05, 0.01], "min_selected": 4},
    "uve_select": {"noise_features": 5, "noise_seed": 11},
    "variable_select_coef": {"top_k": 5},
    "variable_select_sr": {"top_k": 5},
    "variable_select_vip": {"top_k": 5},
    "vip_spa_select": {"vip_threshold": 0.3, "top_k": 5},
    "vissa_select": {
        "n_iterations": 5,
        "n_submodels": 25,
        "ratio_kept": 0.2,
        "threshold": 0.5,
        "floor_probability": 0.05,
        "seed": 42,
    },
    "wvc_select": {"top_k": 5, "normalize": True},
    "wvc_threshold_select": {
        "threshold_factor": 0.5,
        "min_selected": 4,
        "normalize": True,
        "score_threshold": 0.0,
    },
}


@dataclass(frozen=True)
class Case:
    method: str
    registry_method: str
    seed: int
    inputs: dict[str, np.ndarray]
    parameters: dict
    reference_parameters: dict
    # Extra scenarios of the ranked selectors: a suffix of the scenario id and
    # the registry extra reference (plsVarSel) used instead of r_reference.
    variant: str = ""
    extra_reference: str | None = None

    @property
    def id(self) -> str:
        rows, cols = self.inputs["X"].shape
        base = f"{self.method}/{self.registry_method}/selection-mask-v1/{rows}x{cols}/{self.seed}"
        return f"{base}/{self.variant}" if self.variant else base


def campaign_data(seed: int, rows: int, features: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, features))
    x[:, 1] += x[:, 0] * 0.5
    x[:, 5] -= x[:, 4] * 0.4
    y = (2.1 * x[:, 0] - 1.2 * x[:, 4] + 0.9 * x[:, 9] + 0.4 * rng.normal(size=rows))[
        :, None
    ]
    return x, y


def spectral_data(
    seed: int, rows: int = 40, features: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Three analyte bands, a strong interferent band, a sloped baseline and noise."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(0.0, 1.0, features)

    def band(centre: float, width: float) -> np.ndarray:
        return np.exp(-0.5 * ((axis - centre) / width) ** 2)

    conc = rng.uniform(0.0, 1.0, size=(rows, 3))
    interferent = rng.normal(size=rows) * 2.0
    baseline = rng.normal(size=(rows, 1)) * 0.3
    x = (
        conc[:, [0]] * band(0.2, 0.04)
        + conc[:, [1]] * band(0.5, 0.06)
        + conc[:, [2]] * band(0.75, 0.03)
        + interferent[:, None] * band(0.45, 0.10)
        + baseline * (1.0 + axis)
        + 0.01 * rng.normal(size=(rows, features))
    )
    y = conc[:, 0] + 0.5 * conc[:, 2] + 0.02 * rng.normal(size=rows)
    return x, y[:, None]


# Ranked selectors (VIP, coefficient, selectivity ratio) for 1..k components
# and on spectral data, against the registry R reference and plsVarSel
# (VIP, RC, target-projection SR on the centred X).
RANK_SCENARIOS = [
    ("campaign", 1089, campaign_data(1089, 48, 16), 1, 5),
    ("campaign", 1089, campaign_data(1089, 48, 16), 4, 5),
    ("campaign", 1193, campaign_data(1193, 58, 20), 3, 5),
    ("spectral", 7, spectral_data(7), 3, 10),
    ("spectral", 11, spectral_data(11), 5, 10),
]


def cases():
    for seed, rows, features in [(1089, 48, 16), (1193, 58, 20)]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(rows, features))
        x[:, 1] += x[:, 0] * 0.5
        x[:, 5] -= x[:, 4] * 0.4
        y = (
            2.1 * x[:, 0] - 1.2 * x[:, 4] + 0.9 * x[:, 9] + 0.4 * rng.normal(size=rows)
        )[:, None]
        fold_ids = np.minimum(np.arange(rows, dtype=np.int64) // (rows // 3), 2)
        for name, options in PROFILES.items():
            short = "variable_select" if name in RANKS else name.removesuffix("_select")
            method = (
                INTERVAL_SELECTOR_METHOD
                if name == "interval_select"
                else f"selection.{short}"
            )
            ref = {"n_components": 2, **options}
            params = {key: value for key, value in ref.items() if key != "fold"}
            if name in RANKS:
                params["rank_method"] = RANKS[name]
            if short == "uve":
                # The reference threshold has no padding to a minimum selection.
                params["min_features"] = 0
            inputs = {"X": x, "Y": y}
            if short not in NO_FOLDS:
                if method != INTERVAL_SELECTOR_METHOD:
                    params["cv"] = 3
                inputs["fold_ids"] = fold_ids
            yield Case(method, name, seed, inputs, params, ref)
            if name in RANKS:
                yield Case(
                    method, name, seed, inputs, params, ref, "plsVarSel", "plsvarsel"
                )
    for label, seed, (x, y), components, top_k in RANK_SCENARIOS:
        for name, rank in RANKS.items():
            ref = {"n_components": components, "top_k": top_k}
            params = {**ref, "rank_method": rank}
            for extra in (None, "plsvarsel"):
                variant = f"{label}/ncomp{components}" + ("/plsVarSel" if extra else "")
                yield Case(
                    "selection.variable_select",
                    name,
                    seed,
                    {"X": x, "Y": y},
                    params,
                    ref,
                    variant,
                    extra,
                )


def native_symbols(case: Case) -> list[str]:
    return INTERVAL_SYMBOLS if case.method == INTERVAL_SELECTOR_METHOD else SYMBOLS


def source_hashes() -> dict:
    paths = (Path(__file__).resolve(), SOURCE, Path(registry.__file__).resolve())
    return {
        path.relative_to(REPO).as_posix(): digest(path.read_bytes()) for path in paths
    }


def run_case(
    case: Case,
    out: Path,
    probe: Path,
    library: Path,
    revision: str,
    version: str,
    portable_sha: str,
    ref_versions: dict,
) -> dict:
    spec = registry.get_method(case.registry_method)
    factory = (
        dict(spec.extra_references)[case.extra_reference]
        if case.extra_reference
        else spec.r_reference
    )
    model = factory(**case.reference_parameters)
    if model is None:
        raise RuntimeError(
            f"{case.extra_reference} is not installed in the R environment"
        )
    scenario = {
        "id": case.id,
        "seed": case.seed,
        "generator": "numpy PCG64",
        "fit_scope": "calibration rows and recorded internal CV folds when required",
        "evaluation_scope": "fitted column-selection mask",
        "parameters": case.parameters,
        "reference_parameters": case.reference_parameters,
        "inputs": {
            name: store_array(out, values) for name, values in case.inputs.items()
        },
    }
    native = {
        "language": "C++",
        "kind": "standalone_c_abi",
        "symbols": native_symbols(case),
        "library_revision": revision,
        "library_sha256": portable_sha,
    }
    reference = {
        "language": "R",
        "kind": "external",
        "implementation": type(model).__name__,
        "library": "plsVarSel" if case.extra_reference else "pls",
        "versions": (
            {**ref_versions, "plsVarSel": registry.R_PACKAGE_VERSIONS.get("plsVarSel")}
            if case.extra_reference
            else ref_versions
        ),
    }
    row = {
        "method": case.method,
        "registry_id": case.registry_method,
        "operation": "fit_selected_indices",
        "scenario": scenario,
        "source_kind": "independent_reference",
        "canonical_reference": "reference",
        "operands": {"native_c_abi": native, "reference": reference},
    }
    x, y = case.inputs["X"], case.inputs["Y"]
    try:
        actual, elapsed = probe_transform(
            probe,
            library,
            revision,
            version,
            case.method,
            case.parameters,
            x,
            None,
            y,
            None,
            False,
            threads=1,
            role="selected_indices",
            fold_ids=case.inputs.get("fold_ids"),
        )
        native.update(
            status="measured",
            output=store_array(out, actual),
            fit_and_role_ms=elapsed,
        )
        if case.method != INTERVAL_SELECTOR_METHOD:
            native["short_index_buffer_status"] = "N4M_ERR_INVALID_ARGUMENT"
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return {
            **row,
            "status": "error",
            "reason": getattr(error, "stderr", None) or str(error),
        }
    try:
        model.fit(x, y)
        expected = model.predict(x)
        reference.update(status="measured", output=store_array(out, expected))
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        return {**row, "status": "error", "reason": str(error)}
    if actual.shape != expected.shape or not np.isin(expected, (0.0, 1.0)).all():
        return {
            **row,
            "status": "error",
            "reason": "Independent reference returned an invalid mask",
        }
    differences = int(np.count_nonzero(actual != expected))
    return {
        **row,
        "status": "pass" if differences == 0 else "divergence",
        "different_columns": differences,
        "comparisons": [
            {**EDGE, "status": "pass" if differences == 0 else "divergence"}
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    library = args.library.resolve()
    probe = find_probe(library)
    loaded, revision, version, *build = subprocess.check_output(
        [probe, "--identity"], text=True, timeout=30
    ).splitlines()
    git = ["git", "-C", str(REPO)]
    source_revision = subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True, timeout=30
    ).strip()
    if library != Path(loaded).resolve() or revision != source_revision:
        parser.error("The loaded build must identify the checkout revision")
    if registry.R_PACKAGE_VERSIONS.get("pls") != PLS_PIN:
        parser.error(f"The R reference environment requires pls {PLS_PIN}")
    r_version = subprocess.check_output(
        [registry.RSCRIPT, "--vanilla", "-e", "cat(as.character(getRversion()))"],
        text=True,
        env=registry.R_ENV,
        timeout=30,
    )
    portable_sha = digest(library.read_bytes())
    all_cases = list(cases())
    ref_versions = {"R": r_version, "pls": PLS_PIN}
    cells = [
        run_case(
            case,
            args.out,
            probe,
            library,
            revision,
            version,
            portable_sha,
            ref_versions,
        )
        for case in all_cases
    ]
    artifact = {
        "schema_version": 1,
        "profile": PROFILE,
        "release_sha": revision,
        "source_dirty": bool(
            subprocess.check_output([*git, "status", "--porcelain"], timeout=30)
        ),
        "source_sha256": source_hashes(),
        "native_build": {
            "version": version,
            "build_info": "\n".join(build).strip(),
            "threads": 1,
            "library": str(library),
            "library_sha256": portable_sha,
            "binary": str(probe),
            "binary_sha256": digest(probe.read_bytes()),
        },
        "cells": cells,
    }
    path = args.out / ARTIFACT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(path)
    return int(any(cell["status"] != "pass" for cell in cells))


if __name__ == "__main__":
    raise SystemExit(main())
