"""Deterministic calibration data and method settings for both timing arms."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from benchmarks.campaign.catalog.fixtures import REQUIRED

ROOT = Path(__file__).resolve().parents[3]
MODEL = json.loads((ROOT / "parity/reference_model.json").read_bytes())["methods"]

WIDTHS = {
    "aom_pop.linear_stack_compress": 2,
    "diagnostics.bh_adjust": 1,
    "diagnostics.classification_metrics": 1,
    "diagnostics.correlation_test": 1,
    "diagnostics.holm_adjust": 1,
    "diagnostics.paired_bootstrap": 2,
    "diagnostics.regression_metrics": 1,
    "diagnostics.regression_scores": 1,
    "model_selection.normalize_loss": 1,
    "model_selection.relative_gain": 2,
    "models.mixed.mixed_model": 2,
    "utilities.genomic.candidate_rank": 1,
    "utilities.genomic.pedigree": 2,
    "utilities.concentration_sampler": 1,
    "utilities.ragged_summary": 1,
}


class Data(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    axis: np.ndarray
    target: np.ndarray | None


# Keep nested searches small on both shapes.
SEARCHES = {
    "selection.cars": {
        "preset": "auswahl_0_9",
        "n_sample_runs": 10,
        "n_cars_runs": 3,
        "top_k": 3,
        "n_folds": 3,
    },
    "selection.enpls_fs": {"n_runs": 5, "max_components": 2},
    "selection.irf": {
        "n_iterations": 8,
        "n_components": 2,
        "initial_intervals": 3,
        "cv": 3,
        "preset": "auswahl_0_9_center",
    },
    "selection.iriv": {"preset": "libpls_1_95", "n_components": 1, "n_folds": 2},
    "selection.random_frog": {
        "n_iterations": 12,
        "n_components": 2,
        "cv": 5,
        "top_k": 3,
        "preset": "auswahl_0_9_center",
    },
    "selection.spa": {"m_max": 6, "validation_fold": 0},
    "selection.swpa_pls": {
        "preset": "plsvarsel",
        "n_runs": 10,
        "n_components": 2,
        "window_size": 10,
    },
    "selection.vip_spa": {"preset": "auswahl_0_9", "top_k": 3, "scale": False, "cv": 3},
    "selection.vissa": {
        "preset": "auswahl_0_9_center",
        "n_submodels": 20,
        "n_components": 2,
        "n_folds": 3,
        "max_iter": 3,
        "top_k": 3,
    },
}


SETTINGS = {
    "aom_pop.aom_chain_fixed_fit": {
        "op_kinds": [15],
        "param_offsets": [0, 1],
        "chain_params": [1.0],
        "head": "ridge",
        "param": 0.5,
        "scale_x": False,
        "scale_y": False,
    },
    "aom_pop.aom_ridge_classifier": {
        "op_kinds": [0, 15],
        "param_offsets": [0, 0, 1],
        "op_params": [1.0],
        "alpha_grid_size": 4,
    },
    "augmentation.random.random_x_op": {
        "op_kind": "add",
        "operator_range_min": -0.03,
        "operator_range_max": 0.03,
        "arithmetic": "float32",
    },
    "augmentation.splines.spline_smoothing": {"preset": "scipy_1_18_1"},
    "diagnostics.genomic.panel_stability": {"n_draws": 99},
    "diagnostics.hdbscan": {"preset": "hdbscan_generic"},
    "diagnostics.paired_bootstrap": {"n_resamples": 199},
    "diagnostics.preflight_noise_proxy": {"window_length": 7, "polyorder": 2},
    "filters.x_outlier": {"method": "robust_mahalanobis"},
    "models.ensembles.boosting_pls": {"n_estimators": 1, "learning_rate": 1.0},
    "models.genomic.gblup": {"relationship": "additive", "reml": True},
    "models.genomic.hybrid_gblup": {"reml": True, "max_iter": 150},
    "models.genomic.rkhs": {"gamma": 1.0, "reml": True},
    "models.genomic.two_stage": {
        "fixed": "~trial",
        "stage_variance": [0.6, 1.0],
        "variance": [1.4],
    },
    "models.mixed.mixed_model": {"fixed": "treatment", "random": "block", "reml": True},
    "models.local.lw_pls": {"lambda_in_similarity": 0.0},
    "models.neural.multibranch_regressor": {"epochs": 3},
    "models.multiblock.on_pls": {"preset": "onpls_0_0_1"},
    "models.pls.pls_canonical": {"preset": "scikit_learn_1_9_1"},
    "models.pls.pls_regression": {"n_components": 10},
    "models.regularized.ridge": {"alpha": 1.0, "scale_x": False},
    "models.regularized.ridge_pls": {
        "ridge_lambda": 0.0,
        "scale_x": False,
        "scale_y": False,
    },
    "models.regularized.robust_pls": {"preset": "chemometrics_1_4_4", "huber_k": 4.0},
    "models.specialized.ecr": {"preset": "libpls_1_95"},
    "models.specialized.missing_aware_nipals": {"preset": "mixomics"},
    "models.specialized.recursive": {
        "window_size": 16,
        "scale_x": False,
        "scale_y": False,
    },
    "models.transfer.di_pls": {"preset": "diplslib_2_5"},
    "models.transfer.pds": {"preset": "chemotools"},
    "preprocessing.alignment.icoshift_align": {"preset": "icoshift_octave"},
    "preprocessing.baselines.airpls": {"preset": "authors_m"},
    "preprocessing.baselines.rolling_ball": {
        "smooth_half_window": 5,
        "preset": "liland_2010",
    },
    "preprocessing.derivatives.savitzky_golay": {"window_length": 11},
    "preprocessing.scaling.normalize": {"feature_min": 0.0, "feature_max": 1.0},
    "preprocessing.scatter.local_snv": {"preset": "psnv"},
    "preprocessing.scatter.piecewise_snv": {"segments": 3, "preset": "psnv"},
    "selection.uve": {"preset": "plsvarsel", "min_features": -1},
    "selection.ga": {"preset": "plsvarsel"},
    "selection.genomic.ld_prune": {"window_size": 50, "threshold": 0.8},
    "selection.genomic.marker_qc": {
        "min_maf": 0.1,
        "max_missing": 0.0,
        "min_hwe": 0.01,
    },
    "selection.ipw": {"preset": "plsvarsel"},
    "selection.t2": {"alpha_thresholds": [0.2, 0.15, 0.1, 0.05]},
    "splitters.kennard_stone": {"test_size": 0.25},
    "utilities.concentration_sampler": {"n_samples": 20},
    "utilities.genomic.candidate_rank": {"cutoff": 5},
    "utilities.genomic.single_step": {"weight": 0.0, "align": False},
    "utilities.transfer_metrics": {"paired": True},
}


def _breeding(method: str, n: int, p: int, rng: np.random.Generator) -> Data:
    row = np.arange(n)
    axis = np.arange(p) // 100
    labels, groups = row % 5, row // 10
    target = None
    if method == "models.mixed.mixed_model":
        x = np.column_stack((labels, groups)).astype(float)
        y = 2 + labels / 2 + rng.normal(size=groups[-1] + 1)[groups]
    elif method == "utilities.genomic.candidate_rank":
        groups = row // 50
        x = rng.normal(size=(n, 1)).round(1)
        y = x[:, 0]
    elif method == "utilities.genomic.inbred_parents":
        # Disjoint 4 by 5 mating designs keep exact enumeration feasible.
        labels = row // 5
        groups = 5 * (row // 20) + row % 5
        a = rng.binomial(1, 0.45, (labels.max() + 1, p))
        b = rng.binomial(1, 0.45, (groups.max() + 1, p))
        x = (a[labels] + b[groups]).astype(float)
        x[:, 0] = 1  # Both parental orientations fit.
        x[0, 1], x[1, 1] = 0, 2  # Conflicting calls for one mother.
        y = x[:, 0]
    elif method == "utilities.genomic.parent_probabilities":
        # Disjoint 2 by 3 mating designs of heterozygous parents.
        labels = row // 3
        groups = 3 * (row // 6) + row % 3
        a = rng.binomial(2, 0.4, (labels.max() + 1, p))
        b = rng.binomial(2, 0.4, (groups.max() + 1, p))
        x = rng.binomial(1, a[labels] / 2) + rng.binomial(1, b[groups] / 2)
        x = x.astype(float)
        y = x[:, 0]
    elif method in ("utilities.genomic.pedigree", "utilities.genomic.single_step"):
        # One fifth founders. Codes count from one, zero is an unknown parent.
        founders = max(4, n // 5)
        labels, groups = np.zeros((2, n), int)
        x = rng.binomial(2, 0.4, (n, p)).astype(float)
        for i in range(founders, n):
            labels[i], groups[i] = 1 + rng.integers(i, size=2)
            x[i] = rng.binomial(1, x[labels[i] - 1] / 2)
            x[i] += rng.binomial(1, x[groups[i] - 1] / 2)
        if method == "utilities.genomic.pedigree":
            x = np.column_stack((labels, groups)).astype(float)
        y = x[:, 0]
    elif method == "models.genomic.hybrid_gblup":
        # Reserve the diagonal for prediction. Every parent occurs in training.
        k = min(12, max(3, int(np.sqrt(n // 4))))
        a, b = 2.0 * rng.binomial(1, 0.45, (2, k, p // 2))
        labels = row % k
        groups = (labels + 1 + row // k % (k - 1)) % k
        x = np.c_[a[labels], b[groups]]
        target = np.c_[a, b]
        y = 2 + a[labels, 0] + b[groups, 1] + (a[labels, 2] - 1) * (b[groups, 3] - 1)
    else:
        if method in ("models.genomic.gblup", "models.genomic.rkhs"):
            groups = row % min(250, n // 2)
            target = rng.binomial(2, 0.4, (20, p)).astype(float)
        elif method == "models.genomic.two_stage":
            trials = 5 if n >= 1000 else 2
            count = min(100, n // (2 * trials))
            groups, labels = row % count, row // count % trials
        else:
            groups = row
        x = rng.binomial(2, 0.4, (groups.max() + 1, p)).astype(float)[groups]
        y = x[:, 0] - 1.5 * x[:, 2]
        if method == "models.genomic.two_stage":
            y += labels + rng.normal(size=(n + count - 1) // count)[row // count]
        if method == "selection.genomic.marker_qc":
            x[:, ::20] = 2 * (row % 2)[:, None]
            x[:, 1::20] = 0
            x[0, 1::20] = 1
        if method == "selection.genomic.ld_prune":
            for j in range(2, p, 10):
                x[:, j - 1] = x[:, j - 2]
                x[:, j] = 2 - x[:, j - 2]
    y = y + rng.normal(0, 0.7, n)
    return Data(x, y, labels, groups, axis, target)


def _relationships(data: Data) -> dict:
    """Pedigree relationship of all rows and a genomic one of every third row."""
    n, p = data.x.shape
    A = np.zeros((n, n))
    for i, (mother, father) in enumerate(zip(data.labels, data.groups, strict=True)):
        A[i, i] = 1
        if mother:
            A[i, :i] = (A[mother - 1, :i] + A[father - 1, :i]) / 2
            A[:i, i] = A[i, :i]
            A[i, i] += A[mother - 1, father - 1] / 2
    z = data.x[::3] - data.x.mean(0)
    G = z @ z.T / (z.var(0).sum() or 1) + 0.1 * np.eye(len(z))
    ids = np.arange(n).astype(str)
    return {"A": (ids.tolist(), A), "G": (ids[::3].tolist(), G)}


def _panels(data: Data) -> tuple[np.ndarray, dict]:
    # Select markers in two independent halves, then shuffle within chromosome and MAF.
    x, y, _, _, chrom, _ = data
    freq = x.mean(0) / 2
    bins = (np.minimum(freq, 1 - freq) * 10).astype(int)
    panels = np.zeros((2, x.shape[1]))
    for i in range(2):
        trait = y[i::2]
        score = np.abs((trait - trait.mean()) @ x[i::2])
        panels[i, score.argsort()[-max(1, x.shape[1] // 10) :]] = 1
    rng = np.random.default_rng(375)
    count = SETTINGS["diagnostics.genomic.panel_stability"]["n_draws"]
    draws = np.empty((count, *panels.shape))
    strata = 10 * chrom + bins
    for s in np.unique(strata):
        cols = np.flatnonzero(strata == s)
        draws[:, :, cols] = rng.permuted(
            np.broadcast_to(panels[:, cols], (count, 2, len(cols))), axis=2
        )
    return panels, {
        "factors": {"chromosome": chrom.astype(str), "maf_bin": bins.astype(str)},
        "X_target": draws.reshape(-1, x.shape[1]),
    }


def prepare(method: str, n: int, p: int) -> Data:
    p = WIDTHS.get(method, p)

    rng = np.random.default_rng(0)
    if ".genomic." in method or method == "models.mixed.mixed_model":
        return _breeding(method, n, p, rng)
    x = (
        rng.normal(size=(n, p))
        if method
        in (
            "models.pls.pls_regression",
            "models.regularized.ridge",
            "preprocessing.scatter.snv",
            "preprocessing.derivatives.savitzky_golay",
        )
        else rng.uniform(0.1, 0.9, (n, p))
    )
    y = x[:, :3].sum(1) + rng.normal(size=n)
    labels = (y > np.median(y)).astype(np.int32)
    groups = (np.arange(n) // 4 % 2).astype(np.int32)
    axis = np.arange(p, dtype=float) + 900
    if method == "diagnostics.model_comparison":
        x = (
            0.5
            + rng.normal(0, 0.1, (n, 1))
            + rng.normal(0, 0.05, (n, p))
            + np.linspace(0, 0.01, p)
        ).round(3)
    if method == "diagnostics.classification_metrics":
        x = (np.arange(n) % 3).astype(float)[:, None].copy()
        y = (x[:, 0] + (np.arange(n) % 5 == 0)) % 3
    if method in ("model_selection.normalize_loss", "models.heads.pls_cox"):
        y = np.abs(y) + 0.1
    if method == "models.heads.pls_cox":
        y = np.column_stack((y, labels))
    if method in (
        "models.multiblock.o2pls",
        "models.pls.pls_canonical",
        "models.pls.pls_svd",
    ):
        y = np.column_stack((y, x[:, :3] + rng.normal(size=(n, 3))))
    if method == "diagnostics.factor_association_exact" and n > 18:
        labels = (np.arange(n) == 0).astype(np.int32)
    if method in (
        "diagnostics.preflight_repeatability",
        "diagnostics.variance_components",
        "model_selection.mixed_effects",
        "splitters.binned_strat_group_kfold",
        "splitters.spxy_g_fold",
    ):
        groups = np.arange(n) // 5
    if method in (
        "models.classification.opls_da",
        "models.classification.pls_da",
        "models.classification.pls_lda",
        "models.classification.pls_logistic",
        "models.classification.pls_qda",
        "models.sparse.sparse_pls_da",
        "aom_pop.aom_pls_da",
        "aom_pop.aom_ridge_classifier",
    ):
        y = labels
    other = (
        0.93 * x + 0.02 + rng.normal(0, 0.01, x.shape)
        if method
        in (
            "diagnostics.pca_monitor",
            "diagnostics.pca_reference_qc",
            "diagnostics.pls_monitoring",
            "models.local.local_ridge",
            "models.pls.dynamic_pls",
            "models.transfer.di_pls",
            "models.transfer.ds",
            "models.transfer.pds",
            "preprocessing.baselines.saps",
            "preprocessing.scatter.local_centering",
            "preprocessing.transfer.direct_standardization",
            "preprocessing.transfer.piecewise_direct_standardization",
            "preprocessing.transfer.robust_direct_standardization",
            "utilities.transfer_choice",
            "utilities.transfer_metrics",
        )
        else None
    )
    if (
        method
        in (
            "diagnostics.spectral_events_qc",
            "diagnostics.spectral_population_events_qc",
        )
        and p > 14
    ):
        x[0, 14] += 0.8
    if method == "diagnostics.paired_distances":
        y = rng.normal(size=x.shape)
    if method == "diagnostics.repetition_spread":
        groups = np.arange(n) // 4
    return Data(x, y, labels, groups, axis, other)


@cache
def manifest() -> dict:
    from n4m import roles

    return {entry["method_id"]: entry for entry in roles.manifest()["methods"]}


def _aom_options(method: str, n: int, params: dict, kwargs: dict) -> None:
    if method in (
        "aom_pop.aom_chain_screen_refit",
        "aom_pop.aom_staged_chain_campaign",
    ):
        params.update(
            chain_offsets=[0, 1, 2],
            op_kinds=[0, 15],
            param_offsets=[0, 0, 1],
            chain_params=[1.0],
            ridge_lambdas=[0.1, 10.0],
            scale_x=False,
            scale_y=False,
            top_k=2,
            refit_per_head_top_k=1,
        )
    if method in ("aom_pop.aom_pls_da", "aom_pop.aom_ridge_classifier"):
        kwargs["fold_ids"] = np.arange(n) % 5
    if method in (
        "aom_pop.aom_chain_scores",
        "aom_pop.aom_chain_sweep",
        "aom_pop.aom_pls_superblock",
        "aom_pop.calibration",
        "aom_pop.ridge_global",
        "aom_pop.ridge_superblock",
    ):
        kwargs["fold_ids"] = np.arange(n) % 3
        params["cv"] = 3
        if method == "aom_pop.calibration":
            params.update(head="ridge", branches=[0], alphas=[0.125, 1.0])
        else:
            params.update(op_kinds=[0, 15], param_offsets=[0, 0, 1], op_params=[1.0])
            if method in ("aom_pop.aom_chain_scores", "aom_pop.aom_chain_sweep"):
                params.update(
                    chain_offsets=[0, 1, 2], chain_params=params.pop("op_params")
                )
            if method == "aom_pop.aom_pls_superblock":
                params.update(pls_components=[1], block_scaling="none")
            elif method == "aom_pop.ridge_superblock":
                params.update(alphas=[0.125, 1.0], block_scaling="none")
            else:
                params.update(scale_x=False, scale_y=False, ridge_lambdas=[0.125, 1.0])


def options(method: str, data: Data) -> tuple[dict, dict]:
    x, _, labels, groups, axis, target_domain = data
    n, p = x.shape
    spec = manifest().get(method, {})
    params = {
        t["name"]: REQUIRED[t["name"]] for t in spec.get("params", []) if t["required"]
    }
    params.update(SETTINGS.get(method, {}))
    inputs = {
        "labels": labels,
        "groups": groups,
        "axis": axis,
        "target_domain": target_domain,
        "blocks": [p // 2, p - p // 2],
        "fold_ids": np.arange(n) % 5,
        "feature_groups": np.arange(p) // 10,
    }
    kwargs = {
        ("X_target" if f == "target_domain" else f): inputs[f]
        for f, req in spec.get("inputs", {}).items()
        if req == "required"
        and f != "y"
        and (f != "labels" or spec["roles"] == ["generic"])
    }
    if method == "diagnostics.model_comparison":
        params.update(test="friedman", posthoc="nemenyi" if p <= 200 else "holm")
        if p > 200:
            params["control"] = 0
    if method == "preprocessing.feature_selection.spectral_descriptors":
        kwargs["axis"] = axis
    if method == "selection.genomic.ld_prune":
        kwargs["feature_groups"] = axis
    if method in ("models.genomic.gblup", "models.genomic.rkhs"):
        kwargs["groups"] = groups
    if method == "models.mixed.mixed_model":
        kwargs["factors"] = {
            "treatment": labels.astype(str),
            "block": groups.astype(str),
        }
    if method == "utilities.genomic.pedigree":
        ids = np.arange(n + 1).astype(str)
        kwargs["factors"] = {
            "id": ids[1:],
            "mother": ids[labels],
            "father": ids[groups],
        }
    if method == "utilities.genomic.single_step":
        kwargs["kernels"] = _relationships(data)
    if method in (
        "models.genomic.hybrid_gblup",
        "utilities.genomic.inbred_parents",
        "utilities.genomic.parent_probabilities",
    ):
        kwargs["factors"] = {
            "mother": np.char.add("m", labels.astype(str)),
            "father": np.char.add("f", groups.astype(str)),
        }
    if method == "models.genomic.two_stage":
        blocks = np.arange(n) // ((groups.max() + 1) * (labels.max() + 1))
        kwargs["factors"] = {
            "genotype": groups.astype(str),
            "trial": labels.astype(str),
            "block": blocks.astype(str),
        }
        kwargs["sample_weight"] = np.linspace(0.25, 2, n)
    if method == "utilities.genomic.candidate_rank":
        kwargs["factors"] = {
            "id": np.arange(n).astype(str),
            "group": groups.astype(str),
        }
    if method.startswith("aom_pop."):
        _aom_options(method, n, params, kwargs)
    if method == "augmentation.drift.linear_drift":
        slope = 0.1 / max(1, p - 1)
        params.update(slope_min=-slope, slope_max=slope)
    if method == "augmentation.drift.poly_drift":
        params.update(coeff_min=[-0.05] * 4, coeff_max=[0.05] * 4)
    if method in (
        "diagnostics.correlation_test",
        "diagnostics.energy_distance",
        "diagnostics.permanova",
        "diagnostics.permdisp",
    ):
        params.update(n_permutations=19)
    if method == "diagnostics.permdisp":
        params.update(preset="vegan_2_7_3")
    if method == "models.regularized.weighted_pls":
        kwargs["sample_weight"] = np.linspace(1.0, 2.0, n)

    if method == "models.specialized.tensor_pls":
        params.update(mode_j=10, mode_k=p // 10)
    if method == "preprocessing.orthogonalization.epo":
        params.update(differences="groups")
        kwargs.update(groups=groups)
    if method == "preprocessing.resampling.crop":
        params.update(end=p - 1)
    if method == "preprocessing.resampling.resample_transformer":
        params.update(num_samples=p // 2)
    if method == "preprocessing.signal_conversion.component_mixture":
        params.update(
            wavelengths=axis.tolist(),
            band_centers=axis.tolist(),
            band_sigmas=[4.0] * p,
            band_amplitudes=[1.0] * p,
            band_components=list(range(p)),
        )
    if method == "preprocessing.signal_conversion.reflectance_from_references":
        params.update(white_reference=[1.0] * p)
    if method == "selection.interval_select":
        kwargs.update(fold_ids=np.arange(n) % 3)
    if method == "utilities.ragged_summary":
        params.update(offsets=[0, n // 4, n // 2, n])
    if method == "utilities.target_sampler":
        params.update(coefficients=[1.0] * p)
    if method in (
        "augmentation.wavelength.local_warp",
        "augmentation.wavelength.wavelength_shift",
        "augmentation.wavelength.wavelength_stretch",
    ):
        params.update(distribution="normal")

    if method == "filters.correlation":
        params.update(top_k=min(5, p))
    if method == "filters.composite" and p >= n:
        params.update(leverage_n_components=5)
    if method == "filters.high_leverage" and p >= n:
        params.update(n_components=5)
    params.update(SEARCHES.get(method, {}))
    if method == "selection.spa":
        kwargs.update(fold_ids=((np.arange(n) * 5) // n).astype(np.int32))
    if method in ("preprocessing.scatter.snv", "preprocessing.scatter.weighted_snv"):
        params.update(ddof=1)
    if method == "preprocessing.scatter.localized_msc":
        params.update(window_size=5, reference=x.mean(0).tolist(), preset="psnv")
    if method == "preprocessing.scatter.piecewise_msc":
        params.update(segments=3, reference=x.mean(0).tolist())
    return params, kwargs


def mixed_network(
    structure: str,
    genotypes: int = 300,
    trials: int = 6,
    replicates: int = 3,
    *,
    related: bool = False,
) -> Callable:
    """Time the existing mixed model role on a common balanced network."""
    rng = np.random.default_rng(42)
    group, trial, _ = np.indices((genotypes, trials, replicates)).reshape(3, -1)
    effects = rng.normal(size=(genotypes, trials))
    y = (
        effects[group, 0] * (1 + trial * 0.15)
        + effects[group, 1] * (1 - trial * 0.2)
        + effects[group, trial] * 0.4
        + trial
        + rng.normal(0, 0.6, len(group))
    )
    data = Data(
        np.column_stack((trial, group)).astype(float),
        y,
        trial,
        group,
        np.zeros(2, int),
        None,
    )
    kernel = None
    if related:
        ids = np.arange(genotypes)
        kernel = (ids.astype(str).tolist(), 0.6 ** np.abs(ids[:, None] - ids))
    return native(
        "models.mixed.mixed_model", data, mixed_structure=structure, mixed_kernel=kernel
    )


def native(
    method: str,
    data: Data,
    *,
    mixed_structure: str | None = None,
    mixed_kernel: tuple[list[str], np.ndarray] | None = None,
) -> Callable[[], object]:
    from n4m import component_analysis as ca
    from n4m import ensemble, explain, roles

    x, y, _, groups, _, _ = data
    p = x.shape[1]
    if method == "aom_pop.linear_ridge_stack":
        return lambda: (
            ensemble.LinearRidgeStackRegressor(
                alphas=[0.1, 10.0], meta_alphas=[0.1, 10.0]
            )
            .fit(x, y)
            .predict(x)
        )
    if method == "models.ensembles.moment_stack":
        return lambda: (
            ensemble.MomentStack(
                base_models=("ridge", "pls"), cv=3, pls_components=[1, 2]
            )
            .fit(x, y)
            .predict(x)
        )
    if method == "diagnostics.explain.linear_shap":
        coef = np.ones(p)
        return lambda: explain.linear_shap(x, coef, reference=x[0])
    if method == "diagnostics.explain.model_agnostic" and p <= 5:
        return lambda: explain.explain(
            lambda z: z[:, 0], x, background=x[:2], method="exact_shap"
        )
    if method == "diagnostics.explain.model_agnostic":
        return lambda: explain.explain(
            lambda z: z[:, 0],
            x,
            background=x[:2],
            feature_group=np.arange(p) % 4,
            n_groups=4,
            n_permutations=4,
            seed=1,
        )
    if method == "diagnostics.explain.tree_shap":
        tree = explain.TreeEnsemble(
            tree_offsets=[0, 3],
            feature=[0, -1, -1],
            threshold=[0.5, 0, 0],
            left=[1, -1, -1],
            right=[2, -1, -1],
            default_left=[1, 0, 0],
            cover=[8.0, 4.0, 4.0],
            value=[0.0, 1.0, 3.0],
            n_outputs=1,
        )
        return lambda: explain.tree_shap(x, tree)
    if method == "diagnostics.preflight_qualification":
        from n4m.metrics.preflight import nearest_neighbors

        return lambda: nearest_neighbors(x, x[:4], 2)
    if method == "model_selection.fanova":
        return lambda: ca.fanova(
            x,
            y,
            [0] * p,
            [[0.0, 1.0]] * p,
            n_trees=12,
            max_depth=8,
            seed=42,
            max_order=1,
        )
    if method == "model_selection.mixed_effects":
        return lambda: ca.mixed_effects(x, y, groups[:, None])
    spec = manifest()[method]
    role = spec["roles"][-1]
    params, kwargs = options(method, data)
    cls = roles.method_class(method)
    if method == "diagnostics.genomic.panel_stability":
        x, kwargs = _panels(data)
    if method == "models.mixed.mixed_model":
        if mixed_structure is not None:
            params["random"] = mixed_structure + (
                ":block" if mixed_kernel is None else ":vm(block,K)"
            )
            if mixed_kernel is not None:
                kwargs["kernels"] = {"K": mixed_kernel}
            return lambda: cls(**params).fit(y=y, **kwargs).fit_result_
        return lambda: cls(**params).fit(y=y, **kwargs).fit_result_["variance"]
    target = (
        y
        if spec["inputs"]["y"] == "required"
        or role == "classifier"
        or method == "preprocessing.orthogonalization.epo"
        else None
    )

    def run():
        op = cls(**params)
        if role in ("generic", "augmenter"):
            return op.run(x if spec.get("x_required", True) else None, target, **kwargs)
        if role == "splitter":
            return list(op.split(x, target, **kwargs))
        op.fit(x, target, **kwargs)
        if method.startswith("selection.genomic."):
            return op.selected_indices_
        if method == "models.genomic.two_stage":
            query = op.query(
                "predict", X=x, factors={"trial": kwargs["factors"]["trial"]}
            )
            return query["mean"], query["pev"]
        if method == "models.genomic.hybrid_gblup":
            return op.fit_result_["variance"], op.predict(data.target)
        if method in ("models.genomic.gblup", "models.genomic.rkhs"):
            return op.predict(data.target)
        if role == "sample_filter":
            return op.get_mask(x, target)
        if role in ("transformer", "selector"):
            return op.transform(x)
        return op.predict(x)

    return run


# Some published comparisons cover a different domain from the primary.
SECONDARY = {
    "augmentation.wavelength.local_warp": "python-local-warp-normal-law",
    "augmentation.wavelength.wavelength_shift": "python-wavelength-shift-normal-law",
    "augmentation.wavelength.wavelength_stretch": "python-wavelength-stretch-normal-law",
    "diagnostics.regression_metrics": "r-caret-postresample",
    "models.ensembles.boosting_pls": "r-pls-simpls-single-stage",
    "models.regularized.ridge_pls": "r-pls-simpls-ridge-zero",
    "models.specialized.recursive": "r-pls-simpls-window",
    "models.specialized.tensor_pls": "python-tensorly-cp-plsr",
    "preprocessing.scatter.vsn": "python-nirapi-vsn",
    "preprocessing.scatter.weighted_snv": "r-prospectr-snv",
    "selection.cars": "python-auswahl-cars",
    "selection.ga": "r-plsvarsel-ga",
    "selection.irf": "python-auswahl-intervalrandomfrog",
    "selection.random_frog": "python-auswahl-randomfrog",
    "selection.vissa": "python-auswahl-vissa",
    "splitters.kmeans": "python-lloyd-representatives",
}


def reference_spec(method: str) -> dict | None:
    entry = MODEL[method]
    if method in SECONDARY:
        return next(r for r in entry["secondaries"] if r["id"] == SECONDARY[method])
    return entry["primary"]


PACKAGES = {
    "diagnostics.paired_distances": "scipy",
    "diagnostics.repetition_spread": "scipy",
    "preprocessing.feature_selection.spectral_descriptors": "scipy",
    "preprocessing.feature_selection.umap": "umap-learn",
    "aom_pop.aom_chain_fixed_fit": "scikit-learn",
    "aom_pop.aom_chain_scores": "scikit-learn",
    "aom_pop.aom_chain_sweep": "scikit-learn",
    "aom_pop.aom_pls_da": "scikit-learn",
    "aom_pop.aom_pls_superblock": "scikit-learn",
    "aom_pop.aom_ridge_classifier": "scikit-learn",
    "aom_pop.calibration": "scikit-learn",
    "aom_pop.linear_ridge_grid": "numpy",
    "aom_pop.linear_stack_compress": "numpy",
    "aom_pop.ridge_global": "scikit-learn",
    "aom_pop.ridge_superblock": "scikit-learn",
    "augmentation.drift.linear_drift": "chemotools",
    "augmentation.drift.poly_drift": "chemotools",
    "augmentation.mixup.mixup": "keras",
    "augmentation.noise.detector_noise": "numpy",
    "augmentation.noise.multiplicative_noise": "time_series_augmentation",
    "augmentation.random.random_x_op": "imgaug",
    "augmentation.scattering.instrument_broaden": "scipy",
    "augmentation.scattering.scatter_sim_msc": "chemotools",
    "augmentation.spectral.channel_dropout": "albumentations",
    "augmentation.spectral.gauss_jitter": "torchvision",
    "augmentation.spectral.unsharp_mask": "scikit-image",
    "augmentation.splines.spline_smoothing": "scipy",
    "augmentation.wavelength.local_warp": "numpy",
    "augmentation.wavelength.wavelength_shift": "numpy",
    "augmentation.wavelength.wavelength_stretch": "numpy",
    "diagnostics.adjusted_rand_index": "scikit-learn",
    "diagnostics.approximate_press": "pls",
    "diagnostics.bh_adjust": "stats",
    "diagnostics.classification_metrics": "scikit-learn",
    "diagnostics.cluster_jaccard_matrix": "OTclust",
    "diagnostics.correlation_test": "scipy",
    "diagnostics.energy_distance": "energy",
    "diagnostics.explain.linear_shap": "shap",
    "diagnostics.explain.model_agnostic": "shap",
    "diagnostics.explain.tree_shap": "shap",
    "diagnostics.factor_association_exact": "scipy",
    "diagnostics.genomic.panel_stability": "scipy",
    "diagnostics.group_means": "pandas",
    "diagnostics.hdbscan": "hdbscan",
    "diagnostics.holm_adjust": "stats",
    "diagnostics.linear_sum_assignment": "scipy",
    "diagnostics.local_density": "dbscan",
    "diagnostics.model_comparison": "scipy",
    "diagnostics.model_selection": "caret",
    "diagnostics.paired_bootstrap": "scipy",
    "diagnostics.pca_monitor": "mdatools",
    "diagnostics.pca_reference_qc": "mdatools",
    "diagnostics.permanova": "vegan",
    "diagnostics.permdisp": "vegan",
    "diagnostics.pls_diagnostics": "mdatools",
    "diagnostics.pls_monitoring": "mdatools",
    "diagnostics.preflight_pca": "scikit-learn",
    "diagnostics.preflight_repeatability": "numpy",
    "diagnostics.preflight_snv": "scipy",
    "diagnostics.preflight_noise_proxy": "scipy",
    "diagnostics.preflight_factor_association": "scipy",
    "diagnostics.preflight_qualification": "scipy",
    "diagnostics.regression_metrics": "caret",
    "diagnostics.regression_scores": "modelskill",
    "diagnostics.spectral_events_qc": "numpy",
    "diagnostics.spectral_noise_proxy": "numpy",
    "diagnostics.spectral_population_events_qc": "numpy",
    "diagnostics.spectral_reference_qc": "numpy",
    "diagnostics.variance_components": "VCA",
    "filters.composite": "numpy",
    "filters.correlation": "scikit-learn",
    "filters.high_leverage": "numpy",
    "filters.spectral_quality": "numpy",
    "filters.variance": "scikit-learn",
    "filters.x_outlier": "robustbase",
    "filters.y_outlier": "feature-engine",
    "model_selection.fanova": "fanova",
    "model_selection.mixed_effects": "lme4",
    "model_selection.normalize_loss": "numpy",
    "model_selection.ranking": "agricolae",
    "model_selection.relative_gain": "statsmodels",
    "models.classification.opls_da": "ropls",
    "models.classification.pls_da": "ropls",
    "models.classification.pls_lda": "rchemo",
    "models.classification.pls_logistic": "scikit-learn",
    "models.classification.pls_qda": "rchemo",
    "models.ensembles.bagging_pls": "scikit-learn",
    "models.ensembles.boosting_pls": "pls",
    "models.ensembles.componentwise_boosting": "mboost",
    "models.ensembles.random_subspace_pls": "scikit-learn",
    "models.genomic.gblup": "rrBLUP",
    "models.genomic.hybrid_gblup": "sommer",
    "models.genomic.rkhs": "rrBLUP",
    "models.genomic.two_stage": "numpy",
    "models.heads.pls_cox": "plsRcox",
    "models.heads.pls_glm": "plsRglm",
    "models.local.local_ridge": "numpy",
    "models.local.lw_pls": "lwpls",
    "models.mixed.mixed_model": "lme4",
    "models.multiblock.mb_pls": "MBAnalysis",
    "models.multiblock.mb_pls_standardized_simpls": "MBAnalysis",
    "models.multiblock.o2pls": "OmicsPLS",
    "models.multiblock.on_pls": "OnPLS",
    "models.multiblock.rosa": "multiblock",
    "models.multiblock.so_pls": "multiblock",
    "models.pls.cppls": "pls",
    "models.pls.kernel": "rchemo",
    "models.pls.kernel_rosipal_trejo": "rchemo",
    "models.pls.dynamic_pls": "trendfitter",
    "models.pls.kopls": "ml-pls",
    "models.pls.opls": "ropls",
    "models.pls.pcr": "pls",
    "models.pls.pls_canonical": "scikit-learn",
    "models.pls.pls_fit_simple": "mdatools",
    "models.pls.pls_regression": "pls",
    "models.pls.pls_svd": "scikit-learn",
    "models.regularized.continuum_regression": "JICO",
    "models.regularized.ridge": "scikit-learn",
    "models.regularized.ridge_pls": "pls",
    "models.regularized.robust_pls": "chemometrics",
    "models.regularized.weighted_pls": "ikpls",
    "models.sparse.group_sparse_pls": "sgPLS",
    "models.sparse.sparse_pls_da": "spls",
    "models.sparse.sparse_simpls": "spls",
    "models.specialized.ecr": "libPLS",
    "models.specialized.gpr_pls": "scikit-learn",
    "models.specialized.koopman_pls": "pydmd",
    "models.specialized.missing_aware_nipals": "mixOmics",
    "models.specialized.exponential_pls": "ikpls",
    "models.specialized.recursive": "pls",
    "models.specialized.tensor_pls": "tensorly",
    "models.transfer.di_pls": "diPLSlib",
    "models.transfer.ds": "chemotools",
    "models.transfer.pds": "chemotools",
    "preprocessing.alignment.cow_align": "WarpingTB",
    "preprocessing.alignment.dtw_align": "dtaidistance",
    "preprocessing.alignment.icoshift_align": "icoshift",
    "preprocessing.alignment.xcorr_align": "scipy",
    "preprocessing.baselines.airpls": "airPLS",
    "preprocessing.baselines.arpls": "pybaselines",
    "preprocessing.baselines.asls": "pybaselines",
    "preprocessing.baselines.beads": "pybaselines",
    "preprocessing.baselines.detrend": "scipy",
    "preprocessing.baselines.iasls": "pybaselines",
    "preprocessing.baselines.imodpoly": "pybaselines",
    "preprocessing.baselines.modpoly": "baseline",
    "preprocessing.baselines.rolling_ball": "baseline",
    "preprocessing.baselines.saps": "scikit-learn",
    "preprocessing.baselines.snip": "pybaselines",
    "preprocessing.derivatives.derivate": "numpy",
    "preprocessing.derivatives.first_derivative": "numpy",
    "preprocessing.derivatives.norris_williams": "chemotools",
    "preprocessing.derivatives.savitzky_golay": "scipy",
    "preprocessing.derivatives.second_derivative": "prospectr",
    "preprocessing.feature_selection.flexible_pca": "scikit-learn",
    "preprocessing.feature_selection.flexible_svd": "scikit-learn",
    "preprocessing.feature_selection.spectral_encoding": "scikit-learn",
    "preprocessing.orthogonalization.epo": "chemotools",
    "preprocessing.orthogonalization.osc": "pyopls",
    "preprocessing.resampling.axis_unit_conversion": "astropy",
    "preprocessing.resampling.crop": "numpy",
    "preprocessing.resampling.kbins_discretizer": "scikit-learn",
    "preprocessing.resampling.range_discretizer": "numpy",
    "preprocessing.resampling.resample_transformer": "scipy",
    "preprocessing.resampling.resampler": "scipy",
    "preprocessing.scaling.baseline": "scikit-learn",
    "preprocessing.scaling.block_rms": "numpy",
    "preprocessing.scaling.log_transform": "numpy",
    "preprocessing.scaling.normalize": "scikit-learn",
    "preprocessing.scaling.row_l2_normalize": "scikit-learn",
    "preprocessing.scaling.simple_scale": "scikit-learn",
    "preprocessing.scaling.standard_scale": "scikit-learn",
    "preprocessing.scatter.area_normalization": "mdatools",
    "preprocessing.scatter.correlation_weighted_snv": "numpy",
    "preprocessing.scatter.emsc": "EMSC",
    "preprocessing.scatter.local_centering": "numpy",
    "preprocessing.scatter.local_snv": "PSNV",
    "preprocessing.scatter.localized_msc": "PSNV",
    "preprocessing.scatter.msc": "prospectr",
    "preprocessing.scatter.piecewise_msc": "PSNV",
    "preprocessing.scatter.piecewise_snv": "PSNV",
    "preprocessing.scatter.robust_snv": "mioXpektron",
    "preprocessing.scatter.snv": "prospectr",
    "preprocessing.scatter.vsn": "nirapi",
    "preprocessing.scatter.weighted_snv": "prospectr",
    "preprocessing.signal_conversion.component_mixture": "scipy",
    "preprocessing.signal_conversion.fraction_to_percent": "astropy",
    "preprocessing.signal_conversion.from_absorbance": "chemotools",
    "preprocessing.signal_conversion.from_kubelka_munk": "color-matching-ml",
    "preprocessing.signal_conversion.kubelka_munk": "mdatools",
    "preprocessing.signal_conversion.percent_to_fraction": "astropy",
    "preprocessing.signal_conversion.reflectance_from_references": "plantcv",
    "preprocessing.signal_conversion.splice_correction": "specdal",
    "preprocessing.signal_conversion.to_absorbance": "chemotools",
    "preprocessing.signal_conversion.to_atr": "tmm",
    "preprocessing.smoothing.gaussian": "scipy",
    "preprocessing.specialized.fck_static": "scipy",
    "preprocessing.transfer.direct_standardization": "specProc",
    "preprocessing.transfer.piecewise_direct_standardization": "specProc",
    "preprocessing.transfer.robust_direct_standardization": "scikit-learn",
    "preprocessing.transfer.slope_bias": "specProc",
    "preprocessing.wavelets.haar": "PyWavelets",
    "preprocessing.wavelets.wavelet": "PyWavelets",
    "preprocessing.wavelets.wavelet_denoise": "scikit-image",
    "preprocessing.wavelets.wavelet_features": "PyWavelets",
    "preprocessing.wavelets.wavelet_pca": "PyWavelets",
    "preprocessing.wavelets.wavelet_svd": "PyWavelets",
    "selection.bipls": "mdatools",
    "selection.bve": "plsVarSel",
    "selection.cars": "auswahl",
    "selection.enpls_fs": "enpls",
    "selection.ga": "plsVarSel",
    "selection.genomic.ld_prune": "gaston",
    "selection.genomic.marker_qc": "gaston",
    "selection.interval": "numpy",
    "selection.interval_select": "mdatools",
    "selection.ipw": "plsVarSel",
    "selection.irf": "auswahl",
    "selection.iriv": "libPLS",
    "selection.random_frog": "auswahl",
    "selection.randomization": "scipy",
    "selection.rep": "plsVarSel",
    "selection.shaving": "plsVarSel",
    "selection.sipls": "iToolbox",
    "selection.spa": "GUI SPA",
    "selection.st": "plsVarSel",
    "selection.stability": "libPLS",
    "selection.swpa_pls": "plsVarSel",
    "selection.t2": "plsVarSel",
    "selection.uve": "plsVarSel",
    "selection.variable_select": "auswahl",
    "selection.vip_spa": "auswahl",
    "selection.vissa": "auswahl",
    "selection.wvc": "plsVarSel",
    "selection.wvc_threshold": "plsVarSel",
    "splitters.kbins_stratified": "scikit-learn",
    "splitters.kennard_stone": "prospectr",
    "splitters.kmeans": "scikit-learn",
    "splitters.split_splitter": "twinning",
    "splitters.spxy": "IOS",
    "utilities.concentration_sampler": "numpy",
    "utilities.finite_column_quantiles": "numpy",
    "utilities.genomic.candidate_rank": "scipy",
    "utilities.genomic.inbred_parents": "Python",
    "utilities.genomic.parent_probabilities": "numpy",
    "utilities.genomic.pedigree": "AGHmatrix",
    "utilities.genomic.single_step": "AGHmatrix",
    "utilities.hotelling_t2": "specProc",
    "utilities.moments": "numpy",
    "utilities.q_residuals": "specProc",
    "utilities.ragged_summary": "numpy",
    "utilities.sweep": "plsdof",
    "utilities.target_sampler": "numpy",
    "utilities.transfer_choice": "numpy",
    "utilities.transfer_metrics": "FactoMineR",
}

NOTES = {
    "augmentation.splines.spline_smoothing": "Use the SciPy 1.18.1 preset.",
    "models.pls.pls_canonical": "Use the scikit-learn 1.9.1 preset.",
    "models.transfer.di_pls": "Use the diPLSlib 2.5 preset.",
    "preprocessing.alignment.icoshift_align": "Use the Octave preset with manual lags.",
    "selection.ipw": "Use the plsVarSel preset.",
    "selection.st": "Test nine shrinkage values from 0.1 to 0.9 in ten folds.",
    "selection.t2": "Test four thresholds from 0.2 to 0.05. The sampled training rows can differ.",
    "aom_pop.aom_chain_fixed_fit": "Fit unscaled ridge with penalty 0.5 to a central difference.",
    "aom_pop.aom_chain_scores": "Score identity and difference chains with penalties 0.125 and 1 in three folds.",
    "aom_pop.aom_chain_screen_refit": "Screen two chains at penalties 0.1 and 10 and refit one candidate per head.",
    "aom_pop.aom_chain_sweep": "Search two unscaled chains at penalties 0.125 and 1 in three folds.",
    "aom_pop.aom_pls_da": "The reference combines Python and R SIMPLS across five folds.",
    "aom_pop.aom_pls_superblock": "Use one PLS component on unscaled identity and difference blocks. Score three folds and refit.",
    "aom_pop.aom_ridge_classifier": "Use identity and difference with four penalties and five folds.",
    "aom_pop.aom_staged_chain_campaign": "Screen two chains at penalties 0.1 and 10 and refit one candidate per head.",
    "aom_pop.calibration": "Use the ridge head and three folds with penalties 0.125 and 1.",
    "aom_pop.linear_ridge_stack": "Use penalties 0.1 and 10 in both ridge layers.",
    "aom_pop.linear_stack_compress": "Combine two columns with weights 0.25 and 0.75.",
    "aom_pop.ridge_global": "Compare identity and difference at penalties 0.125 and 1 in three folds.",
    "aom_pop.ridge_superblock": "Stack identity and difference without block scaling and test two penalties in three folds.",
    "augmentation.drift.linear_drift": "Use a common scale of 0.05 for the offset and slope on a normalized axis.",
    "augmentation.drift.poly_drift": "Use cubic drift with all four coefficients between -0.05 and 0.05.",
    "augmentation.mixup.mixup": "The reference also records the sampled partners and weights.",
    "augmentation.random.random_x_op": "Use elementwise addition between −0.03 and 0.03 with float32 arithmetic.",
    "augmentation.spectral.channel_dropout": "The reference drops pixels in an 8-bit image.",
    "augmentation.spectral.gauss_jitter": "The reference applies a blur to each row and records the bandwidths.",
    "augmentation.wavelength.local_warp": "Use normal draws for the wavelength perturbations.",
    "augmentation.wavelength.wavelength_shift": "Use normal draws for the wavelength perturbations.",
    "augmentation.wavelength.wavelength_stretch": "Use normal draws for the wavelength perturbations.",
    "diagnostics.classification_metrics": "The reference computes class scores, confusion, accuracy and Matthews correlation only.",
    "diagnostics.cluster_jaccard_matrix": "Use two clusters in each partition.",
    "diagnostics.correlation_test": "Use nineteen permutations.",
    "diagnostics.energy_distance": "Use nineteen permutations.",
    "diagnostics.explain.linear_shap": "Use the first spectrum as the background and unit coefficients.",
    "diagnostics.explain.tree_shap": "Use one decision stump with two leaves.",
    "diagnostics.genomic.panel_stability": "Compare two top-decile marker panels from half-cohorts and 99 shared chromosome and MAF matched draws.",
    "diagnostics.hdbscan": "Use the generic HDBSCAN convention for counting neighbors.",
    "diagnostics.model_selection": "The reference applies the one-standard-error rule only.",
    "diagnostics.paired_bootstrap": "Use 199 paired resamples.",
    "diagnostics.pca_monitor": "The reference fits one PCA model and omits fold selection.",
    "diagnostics.permanova": "Use nineteen permutations.",
    "diagnostics.permdisp": "Use nineteen permutations. Use the vegan 2.7-3 preset.",
    "diagnostics.preflight_pca": "The reference returns only the first two eigenvalues.",
    "diagnostics.preflight_repeatability": "Use groups of five observations.",
    "diagnostics.preflight_noise_proxy": "Report pooled and per-band noise with a seven-point quadratic smoothing window.",
    "diagnostics.preflight_factor_association": "Compute one-way ANOVA, level counts, permutation bound and eta squared without permutations.",
    "diagnostics.preflight_qualification": "Return distances and indices for the two nearest neighbors among four candidates.",
    "diagnostics.regression_metrics": "Use all eight standard metrics, including residual R squared.",
    "diagnostics.spectral_events_qc": "Include eligible fractions, extrema occupancy and row summaries.",
    "diagnostics.spectral_noise_proxy": "Compute row, global and bandwise signal-to-noise summaries.",
    "diagnostics.spectral_population_events_qc": "The reference measures only population jumps and spikes.",
    "diagnostics.spectral_reference_qc": "Use mean-reference RMS, angle, affine fit, residual and row summaries.",
    "diagnostics.variance_components": "Fit variance components by column in groups of five.",
    "filters.correlation": "Keep at most five features.",
    "filters.x_outlier": "Use robust Mahalanobis distance. The reference estimates covariance on 20 principal components.",
    "model_selection.fanova": "Estimate main effects with 12 trees of depth eight and seed 42.",
    "model_selection.mixed_effects": "Use a random intercept for each group of five.",
    "model_selection.ranking": "The reference computes the Friedman test only.",
    "models.ensembles.bagging_pls": "Random bootstrap draws can differ.",
    "models.ensembles.boosting_pls": "Use one boosting stage with learning rate one.",
    "models.ensembles.moment_stack": "Stack ridge and PLS with one or two components in three folds.",
    "models.ensembles.random_subspace_pls": "Random feature subsets can differ.",
    "models.genomic.gblup": "Fit additive REML on replicated plots (up to 250 genotypes) and predict 20 new genotypes.",
    "models.genomic.hybrid_gblup": "Fit parental and interaction REML on paired inbred panels and predict withheld diagonal crosses.",
    "models.genomic.rkhs": "Fit Gaussian REML with gamma one on replicated plots (up to 250 genotypes) and predict 20 new genotypes.",
    "models.genomic.two_stage": "Predict weighted plots and prediction error variances with fixed block, residual and genetic variances 0.6, 1 and 1.4. Compare with joint GLS.",
    "preprocessing.feature_selection.umap": "Exact Euclidean search including self, 15 neighbours, spectral start and 500 epochs of serial SGD in compatibility mode. Both arms include the search.",
    "preprocessing.feature_selection.spectral_descriptors": "All 20 descriptors with the wavelength axis, including fitted saturation and peak prominence.",
    "diagnostics.paired_distances": "Matched Euclidean distances with population summaries and quartiles.",
    "diagnostics.repetition_spread": "Euclidean distances to the sample mean in groups of four, with per-sample and overall summaries.",
    "models.mixed.mixed_model": "Fit REML with five treatments and a random intercept per block of ten plots. The two columns label factors.",
    "models.local.lw_pls": "Use localization three on all rows with zero similarity penalty.",
    "models.multiblock.on_pls": "Project both blocks to their joint scores. Use the OnPLS 0.0.1 preset.",
    "models.multiblock.so_pls": "Use one component per block.",
    "models.neural.multibranch_regressor": "Train for three epochs.",
    "models.pls.pls_regression": "Use ten PLS components.",
    "models.regularized.continuum_regression": "The reference computes only continuum directions.",
    "models.regularized.ridge": "Use a unit penalty without predictor scaling.",
    "models.regularized.ridge_pls": "Use unscaled SIMPLS with zero ridge penalty.",
    "models.regularized.robust_pls": "Use median centering and a tuning constant of four. The reference measures calibration only.",
    "models.regularized.weighted_pls": "Increase sample weights linearly from one to two.",
    "models.specialized.ecr": "Use the libPLS 1.95 preset.",
    "models.specialized.missing_aware_nipals": "Use complete observations only. Use the mixOmics preset.",
    "models.specialized.exponential_pls": "Use a forgetting factor of one and uniform weights.",
    "models.specialized.recursive": "Use a final window of 16 observations without scaling.",
    "models.specialized.tensor_pls": "Reshape each row into ten equal slices for TensorLy.",
    "models.transfer.pds": "Use the chemotools preset.",
    "preprocessing.baselines.airpls": "Use the authors' MATLAB preset.",
    "preprocessing.baselines.rolling_ball": "Use the Liland 2010 preset with a smoothing half-window of five.",
    "preprocessing.derivatives.savitzky_golay": "Use an eleven-point quadratic window.",
    "preprocessing.scaling.block_rms": "Divide by the Frobenius norm per square root of the row count.",
    "preprocessing.feature_selection.flexible_pca": "Match two power iterations and eight oversamples on large tall designs.",
    "preprocessing.orthogonalization.epo": "Use grouped differences on the same observations in both fits.",
    "preprocessing.resampling.crop": "Drop the first and last channels.",
    "preprocessing.resampling.range_discretizer": "Use edges at 0, 10, 25 and 50.",
    "preprocessing.resampling.resample_transformer": "Resample to half the input width.",
    "preprocessing.scaling.normalize": "Scale each feature to the unit interval.",
    "preprocessing.scatter.local_snv": "Use the PSNV preset with an eleven-point window.",
    "preprocessing.scatter.localized_msc": "Use the PSNV preset with a five-point window and the mean spectrum.",
    "preprocessing.scatter.piecewise_msc": "Use three segments and the mean spectrum.",
    "preprocessing.scatter.piecewise_snv": "Use three segments with the PSNV preset.",
    "preprocessing.scatter.snv": "Use sample standard deviations.",
    "preprocessing.scatter.vsn": "Use the NIRapi implementation.",
    "preprocessing.scatter.weighted_snv": "Use uniform weights and sample standard deviations.",
    "preprocessing.signal_conversion.component_mixture": "Use one unit-amplitude band per channel with width four.",
    "preprocessing.signal_conversion.reflectance_from_references": "Use a white reference of one and a dark reference of zero.",
    "preprocessing.signal_conversion.splice_correction": "Use a splice at 917.5.",
    "preprocessing.specialized.fck_static": "Use three signed Gaussian taps with alpha 0.5, spacing one and sigma three.",
    "selection.cars": "Select three features with three CARS runs, ten samples per run and three folds.",
    "selection.enpls_fs": "Use five runs with at most two components and keep three features.",
    "selection.ga": "Use the plsVarSel genetic search preset.",
    "selection.genomic.ld_prune": "Keep the first marker within each chromosome at squared correlation above 0.8 in windows of 50.",
    "selection.genomic.marker_qc": "Require complete calls, MAF at least 0.1 and exact HWE p-value at least 0.01.",
    "selection.interval_select": "Use three interleaved folds.",
    "selection.irf": "Start with three intervals and run eight iterations with two components and three folds.",
    "selection.uve": "Use three Monte Carlo subsets with the plsVarSel preset.",
    "selection.iriv": "Use one component and two folds. Use the libPLS 1.95 preset.",
    "selection.random_frog": "Run twelve iterations with the same SplitMix64 draws, five folds and two components. Keep three features.",
    "selection.spa": "Search up to six variables using the first fifth for validation.",
    "selection.stability": "Keep three features from the stability ranking.",
    "selection.swpa_pls": "Use ten runs, two components and windows of ten with plsVarSel.",
    "selection.variable_select": "Keep the three highest VIP scores.",
    "selection.vip_spa": "Keep three features with three folds and unscaled PLS.",
    "selection.vissa": "Use twenty submodels, two components, three folds and at most three iterations to select three features.",
    "selection.wvc": "Keep three features from the WVC ranking.",
    "splitters.kennard_stone": "Hold out one quarter of the observations.",
    "splitters.kmeans": "Use one k-means++ trial per training center and split by unique Lloyd representatives. Initial centers can differ.",
    "utilities.concentration_sampler": "Draw twenty concentration samples.",
    "utilities.finite_column_quantiles": "Compute the quartiles and finite counts.",
    "utilities.genomic.candidate_rank": "Rank one breeding value per candidate within groups of 50. Keep the top five including ties.",
    "utilities.genomic.inbred_parents": "Infer parental calls from independent four by five crosses. The reference enumerates each family separately.",
    "utilities.genomic.parent_probabilities": "Infer heterozygous parents from independent two by three crosses. The reference enumerates each family separately.",
    "utilities.genomic.pedigree": "Calculate the relationship of all individuals, one fifth of them founders.",
    "utilities.genomic.single_step": "Combine the pedigree of all individuals with markers of every third one. Both relationships are ready before the timing.",
    "utilities.hotelling_t2": "The reference uses the Hotelling statistic from the PCA residual calculation.",
    "utilities.ragged_summary": "Split the series at one quarter and one half of its length.",
    "utilities.sweep": "The reference runs ridge cross-validation only.",
    "utilities.target_sampler": "Use unit coefficients.",
    "utilities.transfer_metrics": "Use paired observations. The reference computes only linear CKA.",
}


def note(method: str, n: int, p: int) -> str:
    if method == "diagnostics.explain.model_agnostic":
        return (
            "Use exact SHAP with two background rows."
            if p <= 5
            else "Use four groups and four permutations. Exact SHAP does not cover this setting."
        )
    if method == "diagnostics.model_comparison":
        return (
            "Compare matched scores by Friedman with all Nemenyi pairs."
            if p <= 200
            else "Compare matched scores by Friedman with Holm adjustment against model zero."
        )
    if method == "diagnostics.factor_association_exact":
        return (
            "Use balanced groups."
            if n <= 18
            else "Use exactly one observation in the minority group."
        )
    return NOTES.get(method, "")
