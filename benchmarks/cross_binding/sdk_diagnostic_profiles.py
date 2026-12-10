# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Adapt the named live diagnostic profiles to typed SDK controller results."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np

from benchmarks.cross_binding import diagnostic_live_cases as live
from benchmarks.cross_binding.spectral_live_evidence import (
    Q_RESIDUALS,
    Q_RESIDUALS_LIMIT_ATOL,
)


@dataclass(frozen=True)
class Profile:
    method: str
    label: str
    x: np.ndarray
    implementation: str
    packages: tuple[str, ...]
    reference: Callable
    parameters: dict
    rtol: float
    atol: float
    target: np.ndarray | None = None
    target_domain: np.ndarray | None = None
    seed: int = 0
    external_reference: bool = False

    @property
    def tolerance(self) -> dict:
        tolerance = {"atol": self.atol, "rtol": self.rtol}
        if self.method == Q_RESIDUALS:
            tolerance["field_overrides"] = {
                "limit": {"atol": Q_RESIDUALS_LIMIT_ATOL, "rtol": self.rtol}
            }
        return tolerance

    @property
    def inputs(self) -> dict:
        return {
            key: np.asarray(value)
            for key, value in (
                ("X", self.x),
                ("target", self.target),
                ("target_domain", self.target_domain),
            )
            if value is not None
        }


def make_profile(
    method, label, x, implementation, packages, reference, params, **options
):
    if method.startswith("models."):
        return None
    return Profile(
        method, label, x, implementation, packages, reference, params, **options
    )


@lru_cache(maxsize=1)
def profiles() -> dict[tuple[str, str], Profile]:
    return {
        (item.method, item.label): item
        for item in live.cases(make_profile)
        if item is not None
    }


def fields(values, layout: dict[str, tuple]) -> dict[str, np.ndarray]:
    """Decode the direct profile's packed output into its natural field domains."""
    packed = np.asarray(values).ravel()
    cursor = 0
    decoded = {}
    for name, shape in layout.items():
        count = prod(shape)
        decoded[name] = packed[cursor : cursor + count].reshape(shape)
        cursor += count
    if cursor != len(packed):
        raise ValueError(f"{tuple(layout)}: packed result length differs")
    return decoded


def scalars(names: str) -> dict:
    return {name: () for name in names.split()}


PERMUTATION = scalars(
    "log10_permutation_bound p_value exceedances permutations_executed"
)
INTEGER_FIELDS = {
    "candidate_counts",
    "cardinality",
    "df1",
    "df2",
    "df_between",
    "df_residual",
    "df_term",
    "df_within",
    "dmodx_reference_degenerate",
    "effective_components",
    "effective_neighbors",
    "exceedances",
    "n_components",
    "n_features",
    "n_groups",
    "n_latent_directions",
    "n_samples",
    "n_strata",
    "n_targets",
    "n_term_levels",
    "permutations_executed",
    "reduced_rank",
    "selected_n_components",
    "status",
    "above_counts",
    "assignment_columns",
    "assignment_rows",
    "best_n_components",
    "cluster_sizes_a",
    "cluster_sizes_b",
    "counts",
    "declared_clip_count_status",
    "exact_full_moments_status",
    "global_jump_count",
    "global_spike_count",
    "intersection_counts",
    "jump_band_counts",
    "jump_band_evaluated",
    "jump_count_values",
    "jump_eligible_counts",
    "local_density_status",
    "n",
    "one_se_n_components",
    "permutation_arrangements",
    "presence",
    "spike_band_counts",
    "spike_band_evaluated",
    "spike_count_values",
    "spike_eligible_counts",
    "global_jump_eligible",
    "global_spike_eligible",
    "t2_alarms",
    "q_alarms",
    "any_alarms",
    "undetermined_counts",
    "unique_x",
    "unique_y",
}


def unpack(profile: Profile, values) -> dict:
    method = profile.method.rsplit(".", 1)[-1]
    n, p = profile.x.shape
    m = 0 if profile.target_domain is None else len(profile.target_domain)
    params = profile.parameters

    if method in {"bh_adjust", "holm_adjust"}:
        return fields(values, {"adjusted_probabilities": (n,)})
    if method == "ranking":
        return fields(
            values,
            {"average_ranks": (p,), **scalars("friedman_statistic friedman_p_value")},
        )
    if method == "variance_components":
        return dict(
            zip(
                (
                    "between_variance",
                    "within_variance",
                    "icc",
                    "within_sd_lower",
                    "within_sd_upper",
                ),
                np.asarray(values).reshape(p, 5).T,
                strict=True,
            )
        )
    if method == "adjusted_rand_index":
        return fields(values, {"adjusted_rand_index": ()})
    if method == "cluster_jaccard_matrix":
        a, b = params["clusters_a"], params["clusters_b"]
        result = fields(
            values,
            {
                "jaccard_scores": (a, b),
                "intersection_counts": (a, b),
                "cluster_sizes_a": (a,),
                "cluster_sizes_b": (b,),
            },
        )
        result["jaccard_scores"] = np.where(
            result["jaccard_scores"] == -1, np.nan, result["jaccard_scores"]
        )
        return result
    if method == "correlation_test":
        return fields(
            values, {**scalars("correlation unique_x unique_y"), **PERMUTATION}
        )
    if method == "group_means":
        packed = np.asarray(values).reshape(params["n_groups"], p + 1)
        return {"group_means": packed[:, :p], "counts": packed[:, p]}
    if method == "linear_sum_assignment":
        pairs = np.asarray(values).reshape(min(n, p), 2)
        return {"assignment_rows": pairs[:, 0], "assignment_columns": pairs[:, 1]}
    if method == "energy_distance":
        k = params["n_groups"]
        return fields(
            values,
            {
                "energy": (k, k),
                "mean_distance": (k, k),
                "statistic": (),
                **PERMUTATION,
            },
        )
    if method in {"hotelling_t2", "q_residuals"}:
        return fields(values, {method: (n,), "limit": ()})
    if method == "regression_metrics":
        layout = scalars("rmse mae bias residual_sd rpd rpiq r_squared relative_rmse")
        result = fields(values, layout)
        for key in ("rpd", "rpiq"):
            if result[key] == -1:
                result[key] = np.asarray(np.nan)
        return result
    if method == "regression_scores":
        return fields(values, scalars("rmse mae r_squared status"))
    if method == "moments":
        q = profile.target.shape[1]
        return fields(
            values,
            {
                **scalars("n_samples n_features n_targets"),
                "x_sum": (p,),
                "y_sum": (q,),
                "xtx": (p, p),
                "xty": (p, q),
                "yty": (q, q),
                "x_mean": (p,),
                "y_mean": (q,),
                "cxx": (p, p),
                "cxy": (p, q),
                "cyy": (q, q),
            },
        )
    if method == "sweep":
        return fields(values, {"ridge_heldout_rmse": (len(params["ridge_lambdas"]),)})
    if method == "ragged_summary":
        rows = len(params["presence"])
        return fields(
            values, {"summary_features": (rows, 4 * p + 3), "presence": (rows,)}
        )
    if method == "transfer_metrics":
        return fields(
            values,
            scalars(
                "grassmann_distance evr_source evr_target cka_similarity rv_coefficient "
                "trustworthiness procrustes_disparity"
            ),
        )
    if method == "pca_monitor":
        return fields(
            values,
            {
                "eigenvalues": (params["max_components"],),
                "reference_t2": (n,),
                "reference_q": (n,),
                "monitored_t2": (m,),
                "monitored_q": (m,),
                **scalars(
                    "t2_limit q_limit reference_variance monitored_variance centroid_distance"
                ),
                "above_counts": (3,),
                "undetermined_counts": (3,),
                "effective_components": (),
            },
        )
    if method == "permanova":
        freedman = params["scheme"] == "freedman_lane"
        adjust = "ss_reduced" if freedman else "ss_strata"
        dimensions = "reduced_rank" if freedman else "n_term_levels n_strata"
        return fields(
            values,
            {
                **scalars(
                    f"ss_total {adjust} ss_term ss_residual pseudo_f df_term df_residual {dimensions}"
                ),
                **PERMUTATION,
            },
        )
    if method == "permdisp":
        return fields(
            values,
            {
                "distances": (n,),
                "group_mean_distances": (len(set(params["codes"])),),
                **scalars("f_statistic df_between df_within n_groups"),
                **PERMUTATION,
            },
        )
    if method == "factor_association_exact":
        return fields(
            values,
            scalars("permutation_arrangements p_value minimum_p_value maximum_effect"),
        )
    if method == "local_density":
        layout = {"local_density_status": (n,)}
        if profile.label != "identical-unavailable":
            layout.update(lof=(n,), effective_neighbors=())
        return fields(values, layout)
    if method == "spectral_noise_proxy":
        return fields(
            values,
            {
                "noise_sigma": (n,),
                **scalars("global_noise_sigma global_snr global_snr_db"),
            },
        )
    if method == "spectral_events_qc":
        return fields(
            values,
            {
                "jump_count_values": (n,),
                "spike_count_values": (n,),
                **scalars(
                    "global_jump_count global_spike_count global_jump_fraction global_spike_fraction"
                ),
                "declared_clip_count_status": (n,),
            },
        )
    if method == "pca_reference_qc":
        return fields(
            values,
            {
                "eigenvalues": (params["n_components"],),
                "q": (n,),
                "t2": (n,),
                "exact_full_moments_status": (),
            },
        )
    if method == "spectral_population_events_qc":
        return fields(
            values,
            {
                name: shape
                for kind in ("jump", "spike")
                for name, shape in (
                    (f"{kind}_eligible_counts", (n,)),
                    (f"{kind}_band_counts", (p,)),
                    (f"{kind}_band_evaluated", (p,)),
                    (f"{kind}_count_values", (n,)),
                    (f"{kind}_fraction_values", (n,)),
                    (f"global_{kind}_count", ()),
                    (f"global_{kind}_eligible", ()),
                    (f"global_{kind}_fraction", ()),
                )
            },
        )
    if method == "spectral_reference_qc":
        return fields(
            values,
            {
                **{
                    name: (n,)
                    for name in (
                        "rms",
                        "affine_offset",
                        "affine_gain",
                        "affine_residual_rms",
                        "spectral_angle",
                    )
                },
                **scalars("rms_p95 affine_abs_offset_p95"),
            },
        )
    if method == "linear_shap":
        q = profile.target.shape[1]
        return fields(
            values,
            {
                "attributions": (n, params["n_groups"], q),
                "expected": (n, q),
                "predictions": (n, q),
            },
        )
    if method == "approximate_press":
        return fields(
            values,
            {
                "press": (params["max_components"],),
                "rmse": (params["max_components"],),
                "selected_n_components": (),
            },
        )
    if method == "model_selection":
        return fields(
            values,
            {
                "mean_rmse": (n,),
                **scalars(
                    "best_n_components one_se_n_components one_se_standard_error one_se_threshold"
                ),
            },
        )
    if method == "pls_diagnostics":
        return fields(
            values,
            {
                "t2": (n,),
                "q": (n,),
                "dmodx": (n,),
                **scalars(
                    "n_components n_latent_directions n_features dmodx_reference_degenerate"
                ),
            },
        )
    if method == "pls_monitoring":
        return fields(
            values,
            {
                "t2": (m,),
                "q": (m,),
                "t2_reference": (n,),
                "q_reference": (n,),
                "t2_alarms": (m,),
                "q_alarms": (m,),
                "any_alarms": (m,),
                **scalars("t2_threshold q_threshold alpha"),
            },
        )
    if method == "relative_gain":
        return fields(
            values,
            scalars(
                "n mean_gain sample_sd pooled_gain standard_error tau_squared q i_squared"
            ),
        )
    raise ValueError(f"No typed diagnostic field layout for {profile.method}")


def evaluate(profile: Profile, data: dict, reference: bool, *, current_sdk_runtime: bool = False) -> dict:
    if data.keys() != profile.inputs.keys():
        raise ValueError(f"{profile.method}: direct profile input fields differ")
    for name, expected in profile.inputs.items():
        np.testing.assert_array_equal(data[name], expected, err_msg=name)
    if reference and current_sdk_runtime:
        if profile.method == live.RANKING:
            return unpack(profile, live.complete_block_ranking(data["X"]))
        if profile.method == live.RELATIVE_GAIN:
            return unpack(profile, live.relative_gain_array(data["X"]))
        raise ValueError(f"No current SDK reference profile for {profile.method}")
    if reference:
        # Some fixtures close over variables reused later in the generator.
        # Evaluate the oracle before advancing beyond the matching case.
        for item in live.cases(make_profile):
            if item is not None and (item.method, item.label) == (
                profile.method,
                profile.label,
            ):
                values = item.reference()
                break
        if profile.external_reference:
            values, _ = values
    else:
        values = live.binding(
            profile.method,
            data["X"],
            data.get("target"),
            profile.parameters,
            target_domain=data.get("target_domain"),
        )
    return unpack(profile, values)
