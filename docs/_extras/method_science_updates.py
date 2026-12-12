"""Correct stale scientific passages for behaviour changed in Methods 1.7.0."""

CATALOG_SOURCE = (
    "https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/"
)
CHANGELOG_SOURCE = "https://github.com/GBeurier/nirs4all-methods/blob/main/CHANGELOG.md#170---2026-12-12"


def current_science(method: dict, sections: dict[str, str]) -> str | None:
    """Apply narrowly scoped corrections to older generated Markdown."""
    identifier = method["method_id"]
    note = method.get("notes", "")
    principle = "Mathematical principle"
    limits = "Limits and validation"
    if principle not in sections or limits not in sections:
        return None
    if (
        identifier == "augmentation.mixup.local_mixup"
        and "not returned or mixed" in sections[limits]
    ):
        sections[principle] += (
            " The query is excluded by row index, and equal distances are ordered by "
            "increasing row index. When targets are supplied, the same beta weight mixes "
            "the spectra and their targets."
        )
        sections[limits] = sections[limits].replace(
            "Neighborhood search is quadratic in sample count, and, as for global mixup, y is not returned or mixed.",
            "Neighborhood search is quadratic in sample count.",
        )
    elif (
        identifier == "preprocessing.scaling.normalize"
        and "non-finite values" in sections[limits]
    ):
        sections[principle] += (
            " In both modes, a denominator below $10\\varepsilon$ for binary64 is replaced "
            "by one. A zero calibration column stays zero in L2 mode. In explicit range "
            "mode a constant calibration column maps to the lower bound."
        )
        sections[limits] = (
            "The fitted estimator applies the calibration norms or extrema to held-out rows. "
            "The direct stateless transform computes statistics on the input matrix."
        )
    elif (
        identifier == "preprocessing.scaling.simple_scale"
        and "without a lower cutoff" in sections[principle]
    ):
        sections[principle] = sections[principle].replace(
            "A zero range uses a unit denominator. All representable nonzero ranges are used without a lower cutoff.",
            "A range strictly below $10\\varepsilon$ for binary64 uses a unit denominator, as in scikit-learn MinMaxScaler.",
        )
    elif (
        identifier == "preprocessing.scatter.local_snv"
        and "constant window" not in sections[principle]
    ):
        sections[principle] += (
            " Variance uses centered differences and the population divisor. "
            "A truly constant window yields zero."
        )
    elif (
        identifier == "splitters.binned_strat_group_kfold"
        and "within each bin, optionally" in sections[principle]
    ):
        sections[principle] = sections[principle].replace(
            "within each bin, optionally PCG64-shuffle groups and assign them round-robin to `n_splits`.",
            "optionally PCG64-shuffle groups within each bin, then assign them round-robin across bins "
            "without restarting at bin boundaries. Every fold receives a group when the number of groups is "
            "at least `n_splits`.",
        )
    elif (
        identifier == "models.sparse.fused_sparse_pls"
        and "four fixed passes" in sections[principle]
    ):
        sections[principle] = (
            "After SIMPLS, the method shrinks the entire coefficient matrix as one group. "
            "Four passes smooth adjacent interior coefficient rows. Each pass reads its "
            "complete input before updating any row, and keeps both endpoints fixed."
        )
    elif identifier in {"selection.irf", "selection.iriv"}:
        description, _, qualification = note.partition("\n\n")
        sections[principle] = description.partition(" The direct C signature is")[0]
        sections["Qualification"] = qualification
        if identifier == "selection.iriv":
            sections["Implementation"] = sections["Implementation"].replace(
                "`n4m_feature_selection_iriv_select`",
                "`n4m_feature_selection_iriv_select_v2`",
            )
    elif identifier == "models.multiblock.rosa":
        sections["Implementation"] = sections["Implementation"].replace(
            "`n4m_estimators_rosa_fit`", "`n4m_estimators_rosa_fit_v2`"
        )
    elif (
        identifier == "diagnostics.regression_metrics"
        and "population SEP" in sections[principle]
    ):
        sections[principle] = (
            "For residuals $e_i=\\hat y_i-y_i$, the API computes RMSE, MAE, mean bias and the bias-corrected "
            "sample SEP. With $\\bar e$ the mean residual, "
            "$SEP=\\sqrt{\\sum_i(e_i-\\bar e)^2/(n-1)}$. It also returns $RPD=s_y/SEP$ with sample "
            "standard deviation $s_y$, $RPIQ=IQR(y)/RMSE$, $R^2=1-SSE/SST$ for a nonconstant target, "
            "and $NRMSE=RMSE/\\bar y$. Quartiles use linear interpolation."
        )
        sections[limits] = (
            "RPD and RPIQ depend on the response distribution. For perfect predictions both are positive infinity. "
            "For a constant target, R² is 1 with perfect predictions and 0 otherwise. "
            "NRMSE divides by the signed response mean. It can be negative for a negative mean, becomes unstable "
            "near zero, and returns positive infinity when the mean is exactly zero."
        )
    elif (
        identifier == "utilities.q_residuals"
        and "normal-quantile approximation has" in sections[limits]
    ):
        sections[limits] = sections[limits].replace(
            r"The normal-quantile approximation has a relative error of about $1.15\times10^{-9}$.",
            "The normal quantile is refined against the normal tail after a rational starting approximation.",
        )
    elif (
        identifier == "models.pls.kernel"
        and "saturated sigmoid" not in sections[principle]
    ):
        sections[principle] += (
            " With a saturated sigmoid kernel, the Gram entries are evaluated relative to their common limiting "
            "level, $+1$ or $-1$, before centering. For example, $\\tanh(z)-1=-2/(1+\\exp(2z))$. "
            "Centering removes the common level while preserving the small differences between entries."
        )
    elif identifier == "preprocessing.scatter.vsn":
        sections["Bibliographic source"] = sections["Bibliographic source"].replace(
            "The shipped correlation-weighted rule is a compact VSN-style implementation, not a claim of full paper parity.",
            "The Rabatel et al. paper uses RANSAC-like variable weighting. Methods implements its original "
            "correlation-weighted SNV profile under the historical VSN identifier.",
        )
    else:
        return None
    return f"[Catalogue declaration]({CATALOG_SOURCE}{identifier}.yaml) · [Methods 1.7.0 change log]({CHANGELOG_SOURCE})."
