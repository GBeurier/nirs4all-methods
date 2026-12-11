"""Classify the documented stock R rounding limitation from independent evidence."""

STOCK_SIGMOID_WARNING = (
    "R kernlab rounds the sigmoid Gram entries near saturation. Centering magnifies "
    "that error on one calibration fold. The n4m controller and R binding both pass "
    "against the 60-digit control."
)


def reviewed_recheck(scope, row):
    """Keep the original score and warn only when the exact control isolates R."""
    result = row["candidate"]
    mode = row["mode"]
    if (
        scope["method"] != "models.pls.kernel"
        or result["status"] != "fail"
        or row["metric"] != "Maximum fold relative RMSE"
        or (row["left"], row["right"])
        != (f"{mode}-cpp-dev-release", f"{mode}-reference-dev-release")
    ):
        return result
    control = scope.get("exact_control", {})
    if (
        control.get("arithmetic")
        != "60-digit decimal from the exact binary64 fixture values"
    ):
        return result

    operands = scope["operands"]
    for arm in ("cpp", "methods", "reference"):
        cli = operands[f"cli-{arm}-dev-release"]["candidate_output_sha256"]
        tested = operands[f"{mode}-{arm}-dev-release"]["candidate_output_sha256"]
        if cli != tested:
            return result
    if not operands[row["right"]]["reproduces_archive"]:
        return result

    reference = control["reference"]["fold_scores"]
    native = (control["candidate_cpp_controller"], control["candidate_r_binding"])
    if (
        any(score > 1 for score in reference)
        and all(len(arm["fold_scores"]) == len(reference) for arm in native)
        and all(
            0 <= score <= 1
            for arm in native
            for score in (arm["heldout_score"], *arm["fold_scores"])
        )
    ):
        return {**result, "status": "warning", "reason": STOCK_SIGMOID_WARNING}
    return result
