"""Name the R or Octave implementation behind a Python-hosted selector operand, and only when the archive proves it.

The selector qualification (``run_selector_qualification``) runs every operand inside the Python SDK. The canonical
reference and the third-party alternatives are Python adapter classes that write an R (or Octave) script and run it in a
separate process, so the sealed recipe says ``language: python`` and names the *adapter class*. Neither fact is the
scientific identity of the operand: the implementation that computed the columns is the R ``pls`` primitive (or the
alternative package) the adapter called, at the version the run recorded.

The identity is published only when everything below holds, and a row that claims it without the proof is refused:

* the recipe is the selector profile, hosted by the Python SDK, and its selector node carries the declared operand;
* the run is the legacy engine entered through ``nirs4all.run`` on the explicit legacy route, from a clean SDK checkout;
* the receipt (``runtime.reference_versions``) records the host runtime and the package, each as a version string,
  and nothing else: the language is the host key of that receipt, never a label from a profile or an adapter table;
* a canonical reference is an audited adapter class (``CANONICAL_CALLABLES``) whose package is the receipt's package;
  an alternative is a declared procedure (``alternatives``) whose callable, package, host language and pinned versions
  agree with the receipt.

The adapter class stays in the row as the selection policy. It is never reported as the external callable.

A stock *score* (``plsVarSel::RC``) is ranked by harness code, so its row is an adapted primitive and its archive must carry
the scores themselves (``runtime.reference_scores``): the stock scores, the canonical coefficient magnitudes of the same
fit, and both rankings. Nothing in that receipt is taken on trust: the rankings are recomputed from the scores, the receipt
names the matched fit and the parameters of the recipe, and the staging compares the top k with the archived selections
(``score_check``).

Scope. The canonical reference is a harness *selection policy* written in R whose only external call is a fit primitive
(``pls::simpls.fit``): the row says so (``implementationScope: "adapted-primitive"``, ``adaptedPolicy``) and its note states
that the primitive is not a raw R implementation of the selector. An alternative is a stock function of its package
(``whole-method``) unless the scope table lists it as a primitive. Neither is ever promoted to canonical here: an
alternative reports ``algorithmEquivalence: "not qualified"`` and, when it selects the same columns on one scenario, that
agreement is recorded as an observation of that scenario and kept apart from the algorithm-level claim.
"""

import math
import re

from benchmarks.cross_binding.selector_library_evidence import (
    ADAPTED_PARTS,
    ADAPTED_PRIMITIVE,
    CANONICAL_CALLABLES,
    EXPECTED_VERSIONS,
    PYTHON_DEPENDENCIES,
    PYTHON_SOURCES,
    R_ALTERNATIVE_DEPENDENCIES,
    alternatives,
    scope_of,
)

PROFILE = "python-sdk-supervised-selection-v1"
DIRECT_SELECTOR_ALTERNATIVE = "direct_alternative_vs_live_reference"
ROUTE = {"engine": "legacy", "entrypoint": "nirs4all.run", "sdk": "nirs4all"}
ROUTE_CODE = "nirs4all.explicit_legacy_engine"
HOSTS = ("R", "Octave", "Python")
# R package versions use hyphens as separators (``2.8-5``); that is the string the receipt records and the one published.
VERSION = re.compile(r"[0-9]+(?:[.-][0-9]+)*")


class HostedReferenceError(ValueError):
    """A row claims an R or Octave identity that the archive does not prove."""


# The R policy names a parameter of the Methods role differently: IRIV's ``fold`` is the role's ``cv``.
PARAMETER_ALIASES = {"fold": "cv"}


def parameters_agree(reference, native):
    """Whether the Methods role runs every parameter of its R reference policy (the role may take more, e.g. ``cv``)."""
    return all(native.get(PARAMETER_ALIASES.get(key, key), object()) == value for key, value in reference.items())


def _selector_node(recipe, operand):
    nodes = [node for node in recipe.get("pipeline", ()) if node.get("id") == "test"]
    node = nodes[0] if len(nodes) == 1 else None
    if node is None or node.get("kind") != "selector" or node.get("operand") != operand:
        return None
    return node


def _hosted(recipe, runtime, operand):
    """The selector node and the receipt versions of a Python-hosted external operand, or why it is unproven."""
    node = _selector_node(recipe, operand)
    if recipe.get("language") != "python" or recipe.get("profile") != PROFILE or node is None:
        return f"the recipe is not a Python-hosted {operand} selector of {PROFILE}"
    if any(runtime.get(key) != value for key, value in ROUTE.items()) or (runtime.get("engine_receipt") or {}).get("code") != ROUTE_CODE:
        return "the run is not the legacy engine entered through nirs4all.run on the explicit legacy route"
    if runtime.get("sdk_source_dirty") is not False:
        return "the SDK checkout is not recorded as clean"
    versions = runtime.get("reference_versions")
    if not isinstance(versions, dict) or len(versions) != 2 or any(
            not isinstance(value, str) or not VERSION.fullmatch(value) for value in versions.values()):
        return "the archive records no host runtime and package version pair"
    return node, versions


def _split(versions, package):
    """The host runtime key and its version, once the receipt names the package."""
    if package not in versions:
        return None
    (host,) = (key for key in versions if key != package)
    return (host, versions[host]) if host in HOSTS else None


def _python_provenance(package, runtime):
    """Why the receipt does not prove the source of a Python alternative, or None."""
    proof = (runtime.get("reference_provenance") or {}).get(package)
    pin = PYTHON_SOURCES[package]
    if not isinstance(proof, dict):
        return f"the receipt records no source provenance for {package}"
    if proof.get("dependencies") != PYTHON_DEPENDENCIES:
        return f"the receipt's library versions {proof.get('dependencies')} differ from the qualified {PYTHON_DEPENDENCIES}"
    if "revision" in pin and (proof.get("origin"), proof.get("revision"), proof.get("checkout_clean")) != (
            pin["origin"], pin["revision"], True):
        return f"the receipt does not prove the clean {pin['origin']} checkout at {pin['revision']}"
    if "revision" not in pin and proof.get("record_verified") is not True:
        return f"the receipt does not record the {package} files as verified against their distribution RECORD"
    return None


# Stock scores whose receipt the archive must carry, with the fit they are computed on and the responses they read.
SCORE_RECEIPTS = {"plsVarSel::RC": {"fit": "pls::simpls.fit(center=TRUE, stripped=TRUE)", "responses": 1}}
RECEIPT_KEYS = {"callable", "fit", "components", "responses", "top_k", "scores", "ranking", "canonical_scores",
                "canonical_ranking"}


def _descending(values):
    """Column indices by descending value, ties by column index (R's ``order(-values, seq_along(values))``)."""
    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def _score_refusal(symbol, node, runtime):
    """Why the score receipt of a stock score does not prove its ranking and the matched fit, or None."""
    receipt, pinned = runtime.get("reference_scores"), SCORE_RECEIPTS[symbol]
    if not isinstance(receipt, dict) or set(receipt) != RECEIPT_KEYS:
        return f"the receipt records no score receipt with exactly {sorted(RECEIPT_KEYS)} for {symbol}"
    params = node.get("params") or {}
    if (receipt["callable"], receipt["fit"], receipt["responses"]) != (symbol, pinned["fit"], pinned["responses"]):
        return f"the score receipt is not {symbol} on {pinned['fit']} of {pinned['responses']} response"
    if (receipt["components"], receipt["top_k"]) != (params.get("n_components"), params.get("top_k")) or not all(
            type(receipt[key]) is int and receipt[key] > 0 for key in ("components", "top_k")):
        return "the score receipt's components and top k are not the recipe's"
    for key in ("scores", "canonical_scores"):
        values = receipt[key]
        # Core's reader returns an integral float (1.0) as an integer, so a number is a float or an int, never a bool.
        if not isinstance(values, list) or not values or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                for value in values):
            return f"the score receipt's {key} are not finite non-negative numbers"
    if len(receipt["scores"]) != len(receipt["canonical_scores"]) or receipt["top_k"] > len(receipt["scores"]):
        return "the score receipt's scores differ in length or fewer columns than the top k"
    for scores, ranking in (("scores", "ranking"), ("canonical_scores", "canonical_ranking")):
        if receipt[ranking] != _descending(receipt[scores]):
            return f"the score receipt's {ranking} is not the stable descending order of its {scores}"
    return None


def score_check(receipt, selected, canonical):
    """Compare the recorded score ranking with the archived selections, and say what the scores differ by.

    ``selected`` is the third-party archive's selected columns, ``canonical`` the canonical reference archive's. The top k
    of the stock ranking must be the former, and the top k of the matched fit's canonical ranking the latter: the receipt
    then describes the very fit the canonical archive selected from, not an unrelated one.
    """
    top = sorted(receipt["ranking"][: receipt["top_k"]])
    base = sorted(receipt["canonical_ranking"][: receipt["top_k"]])
    if top != list(selected):
        raise HostedReferenceError(f"the receipt's top {receipt['top_k']} ranking {top} is not the archived selection {list(selected)}")
    if base != list(canonical):
        raise HostedReferenceError(
            f"the matched fit's canonical selection {base} is not the canonical archive's selection {list(canonical)}")
    value = max(abs(a - b) for a, b in zip(receipt["scores"], receipt["canonical_scores"], strict=True))
    return {"metric": "Maximum absolute score difference", "value": value,
            "rankingEqual": receipt["ranking"] == receipt["canonical_ranking"], "selectedColumnsEqual": top == base,
            "columns": len(receipt["scores"])}


def refusal(recipe, runtime, operand="reference", method=None):
    """Why the hosted identity is not proven for this archive, or None when it is."""
    hosted = _hosted(recipe, runtime, operand)
    if isinstance(hosted, str):
        return hosted
    node, versions = hosted
    if operand == "reference":
        callable_name = CANONICAL_CALLABLES.get(node.get("operator"))
        if callable_name is None:
            return f"{node.get('operator')!r} is not an audited selector reference adapter"
        package = callable_name.partition("::")[0]
        if _split(versions, package) != ("R", versions.get("R")):
            return f"the receipt {sorted(versions)} does not record R and {package}"
        return None
    declared = alternatives(method, node.get("registry_id")).get(runtime.get("alternative")) if method else None
    if declared is None or node.get("alternative") != runtime.get("alternative"):
        return f"{runtime.get('alternative')!r} is not a declared alternative of {method}"
    package, symbol, language, _ = declared
    host = _split(versions, package)
    if node.get("operator") != symbol or host is None or host[0] != language:
        return f"the receipt {sorted(versions)} and operator {node.get('operator')!r} are not the declared {language} {symbol}"
    if versions != EXPECTED_VERSIONS[runtime["alternative"]]:
        return f"the receipt {versions} differs from the pinned runtime {EXPECTED_VERSIONS[runtime['alternative']]}"
    if dependencies := R_ALTERNATIVE_DEPENDENCIES.get(package):
        proof = (runtime.get("reference_provenance") or {}).get(package) or {}
        if proof.get("dependencies") != dependencies:
            return f"the receipt's R dependencies differ from the qualified {dependencies}"
    if package == "carsAlgo":
        params = node.get("params", {})
        if type(params.get("seed")) is not int or params.get("monte_carlo_runs") != 50:
            return "the carsAlgo recipe does not record its random_state and Monte Carlo count"
    if language == "Python":
        if versions["Python"] != runtime.get("python"):
            return f"the receipt's Python {versions['Python']} is not the interpreter that ran the SDK ({runtime.get('python')})"
        return _python_provenance(package, runtime)
    if symbol in SCORE_RECEIPTS:
        return _score_refusal(symbol, node, runtime)
    return None


def policy_statement(policy, callable_name, method):
    """What the canonical R row is: a fit primitive inside the Methods qualification selection policy."""
    return (f"{callable_name} is the fit primitive inside the Methods qualification selection policy {policy} for {method}; "
            f"the selection algorithm around it is harness code, so this row names the whole {method} procedure as adapted "
            f"and is not a raw R implementation of the selector.")


def reference_identity(recipe, runtime):
    """The R implementation behind a canonical selector reference of this archive, or None."""
    if refusal(recipe, runtime) is not None:
        return None
    node, versions = _selector_node(recipe, "reference"), runtime["reference_versions"]
    callable_name = CANONICAL_CALLABLES[node["operator"]]
    package = callable_name.partition("::")[0]
    statement = policy_statement(node["operator"], callable_name, node["method"])
    return {
        "name": package, "language": "R", "version": versions[package], "symbol": node["operator"],
        "displaySymbol": callable_name, "implementationScope": ADAPTED_PRIMITIVE, "adaptedPolicy": node["operator"],
        "statement": statement,
        "note": f"nirs4all {runtime['sdk_version']} · R {versions['R']} via Python {runtime['python']}. {statement}",
    }


def _source_note(package, runtime):
    proof = (runtime.get("reference_provenance") or {}).get(package) or {}
    if proof.get("revision"):
        return f" · source {proof['revision'][:8]} ({PYTHON_SOURCES[package]['note']})"
    return f" · {PYTHON_SOURCES[package]['note']}" if package in PYTHON_SOURCES else ""


def alternative_identity(method, recipe, runtime):
    """The declared third-party procedure behind an alternative archive, with its published difference, or None."""
    if refusal(recipe, runtime, "third_party", method) is not None:
        return None
    node, versions = _selector_node(recipe, "third_party"), runtime["reference_versions"]
    declared = alternatives(method, node["registry_id"])
    package, symbol, language, difference = declared[runtime["alternative"]]
    scope = scope_of(method, runtime["alternative"], node["registry_id"])
    header = f"nirs4all {runtime['sdk_version']} · {language} {versions[language]}"
    if language == "Python":
        header += _source_note(package, runtime)
    elif dependencies := R_ALTERNATIVE_DEPENDENCIES.get(package):
        header += " · " + ", ".join(f"{name} {version}" for name, version in dependencies.items())
    if scope == ADAPTED_PRIMITIVE:
        supplied, harness = ADAPTED_PARTS[method]
        difference += (f" Only the {supplied} is {package} code, {harness} are harness code, "
                       f"so this row is not a raw {package} implementation of the selector.")
    identity = {
        "name": package, "language": language, "version": versions[package], "symbol": symbol,
        "implementationScope": scope, "algorithmEquivalence": "not qualified",
        "header": header, "difference": difference, "note": f"{header}. {difference}",
    }
    if symbol in SCORE_RECEIPTS:
        identity["scoreReceipt"] = runtime["reference_scores"]
    return identity


def _score_sentence(check, receipt):
    """What the score comparison measured, worded from the measured numbers only."""
    base = f"Score level on the matched {receipt['fit']} (components {receipt['components']}): the stock {receipt['callable']} scores"
    if check["value"] == 0 and check["rankingEqual"]:
        return (f"{base} equal the canonical coefficient magnitudes of the same fit exactly (maximum absolute difference 0) "
                f"and rank all {check['columns']} columns identically, so the top {receipt['top_k']} are the same columns.")
    return (f"{base} differ from the canonical coefficient magnitudes of the same fit by at most {check['value']!r}; "
            f"the ranking of all {check['columns']} columns is {'identical' if check['rankingEqual'] else 'not identical'} "
            f"and the top {receipt['top_k']} columns are {'the same' if check['selectedColumnsEqual'] else 'not the same'}.")


def alternative_row(identity, different_columns, check=None):
    """The staged third-party row of an alternative and the number of selected columns that differ from the canonical.

    The exact observation of this scenario (``referenceDelta``) stays separate from the algorithm-level claim
    (``algorithmEquivalence``): zero differing columns on one scenario never turns an unqualified algorithm into an
    equivalent one, and the warning with the declared message stays.
    """
    note = identity["note"]
    if different_columns == 0:
        note = (f"{identity['header']}. Observed on this scenario: the same selected columns as the canonical procedure "
                f"(0 differ). That observation does not qualify the algorithm as equivalent. {identity['difference']}")
    row = {
        "name": identity["name"], "symbol": identity["symbol"], "version": identity["version"],
        "language": identity["language"], "status": "measured", "referenceCheck": "informational",
        "externalWarning": True, "note": note,
        "implementationScope": identity["implementationScope"], "algorithmEquivalence": identity["algorithmEquivalence"],
        "referenceDelta": {"metric": "Different selected columns", "value": different_columns},
    }
    if ("scoreReceipt" in identity) != (check is not None):
        raise HostedReferenceError("a score-ranked alternative needs its score check, and no other alternative has one")
    if check is not None:
        # The score comparison is measured, not a verdict: the declared difference and the warning stay as for any alternative.
        row["scoreDelta"] = check
        row["note"] = f"{row['note']} {_score_sentence(check, identity['scoreReceipt'])}"
    return row


def expose_hosted_reference(row, recipe, runtime):
    """Publish the R identity in a verified reference row of a hosted selector. Refuse a row that claims it unproven."""
    if recipe.get("profile") != PROFILE or recipe.get("language") != "python":
        return row
    identity = reference_identity(recipe, runtime)
    if identity is None:
        if row.get("language") == "R" or row.get("displaySymbol"):
            raise HostedReferenceError(
                f"reference row {(row.get('name'), row.get('language'), row.get('version'))} claims R but "
                f"{refusal(recipe, runtime)}")
        return row
    if row.get("symbol") != identity["symbol"] or row.get("version") != identity["version"]:
        raise HostedReferenceError(
            f"reference row {(row.get('symbol'), row.get('version'))} disagrees with the archive's "
            f"{(identity['symbol'], identity['version'])}")
    row.update(name=identity["name"], language=identity["language"], displaySymbol=identity["displaySymbol"],
               implementationScope=identity["implementationScope"], adaptedPolicy=identity["adaptedPolicy"])
    if identity["statement"] not in (row.get("note") or ""):
        row["note"] = ". ".join(filter(None, (row.get("note"), identity["statement"])))
    return row
