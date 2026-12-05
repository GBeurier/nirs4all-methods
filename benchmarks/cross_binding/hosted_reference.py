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

Scope. The canonical reference is a harness *selection policy* written in R whose only external call is a fit primitive
(``pls::simpls.fit``): the row says so (``implementationScope: "adapted-primitive"``, ``adaptedPolicy``) and its note states
that the primitive is not a raw R implementation of the selector. An alternative is a stock function of its package
(``whole-method``) unless the scope table lists it as a primitive. Neither is ever promoted to canonical here: an
alternative reports ``algorithmEquivalence: "not qualified"`` and, when it selects the same columns on one scenario, that
agreement is recorded as an observation of that scenario and kept apart from the algorithm-level claim.
"""

import re

from benchmarks.cross_binding.selector_library_evidence import (
    ADAPTED_PRIMITIVE,
    CANONICAL_CALLABLES,
    EXPECTED_VERSIONS,
    PYTHON_DEPENDENCIES,
    PYTHON_SOURCES,
    alternatives,
    scope_of,
)

PROFILE = "python-sdk-supervised-selection-v1"
ROUTE = {"engine": "legacy", "entrypoint": "nirs4all.run", "sdk": "nirs4all"}
ROUTE_CODE = "nirs4all.explicit_legacy_engine"
HOSTS = ("R", "Octave", "Python")
# R package versions use hyphens as separators (``2.8-5``); that is the string the receipt records and the one published.
VERSION = re.compile(r"[0-9]+(?:[.-][0-9]+)*")


class HostedReferenceError(ValueError):
    """A row claims an R or Octave identity that the archive does not prove."""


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
    if language == "Python":
        if versions["Python"] != runtime.get("python"):
            return f"the receipt's Python {versions['Python']} is not the interpreter that ran the SDK ({runtime.get('python')})"
        return _python_provenance(package, runtime)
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
    if scope == ADAPTED_PRIMITIVE:
        difference += (f" Only the optimizer is {package} code, the fitness and the selection policy are harness code, "
                       f"so this row is not a raw {package} implementation of the selector.")
    return {
        "name": package, "language": language, "version": versions[package], "symbol": symbol,
        "implementationScope": scope, "algorithmEquivalence": "not qualified",
        "header": header, "difference": difference, "note": f"{header}. {difference}",
    }


def alternative_row(identity, different_columns):
    """The staged third-party row of an alternative and the number of selected columns that differ from the canonical.

    The exact observation of this scenario (``referenceDelta``) stays separate from the algorithm-level claim
    (``algorithmEquivalence``): zero differing columns on one scenario never turns an unqualified algorithm into an
    equivalent one, and the warning with the declared message stays.
    """
    note = identity["note"]
    if different_columns == 0:
        note = (f"{identity['header']}. Observed on this scenario: the same selected columns as the canonical procedure "
                f"(0 differ). That observation does not qualify the algorithm as equivalent. {identity['difference']}")
    return {
        "name": identity["name"], "symbol": identity["symbol"], "version": identity["version"],
        "language": identity["language"], "status": "measured", "referenceCheck": "informational",
        "externalWarning": True, "note": note,
        "implementationScope": identity["implementationScope"], "algorithmEquivalence": identity["algorithmEquivalence"],
        "referenceDelta": {"metric": "Different selected columns", "value": different_columns},
    }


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
