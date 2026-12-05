"""Publish one scientific reference per method for both execution modes."""

import re
import warnings
from collections import Counter

from benchmarks.cross_binding import sdk_recipes
from benchmarks.parity_timing.reference_identity import is_owner_reference

_ANALYTICAL = re.compile(
    r"\b(?:independent|equations?|analytical|closed.form|planted|invariant|"
    r"reconstruction|composition|fixture|exhaustive|hand.computed|PCG64)\b"
    r"|[+×]|^numpy_reference\.",
    re.IGNORECASE,
)


def _callable(row):
    symbol = (row.get("symbol") or "").split("(", 1)[0].strip()
    if row["language"].casefold() == "r":
        # A dot is part of an R function name, as in pls::simpls.fit.
        return tuple(symbol.split(" on ", 1)[0].split("::"))
    return tuple(re.split(r"::|\.", symbol))


def _package_version(row, package, language):
    version = row.get("version") or ""
    prefix = f"{package} "
    if version.casefold().startswith(prefix) and re.fullmatch(r"[0-9][0-9.\-]*", version[len(prefix):]):
        version = version[len(prefix):]
    # R package_version() treats dots and hyphens as numeric separators.
    if language == "r" and re.fullmatch(r"[0-9]+(?:[.-][0-9]+)+", version):
        return ".".join(str(int(part)) for part in re.split(r"[.-]", version))
    return version


def _identity(row):
    """Normalize display labels while preserving callable, language and version."""
    name = row.get("implementationName") or row["name"]
    symbol = row.get("symbol") or ""
    language = row["language"].casefold()
    if symbol.startswith("BEADS toolbox.") or name == "Authors’ BEADS toolbox":
        name = "BEADS toolbox"
    elif symbol.startswith("sklearn.") or name.casefold() == "sklearn":
        name = "scikit-learn"
    elif "::" in name:
        name = name.split("::", 1)[0]
    elif "." in name and name == symbol:
        name = name.split(".", 1)[0]
    leaf = _callable(row)[-1]
    package = name.casefold()
    return language, package, _package_version(row, package, language), leaf


def _native(scenario):
    return next((row for row in (scenario.get("native"), *scenario["variants"])
                 if row and row.get("executionRoute") == "native_c_abi"
                 and row["language"].casefold() == "c++"
                 and (not row.get("implementationType") or (
                     row["implementationType"] == "build" and row.get("name") == "Portable libn4m"
                 ))), None)


def _named_implementation(row):
    if not row or not row.get("version") or not row.get("language"):
        return False
    symbol = row.get("symbol") or ""
    name = row.get("implementationName") or row["name"]
    # An external warning publishes a measured divergence; ``canonicalEligible: false`` says only that the row is not a
    # whole implementation and cannot replace the canonical reference. Neither implies the other.
    return (not row.get("implementationType") and not row.get("analyticalControl") and not row.get("externalWarning")
            and row.get("canonicalEligible") is not False
            and not _ANALYTICAL.search(symbol)
            and not _ANALYTICAL.search(name)
            and not is_owner_reference(name, symbol)
            and (bool(symbol) or bool(re.fullmatch(r"[a-z0-9][a-z0-9 _-]*", name, re.IGNORECASE))))


def _external_reference(direct, pipelines):
    counts = Counter()
    candidates = {}
    for mode, scenarios in enumerate((direct, pipelines)):
        for scenario in scenarios:
            row = scenario.get("reference")
            if not _named_implementation(row) or not row.get("symbol"):
                continue
            native = _native(scenario)
            # Absence of a matched execution does not turn an identified
            # external implementation into an original method.
            executed = native and native.get("referenceCheck") in {"pass", "fail", "informational"}
            key = _identity(row)
            counts[key] += 1
            rank = (bool(row.get("standaloneControl")), not bool(executed), mode)
            if key not in candidates or rank < candidates[key][0]:
                candidates[key] = rank, row
    if not candidates:
        return None
    # Prefer evidence against the native C++ implementation. Keep the chosen
    # callable and package version across modes, including when a run is missing.
    key = min(candidates, key=lambda key: (*candidates[key][0], -counts[key], key))
    return candidates[key][1]


def _same_reference(left, right, known_symbols, *, exact_version=True):
    if not left:
        return False
    one, two = _identity(left), _identity(right)
    if one[:2] == two[:2] and one[3] and one[3] == two[3] and (not exact_version or one[2] == two[2]):
        a, b = sorted((_callable(left), _callable(right)), key=len)
        return b[-len(a):] == a
    return one[:3] == two[:3] and not (one[3] and two[3]) and len(known_symbols.get(one[:3], ())) == 1


def _attach_sdk_recipe(method, scenarios, category):
    """Publish a declared SDK recipe in place of a canonical reference. True when the declaration applies.

    Only a Method id that ``benchmarks/cross_binding/sdk_recipes.py`` declares, in its declared category and while the
    catalog still holds no C ABI operation for it, is a recipe. It has no canonical reference and no operand marks, and the
    original category stays what the validation says. Any other method, and a declaration the catalog contradicts, take the
    usual path below, so the native canonical reference is owed again.
    """
    if sdk_recipes.declared(method["id"]) is None:
        return False
    if reason := sdk_recipes.refusal(method["id"], category):
        warnings.warn(f"{method['id']}: the SDK recipe declaration does not apply ({reason})", stacklevel=3)
        return False
    method.pop("canonicalReference", None)
    method["sdkRecipe"] = sdk_recipes.public(method["id"])
    for scenario in scenarios:
        scenario.pop("canonicalReferenceOperand", None)
        for candidate in (scenario.get("reference"), *scenario.get("libraries", ())):
            if candidate is not None:
                candidate.pop("canonicalImplementation", None)
                candidate.pop("referenceOtherVersion", None)
    return True


def attach_canonical_reference(method):
    """Describe the canonical identity and mark its actual operands in every run."""
    direct = method["scenarios"]
    pipelines = method.get("pipelineScenarios", [])
    scenarios = [*direct, *pipelines]
    known_symbols = {}
    for scenario in scenarios:
        row = scenario.get("reference")
        if _named_implementation(row):
            *package, leaf = _identity(row)
            if leaf:
                symbols = known_symbols.setdefault(tuple(package), {})
                qualified = row["symbol"]
                if leaf not in symbols or len(qualified) > len(symbols[leaf]):
                    symbols[leaf] = qualified
    category = (method.get("validation") or {}).get("category")
    if _attach_sdk_recipe(method, scenarios, category):
        return
    method.pop("sdkRecipe", None)
    reference = _external_reference(direct, pipelines) if category != "original" else None
    if reference:
        language, package, version, leaf = _identity(reference)
        name = "BEADS toolbox" if package == "beads toolbox" else package
        measurement = dict(reference, implementationName=name)
        symbols = known_symbols.get((language, package, version), {})
        if not leaf and len(symbols) == 1:
            measurement["symbol"] = next(iter(symbols.values()))
        # Implementation metadata is shared. Timing and transport belong to a run.
        fields = ("name", "implementationName", "language", "symbol", "version", "note")
        display = {field: measurement[field] for field in fields if field in measurement}
        # Both modes publish this one record. A source digest is shown only when every run of the same
        # implementation that recorded one recorded the same digest.
        digests = {row["sourceSha256"] for scenario in scenarios if (row := scenario.get("reference"))
                   and row.get("sourceSha256") and _identity(row)[:3] == (language, package, version)}
        if len(digests) == 1:
            display["sourceSha256"] = digests.pop()
        calls = {row["displaySymbol"] for scenario in scenarios if (row := scenario.get("reference"))
                 and row.get("displaySymbol") and _same_reference(row, measurement, known_symbols)}
        if len(calls) == 1:
            display["symbol"] = calls.pop()
            policy = f"Selection policy {measurement['symbol']}"
            display["note"] = " · ".join(filter(None, (policy, display.get("note"))))
        if (method["id"] == "models.regularized.weighted_pls" and (language, package, leaf)
                == ("python", "scikit-learn", "WeightedPLS")):
            display.update(symbol="sklearn.cross_decomposition.PLSRegression",
                           note="Weighted centering and square-root row scaling are applied before fitting PLSRegression.")
        if (method["id"] == "models.specialized.recursive" and (language, package, leaf)
                == ("python", "scikit-learn", "FinalWindowPLS")):
            display.update(symbol="sklearn.cross_decomposition.PLSRegression",
                           note="Fits scaled PLSRegression on the final calibration window in archived row order.")
        method["canonicalReference"] = {
            "kind": "external",
            "measurement": {**display, "status": "Reference"},
        }
    elif category:
        row = next((row for scenario in direct if (row := _native(scenario))), {})
        method["canonicalReference"] = {
            "kind": "native",
            "measurement": {
                "name": "n4m", "language": "C++", "symbol": method["id"], "status": "Reference",
                **({"version": row["version"]} if row.get("version") else {}),
            },
        }
    else:
        return

    for scenario in scenarios:
        scenario.pop("canonicalReferenceOperand", None)
        row = scenario.get("reference")
        if row and not row.get("analyticalControl") and (
            _ANALYTICAL.search(row.get("symbol") or "") or _ANALYTICAL.search(row["name"])
        ):
            row["analyticalControl"] = True
        for candidate in (row, *scenario.get("libraries", ())):
            if candidate is None:
                continue
            candidate.pop("canonicalImplementation", None)
            candidate.pop("referenceOtherVersion", None)
            if not reference or not _named_implementation(candidate):
                continue
            if _same_reference(candidate, measurement, known_symbols):
                candidate["canonicalImplementation"] = True
            elif _same_reference(candidate, measurement, known_symbols, exact_version=False):
                candidate["referenceOtherVersion"] = True
        native_pipeline = (
            not reference and row and row.get("executionRoute") == "native_c_abi"
            and row["language"].casefold() == "c++"
            and not row.get("standaloneControl") and row.get("symbol") == method["id"]
            and row.get("name") in {"n4m", "Portable libn4m"}
            and row.get("implementationType") != "binding"
        )
        if (row and row.get("canonicalImplementation") and not row.get("standaloneControl")) or native_pipeline:
            scenario["canonicalReferenceOperand"] = "reference"
        elif not reference and _native(scenario):
            scenario["canonicalReferenceOperand"] = "native"
        # Only the operand used to compute a recorded edge can supply a parity score.
