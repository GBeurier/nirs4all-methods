"""Publish one scientific reference per method for both execution modes."""

import re
import warnings
from collections import Counter

from benchmarks.cross_binding import sdk_recipes
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_ENCODER_CONTROLLER,
    ENCODER_METHOD,
    GCU_REFERENCE,
)
from benchmarks.cross_binding.reference_identity_worker import (
    ASTROPY_FLOORED_ABSORBANCE,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    EXTERNAL_PARAMETER_REFERENCE,
    LOCAL_CENTERING_REFERENCE,
    POSITIONAL_CROP_REFERENCE,
    SNV_REFERENCE_CALL,
    SPECTRAL_QUALITY_OPTIONS,
    SPECTRAL_QUALITY_REFERENCE,
)
from benchmarks.parity_timing.reference_identity import (
    PLS_COX_NUMPY_CONTROL,
    SPARSE_PLS_DA_NUMPY_CONTROL,
    is_owner_reference,
    pls_cox_numpy_control,
)

_ANALYTICAL = re.compile(
    r"\b(?:independent|equations?|analytical|closed.form|planted|invariant|"
    r"reconstruction|composition|fixture|exhaustive|hand.computed|PCG64)\b"
    r"|[+×]|^numpy_reference\.",
    re.IGNORECASE,
)

_INTERNAL_PREDICTION_CONTROLS = {
    "models.multiblock.o2pls": {"numpy"},
    "models.multiblock.rosa": {"numpy"},
    "models.regularized.continuum_regression": {"numpy", "stone-brooks-1990-py"},
    "models.specialized.tensor_pls": {"numpy"},
}
_NON_EQUIVALENT_PREDICTION_PACKAGES = {
    "models.regularized.continuum_regression": {"jico"},
    "models.specialized.tensor_pls": {"tensorly"},
}


def _callable(row):
    symbol = (row.get("symbol") or "").split("(", 1)[0].strip()
    if row["language"].casefold() == "r":
        # A dot is part of an R function name, as in pls::simpls.fit.
        return tuple(symbol.split(" on ", 1)[0].split("::"))
    return tuple(re.split(r"::|\.", symbol))


def _package_version(row, package, language):
    version = row.get("version") or ""
    pinned = re.findall(rf"(?:^|[,;]\s*){re.escape(package)}\s+([0-9][0-9.\-]*)(?=\s*(?:[,;]|$))",
                        version, re.IGNORECASE)
    if len(set(pinned)) == 1:
        version = pinned[0]
    # R package_version() treats dots and hyphens as numeric separators.
    if language == "r" and re.fullmatch(r"[0-9]+(?:[.-][0-9]+)+", version):
        return ".".join(str(int(part)) for part in re.split(r"[.-]", version))
    return version


_COMPONENT_FIELDS = ("language", "package", "version", "callable")
_DOMAIN_REFERENCES = {
    "preprocessing.scatter.local_centering": (
        "qualification_paired_calibration", "numpy.mean (paired local centering)",
        {}, "numpy", "NumPy", LOCAL_CENTERING_REFERENCE,
    ),
    "preprocessing.orthogonalization.epo": (
        "qualification_external_parameter", "sklearn.linear_model (external-parameter regression)",
        {"scale": bool}, "scikit_learn", "scikit-learn", EXTERNAL_PARAMETER_REFERENCE,
    ),
}


def expose_spectral_quality_reference(row, recipe, runtime):
    """Use the shared NumPy identity for a recorded calibration-exclusion reference."""
    receipt = runtime.get("engine_receipt") or {}
    if (recipe.get("profile") != "python-sdk-calibration-exclusion-v1" or recipe.get("language") != "python"
            or runtime.get("sdk") != "nirs4all" or receipt.get("operation") != "run"):
        return
    steps = recipe.get("pipeline", ())
    if len(steps) != 2 or not (version := runtime.get("numpy")):
        return
    step, observer = steps
    if (step.get("method") == "filters.spectral_quality" and step.get("kind") == "exclude"
            and step.get("operand") == "reference"
            and step.get("operator") in {SPECTRAL_QUALITY_REFERENCE, "NumPy nanvar/nanmin/nanmax"}
            and set(step.get("params", ())) == SPECTRAL_QUALITY_OPTIONS
            and observer.get("operator") == "qualification_capture_retained_samples"):
        row.update(name="NumPy", symbol=SPECTRAL_QUALITY_REFERENCE, language="Python", version=version)


def expose_domain_reference(row, method, recipe, runtime):
    """Publish the independent callable of a recorded SDK calibration profile."""
    declared = _DOMAIN_REFERENCES.get(method)
    if recipe.get("language") != "Python" or runtime.get("sdk") != "nirs4all":
        return
    steps = recipe.get("pipeline", ())
    if method == ENCODER_METHOD:
        if (len(steps) == 2 and steps[0].get("controller") == CPP_ENCODER_CONTROLLER
                and steps[0].get("method") == method and steps[0].get("operator") == GCU_REFERENCE
                and steps[1].get("output") == "component_scores"
                and (runtime.get("route") or {}).get("operation") == "run"
                and runtime.get("numpy") and runtime.get("scikit_learn")):
            row.update(name="scikit-learn", symbol="sklearn.decomposition.NMF (NNDSVDa, coordinate descent)",
                       version=f'numpy {runtime["numpy"]}; scikit-learn {runtime["scikit_learn"]}')
        return
    if not declared:
        return
    controller, operator, parameter_types, runtime_key, package, symbol = declared
    if (len(steps) != 2 or (runtime.get("route") or {}).get("operation") != "run"
            or not (version := runtime.get(runtime_key))):
        return
    step, observer = steps
    params = step.get("params", {})
    if (step.get("method") == method and step.get("controller") == controller and step.get("operator") == operator
            and params.keys() == parameter_types.keys() and all(type(params[k]) is v for k, v in parameter_types.items())
            and observer.get("operator") == "qualification_capture_spectra"):
        row.update(name=package, symbol=symbol, language="Python", version=version)


def expose_crop_reference(row, recipe, runtime):
    """Use the ndarray slice callable for recorded positional crop recipes."""
    steps = recipe.get("pipeline", ())
    if (len(steps) != 2 or recipe.get("language") != "Python" or recipe.get("compute_dtype") != "float64"
            or runtime.get("sdk") != "nirs4all" or (runtime.get("route") or {}).get("operation") != "run"
            or not (version := runtime.get("numpy"))):
        return
    step, observer = steps
    params = step.get("params", {})
    if (step.get("operator") not in {POSITIONAL_CROP_REFERENCE, "numpy slicing (NumPy)"}
            or set(params) != {"start", "end"} or any(type(value) is not int for value in params.values())
            or observer.get("operator") != "qualification_capture_spectra"
            or observer.get("params", {}).get("output") != "positional_features"):
        return
    if step["operator"] == "numpy slicing (NumPy)" and params["end"] == -1:
        return
    row.update(name="NumPy", symbol=POSITIONAL_CROP_REFERENCE, language="Python", version=version)


def expose_absorbance_reference(row, recipe, runtime):
    """Keep the verified floor and Dex conversion distinct from the raw Astropy call."""
    steps = recipe.get("pipeline", ())
    if (len(steps) != 2 or recipe.get("language") != "Python" or runtime.get("sdk") != "nirs4all"
            or (runtime.get("route") or {}).get("operation") != "run"
            or not runtime.get("numpy") or not runtime.get("astropy")):
        return
    step, observer = steps
    params = step.get("params", {})
    if (step.get("operator") != ASTROPY_FLOORED_ABSORBANCE or params.keys() != {"epsilon", "is_percent"}
            or type(params["is_percent"]) is not bool or not (params["epsilon"] > 0)
            or observer["operator"] != "qualification_capture_spectra"):
        return
    row.update(name="Astropy", symbol="astropy.units.Dex.to_value", version=runtime["astropy"], composition={
        "scope": "Absorbance after applying the declared epsilon in fractional transmittance units.",
        "components": [
            {"language": "Python", "package": "NumPy", "version": runtime["numpy"], "callable": "numpy.maximum"},
            {"language": "Python", "package": "Astropy", "version": runtime["astropy"], "callable": "astropy.units.Dex.to_value"},
        ],
    })


def _composition(row):
    """The explicitly declared composite identity of a reference row, or None when absent or incomplete.

    A chain of stock packages is a named reference only when its row declares every component (language, package,
    version and callable, none of them a Methods implementation) and the evaluated scope it is canonical for. Nothing
    is inferred from a symbol that merely looks like a chain.
    """
    declared = row.get("composition") if isinstance(row, dict) else None
    if not isinstance(declared, dict):
        return None
    scope, components = declared.get("scope"), declared.get("components")
    if not isinstance(scope, str) or not scope.strip() or not isinstance(components, list) or len(components) < 2:
        return None
    for component in components:
        if not isinstance(component, dict) or not all(
            isinstance(component.get(field), str) and component[field].strip() for field in _COMPONENT_FIELDS
        ):
            return None
        if is_owner_reference(component["package"], component["callable"]):
            return None
    return declared


def _composition_key(row, *, versions=True):
    return tuple((c["language"].casefold(), c["package"].casefold(), c["version"] if versions else None, c["callable"])
                 for c in row["composition"]["components"])


def _row_name(row):
    return row.get("implementationName") or row["name"]


def _identity(row):
    """Normalize display labels while preserving callable, language and version."""
    name = row.get("implementationName") or row["name"]
    symbol = row.get("symbol") or ""
    language = row["language"].casefold()
    if _composition(row):
        # The identity of a declared chain is its label, version string and every component, never its recorded text.
        chain = " > ".join(f"{package} {version} {call}" for _, package, version, call in _composition_key(row))
        return language, name.casefold(), row.get("version") or "", chain
    if symbol.startswith("BEADS toolbox.") or name == "Authors’ BEADS toolbox":
        name = "BEADS toolbox"
    elif symbol.startswith("sklearn.") or name.casefold() == "sklearn":
        name = "scikit-learn"
    elif symbol.startswith("pywt.") or name.casefold() == "pywt":
        name = "PyWavelets"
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
    # A declared composition replaces only the analytical-text test: an incomplete one is never a named implementation.
    declared = "composition" in row
    if declared and not _composition(row):
        return False
    # An external warning publishes a measured divergence; ``canonicalEligible: false`` says only that the row is not a
    # whole implementation and cannot replace the canonical reference. Neither implies the other.
    return (not row.get("implementationType") and not row.get("analyticalControl") and not row.get("externalWarning")
            and row.get("canonicalEligible") is not False
            and (declared or not _ANALYTICAL.search(symbol))
            and (declared or not _ANALYTICAL.search(name))
            and not is_owner_reference(name, symbol)
            and (bool(symbol) or bool(re.fullmatch(r"[a-z0-9][a-z0-9 _-]*", name, re.IGNORECASE))))


def _external_reference(direct, pipelines):
    counts = Counter()
    candidates = {}
    qualified_modes = {}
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
            if executed and not row.get("standaloneControl") and (
                native["referenceCheck"] == "pass" or scenario.get("reviewedLimit")
            ):
                qualified_modes.setdefault(key, []).append((mode, row))
            rank = (not (executed and row.get("verifiedStockReference")), bool(row.get("standaloneControl")),
                    not bool(executed), mode)
            if key not in candidates or rank < candidates[key][0]:
                candidates[key] = rank, row
    if not candidates:
        return None
    # Prefer a verified stock reference, then an exact identity qualified on
    # both native C++ routes. Preserve the chosen identity in incomplete modes.
    def priority(key):
        (stock, standalone, missing, mode), candidate = candidates[key]
        measured_modes = {source for source, row in qualified_modes.get(key, ()) if _same_reference(row, candidate, {})}
        return stock, standalone, len(measured_modes) != 2, missing, mode, -counts[key], key

    key = min(candidates, key=priority)
    return candidates[key][1]


def _same_reference(left, right, known_symbols, *, exact_version=True):
    if not left:
        return False
    if _composition(left) or _composition(right):
        # A declared chain matches only the same chain; a version-insensitive match keeps every package and callable.
        return bool(
            _composition(left) and _composition(right)
            and left["language"].casefold() == right["language"].casefold()
            and _row_name(left).casefold() == _row_name(right).casefold()
            and (not exact_version or left.get("version") == right.get("version"))
            and _composition_key(left, versions=exact_version) == _composition_key(right, versions=exact_version)
        )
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


def _declare_snv_reference(row):
    """The two measured NumPy calls form one adapted reference over SNV's option space."""
    if (not row or row.get("status") != "measured" or row.get("language") != "Python" or not row.get("version")
            or (row.get("symbol") or "").replace(" ", "") != SNV_REFERENCE_CALL.replace(" ", "")):
        return
    row.update(name="NumPy", implementationName="NumPy", symbol=SNV_REFERENCE_CALL, composition={
        "scope": "row centering and scaling with the declared ddof and unit scale for zero spread",
        "components": [{"language": "Python", "package": "NumPy", "version": row["version"], "callable": call}
                       for call in SNV_REFERENCE_CALL.split(" + ")],
    })
    row.pop("analyticalControl", None)


def attach_canonical_reference(method):
    """Describe the canonical identity and mark its actual operands in every run."""
    direct = method["scenarios"]
    pipelines = method.get("pipelineScenarios", [])
    scenarios = [*direct, *pipelines]
    known_symbols = {}
    internal = _INTERNAL_PREDICTION_CONTROLS.get(method["id"], ())
    alternatives = _NON_EQUIVALENT_PREDICTION_PACKAGES.get(method["id"], ())
    for scenario in scenarios:
        row = scenario.get("reference")
        for candidate in (row, *scenario.get("libraries", ())):
            if not candidate:
                continue
            package = (candidate.get("implementationName") or candidate.get("name", "")).casefold()
            if package in internal and candidate.get("language", "").casefold() == "python":
                candidate["analyticalControl"] = True
            if package in alternatives:
                candidate["canonicalEligible"] = False
            if pls_cox_numpy_control(method["id"], candidate):
                candidate.update(symbol=PLS_COX_NUMPY_CONTROL, analyticalControl=True)
            if (method["id"] == "models.sparse.sparse_pls_da"
                    and candidate.get("symbol") == SPARSE_PLS_DA_NUMPY_CONTROL):
                candidate["analyticalControl"] = True
        if method["id"] == "preprocessing.scatter.snv":
            _declare_snv_reference(row)
        if (method["id"] == "filters.spectral_quality" and row
                and row.get("symbol") == SPECTRAL_QUALITY_REFERENCE and row.get("language") == "Python"
                and row.get("name") == SPECTRAL_QUALITY_REFERENCE):
            row["name"] = "NumPy"
        if (method["id"] == "preprocessing.resampling.crop" and row and row.get("language") == "Python"
                and row.get("symbol") == "NumPy column slicing" and row.get("name") == "NumPy column slicing"):
            row.update(name="NumPy", symbol=POSITIONAL_CROP_REFERENCE)
        if (method["id"] == "models.multiblock.so_pls" and row
                and row.get("symbol") == "R multiblock::sopls fitted values at the full calibration component slice"):
            row.update(name="multiblock", symbol="multiblock::sopls")
            row.setdefault("note", "Fitted responses at the full calibration component slice.")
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
        composition = _composition(reference)
        if composition:
            name = _row_name(reference)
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
        if composition:
            # The scope travels with the chain so that no surface presents it as a universal substitute.
            display["composition"] = {"scope": composition["scope"],
                                      "components": [dict(component) for component in composition["components"]]}
            chain = " → ".join(f"{c['package']} {c['version']}" for c in composition["components"])
            display["note"] = " · ".join(filter(None, (
                f"Declared chain {chain}; canonical only for: {composition['scope']}", display.get("note"))))
        calls = {row["displaySymbol"] for scenario in scenarios if (row := scenario.get("reference"))
                 and row.get("displaySymbol") and _same_reference(row, measurement, known_symbols)}
        if len(calls) == 1:
            display["symbol"] = calls.pop()
            if not composition:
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
        if method["id"] == "models.regularized.continuum_regression":
            method["validation"]["category"] = "original"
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
        if row and not row.get("analyticalControl") and not _composition(row) and (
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
