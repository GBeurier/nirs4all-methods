# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Record, while one nirs4all.run call executes, which third-party callables the SDK pipeline called and at which versions.

A sealed reference archive names the harness label it ran and the interpreter versions the recorder read; neither says
which callable the pipeline invoked or at which package version it ran. Inside an ``attesting`` block the recorder
counts the calls of the declared dotted callables while the SDK executes the pipeline and stores them, with the
install-record-verified package versions, under the run's runtime as ``execution_attestation``. The reference identity
proof (``reference_identity_proof.attestation_refusal``) accepts an archive as the canonical operand only through that
block; a fresh standalone call of the same callable is a witness, not an execution of the archive.

Opt-in and transparent: a run outside ``attesting``, or whose transform or augmenter operator is not declared, records
exactly what it recorded before. The counting wrapper calls the original callable with the original arguments and does not
change a value. The warnings the callable raises while it runs (SciPy's FITPACK "s too small" notice, for one) are
recorded with their counts under ``warnings`` and raised again unchanged, so neither the run nor a caller that records
warnings sees a difference.
The package records reuse the proof worker's install-record check, so the witness and the archived run are verified the
same way. The SDK serializes a function step as ``module.name`` and restores it by importing that path, so the counting
wrapper keeps the original's module and name and replaces it where the SDK, the public module and the harness find it.
"""

import functools
import importlib
import sys
import warnings
from contextlib import ExitStack, contextmanager
from importlib import metadata

from benchmarks.cross_binding.reference_identity_proof import (
    ATTESTATION,
    ATTESTATION_SCHEMA,
    worker_module,
)

_DECLARED = {}
_LAST = None
# The recipe nodes whose operator labels the callable under attestation: a transform, the augmenter of a batch, or a diagnostic.
NODES = ("transform", "augmenter", "diagnostic")


@contextmanager
def attesting(callables):
    """Attest the SDK runs whose transform or augmenter operator is a key of ``callables``: label -> callables they must call."""
    previous = dict(_DECLARED)
    _DECLARED.update({label: tuple(paths) for label, paths in callables.items()})
    try:
        yield
    finally:
        _DECLARED.clear()
        _DECLARED.update(previous)


def is_declared(operator):
    """Whether SDK runs of this operator label are being attested, so the callable has to run in the SDK's own process."""
    return bool(_DECLARED.get(operator))


def _warning_text(item):
    return f"{item.category.__name__}: {' '.join(str(item.message).split())}"


def canonical_declarations():
    """Every Python claim of the reference identity proof as ``label -> callables the SDK run must call``.

    The claim table is the single source: the label is the harness reference a sealed archive carries, the callables are
    the ones the proof's standalone witness calls. A label whose run never reaches those callables (a NumPy equation
    standing in for a package) records a call count of zero and the proof refuses it.
    """
    declared = {}
    for symbol, claim in worker_module().CLAIMS.items():
        if claim["language"] != "Python":
            continue
        for label in claim["labels"]:
            if declared.setdefault(label, tuple(claim["trace"])) != tuple(claim["trace"]):
                raise ValueError(f"{label} is claimed by {symbol} with another callable list")
    return declared


def _resolve(path):
    """The module (or class) that owns the dotted callable and its attribute name, as the proof worker resolves it."""
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            owner = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:-1]:
            owner = getattr(owner, name)
        return owner, parts[-1]
    raise ImportError(path)


def _put(namespace, key, value):
    """Bind ``key`` in a module, a class or a harness table."""
    if isinstance(namespace, dict):
        namespace[key] = value
    else:
        setattr(namespace, key, value)


@contextmanager
def _counting(path, counts, raised, tables):
    """Count the calls of a module or class callable, including captured references in harness tables."""
    owner, leaf = _resolve(path)
    inherited = leaf not in vars(owner)
    original = getattr(owner, leaf) if inherited else vars(owner)[leaf]

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        counts[path] = counts.get(path, 0) + 1
        caught = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                return original(*args, **kwargs)
        finally:
            for item in caught:
                text = _warning_text(item)
                raised[text] = raised.get(text, 0) + 1
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno, source=item.source)

    defining = sys.modules.get(getattr(original, "__module__", None))
    name = getattr(original, "__name__", None)
    sites = [(owner, leaf)]
    if defining is not None and defining is not owner and name and vars(defining).get(name) is original:
        sites.append((defining, name))
    sites += [(table, key) for table in tables for key, value in table.items() if value is original]
    for namespace, key in sites:
        _put(namespace, key, wrapper)
    try:
        yield
    finally:
        for namespace, key in sites:
            if inherited and namespace is owner:
                delattr(owner, key)          # the class never defined it: remove the instance-level shadow
            else:
                _put(namespace, key, original)


def _packages(paths):
    """Install-record-verified records of the distributions that own the callables, and of NumPy, the array backend."""
    owners = metadata.packages_distributions()
    worker = worker_module()
    records = {}
    for module in sorted({path.split(".")[0] for path in paths} | {"numpy"}):
        dist = owners[module][0]
        record = worker._distribution(dist)
        records[dist] = {key: record[key] for key in ("version", "module", "file_sha256", "record_verified") if key in record}
    return records


class _Observation:
    attestation = None

    def attach(self, route):
        """Pair the attestation with the route object the SDK run returned, so only that run's runtime carries it."""
        global _LAST
        _LAST = (route, self.attestation) if self.attestation else None


@contextmanager
def observe_sdk_run(recipe, tables=()):
    """Trace the declared callables of this recipe's transform, augmenter or diagnostic operator while the SDK run executes inside."""
    observation = _Observation()
    node = next((step for step in recipe.get("pipeline", ()) if step.get("id") in NODES), None)
    declared = _DECLARED.get(node.get("operator")) if node else None
    if not declared:
        yield observation
        return
    counts, raised = {}, {}
    with ExitStack() as stack:
        for path in declared:
            stack.enter_context(_counting(path, counts, raised, tables))
        yield observation
    observation.attestation = {"schema": ATTESTATION_SCHEMA, "callables": dict(counts), "packages": _packages(declared),
                               "warnings": dict(sorted(raised.items()))}


def attestation_for(route):
    """``{execution_attestation: ...}`` for the SDK run that returned ``route``, or nothing when none was declared for it."""
    return {ATTESTATION: _LAST[1]} if _LAST is not None and _LAST[0] is route else {}
