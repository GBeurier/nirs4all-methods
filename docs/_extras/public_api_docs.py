"""AST-backed public Python API metadata for generated documentation.

The documentation generator must never infer an import from an old binding
name or import ``n4m`` at build time: loading the package requires libn4m.
This module reads the source tree instead.  A name is public only when it is
listed in a module's ``__all__`` (or, for a module without ``__all__``, when it
is a non-private top-level definition or import).

``scan_public_api`` returns exports with their implementation kind and stable
source signature.  ``binding_for_catalog`` then joins a catalog record to its
Python entry point: the generated ``n4m.roles`` class that carries the same
method ID, or the function the record declares when it has no estimator role.
Nothing is matched by name, because several methods share a short name (the
SNV transform and the SNV measure of ``n4m.metrics.preflight``).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


DEFAULT_N4M_SOURCE = (
    Path(__file__).resolve().parents[2] / "bindings" / "python" / "src" / "n4m"
)
DEFAULT_R_SOURCE = Path(__file__).resolve().parents[2] / "bindings" / "r" / "n4m"
DEFAULT_MATLAB_SOURCE = (
    Path(__file__).resolve().parents[2] / "bindings" / "matlab" / "+n4m"
)


@dataclass(frozen=True)
class PublicParameter:
    """A stable source-level callable parameter."""

    name: str
    annotation: str | None
    default: str | None
    kind: str

    @property
    def required(self) -> bool:
        return self.default is None and self.kind not in {"vararg", "varkw"}


@dataclass(frozen=True)
class PublicSymbol:
    """One source-verified public symbol.

    ``signature`` is the source-level call signature for functions and
    classes.  It is intentionally ``None`` for public constants and aliases
    whose implementation cannot be resolved statically.
    """

    module: str
    name: str
    kind: str
    signature: str | None
    source: str
    parameters: tuple[PublicParameter, ...] = ()
    source_line: int | None = None
    method_id: str | None = None

    @property
    def import_statement(self) -> str:
        return f"from {self.module} import {self.name}"


@dataclass(frozen=True)
class CrossBindingSymbol:
    """A source-verified current R or MATLAB public callable."""

    language: str
    name: str
    kind: str
    signature: str | None
    source: str
    parameters: tuple[PublicParameter, ...] = ()


class CrossBindingIndex:
    """Public source index for one non-Python binding package."""

    def __init__(self, language: str, symbols: Iterable[CrossBindingSymbol]) -> None:
        self.language = language
        ordered = sorted(symbols, key=lambda item: (item.name, item.source))
        self._symbols = tuple(ordered)
        self._by_name = {item.name: item for item in ordered}

    @property
    def symbols(self) -> tuple[CrossBindingSymbol, ...]:
        return self._symbols

    def get(self, name: str) -> CrossBindingSymbol | None:
        return self._by_name.get(name)


class PublicApiIndex:
    """Lookup index returned by :func:`scan_public_api`."""

    def __init__(self, symbols: Iterable[PublicSymbol]) -> None:
        ordered = sorted(symbols, key=lambda item: (item.module, item.name))
        self._symbols = tuple(ordered)
        self._by_key = {(item.module, item.name): item for item in ordered}
        self._roles = {
            item.method_id: item
            for item in ordered
            if item.module == "n4m.roles" and item.method_id
        }

    @property
    def symbols(self) -> tuple[PublicSymbol, ...]:
        return self._symbols

    def get(self, module: str, name: str) -> PublicSymbol | None:
        return self._by_key.get((module, name))

    def role(self, method_id: str) -> PublicSymbol | None:
        """Return the generated ``n4m.roles`` class of one catalog method ID."""
        return self._roles.get(method_id)


@dataclass(frozen=True)
class _ModuleSource:
    name: str
    path: Path
    is_package: bool
    tree: ast.Module


class _SourceResolver:
    """Resolve aliases through the source tree without importing n4m."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._modules: dict[str, _ModuleSource] = {}
        self._resolving: set[tuple[str, str]] = set()

    def module(self, name: str) -> _ModuleSource | None:
        if name in self._modules:
            return self._modules[name]
        if not name.startswith("n4m"):
            return None
        suffix = name.split(".")[1:]
        directory = self.root.joinpath(*suffix)
        candidates = ((directory / "__init__.py", True),
                      (directory.with_suffix(".py"), False))
        for path, is_package in candidates:
            if not path.is_file():
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                return None
            source = _ModuleSource(name, path, is_package, tree)
            self._modules[name] = source
            return source
        return None

    @staticmethod
    def _literal_string_collection(node: ast.AST | None) -> set[str] | None:
        if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return None
        values: set[str] = set()
        for item in node.elts:
            if not isinstance(item, ast.Constant) or not isinstance(item.value, str):
                return None
            values.add(item.value)
        return values

    def exports(self, module_name: str) -> set[str]:
        module = self.module(module_name)
        if module is None:
            return set()
        declared_all: set[str] | None = None
        candidates: set[str] = set()
        for node in module.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_"):
                    candidates.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    public_name = alias.asname or alias.name
                    if alias.name != "*" and not public_name.startswith("_"):
                        candidates.add(public_name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    public_name = alias.asname or alias.name.split(".")[0]
                    if not public_name.startswith("_"):
                        candidates.add(public_name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        if target.id == "__all__":
                            parsed = self._literal_string_collection(value)
                            if parsed is not None:
                                declared_all = parsed
                        elif not target.id.startswith("_"):
                            candidates.add(target.id)
        return declared_all if declared_all is not None else candidates

    def _import_target(self, module: _ModuleSource, node: ast.ImportFrom) -> str | None:
        if node.level == 0:
            return node.module
        package = module.name if module.is_package else module.name.rpartition(".")[0]
        parts = package.split(".") if package else []
        up = node.level - 1
        if up > len(parts):
            return None
        base = parts[:len(parts) - up] if up else parts
        if node.module:
            base.extend(node.module.split("."))
        return ".".join(part for part in base if part)

    def _alias_target(self, module: _ModuleSource,
                      name: str) -> tuple[str, str] | None:
        for node in module.tree.body:
            if isinstance(node, ast.ImportFrom):
                target_module = self._import_target(module, node)
                if not target_module:
                    continue
                for alias in node.names:
                    if alias.name != "*" and (alias.asname or alias.name) == name:
                        return target_module, alias.name
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name) or target.id != name:
                        continue
                    if isinstance(node.value, ast.Name):
                        return module.name, node.value.id
                    if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                        imported_module = self._imported_module(module, node.value.value.id)
                        if imported_module:
                            return imported_module, node.value.attr
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                    and node.target.id == name and node.value is not None:
                if isinstance(node.value, ast.Name):
                    return module.name, node.value.id
                if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                    imported_module = self._imported_module(module, node.value.value.id)
                    if imported_module:
                        return imported_module, node.value.attr
        return None

    def _imported_module(self, module: _ModuleSource, alias_name: str) -> str | None:
        for node in module.tree.body:
            if isinstance(node, ast.ImportFrom):
                target_module = self._import_target(module, node)
                if not target_module:
                    continue
                for alias in node.names:
                    if (alias.asname or alias.name) == alias_name and alias.name != "*":
                        # ``from package import child as alias`` can name a
                        # submodule or a symbol.  Only treat it as a module if
                        # the corresponding source module exists.
                        candidate = f"{target_module}.{alias.name}"
                        if self.module(candidate) is not None:
                            return candidate
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    public_name = alias.asname or alias.name.split(".")[0]
                    if public_name == alias_name and self.module(alias.name) is not None:
                        return alias.name
        return None

    def definition(self, module_name: str, name: str) -> tuple[ast.AST, _ModuleSource] | None:
        key = (module_name, name)
        if key in self._resolving:
            return None
        self._resolving.add(key)
        try:
            module = self.module(module_name)
            if module is None:
                return None
            for node in module.tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                        and node.name == name:
                    return node, module
            target = self._alias_target(module, name)
            if target is None:
                return None
            return self.definition(*target)
        finally:
            self._resolving.remove(key)


def _default_text(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - ast.unparse exists on Python 3.11+
        return "..."


def _method_id(node: ast.ClassDef) -> str | None:
    """Read the catalog ID that a generated role class carries."""
    for item in node.body:
        if (
            isinstance(item, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_method_id" for t in item.targets)
            and isinstance(item.value, ast.Constant)
        ):
            return item.value.value
    return None


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str | None:
    """Format the callable surface, retaining ``/`` and bare ``*`` markers."""
    if isinstance(node, ast.ClassDef):
        init = next((item for item in node.body
                     if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None)
        if init is None:
            return "()"
        node = init
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.AST | None] = [None] * (len(positional) - len(args.defaults))
    defaults.extend(args.defaults)

    def render(arg: ast.arg, default: ast.AST | None, prefix: str = "") -> str:
        text = prefix + arg.arg
        if arg.annotation is not None:
            text += f": {_default_text(arg.annotation)}"
        if default is not None:
            equals = " = " if arg.annotation is not None else "="
            text += f"{equals}{_default_text(default)}"
        return text

    parts: list[str] = []
    positional_only: list[str] = []
    positional_or_keyword: list[str] = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        if arg.arg in {"self", "cls"}:
            continue
        rendered = render(arg, default)
        if index < len(args.posonlyargs):
            positional_only.append(rendered)
        else:
            positional_or_keyword.append(rendered)
    parts.extend(positional_only)
    if positional_only:
        parts.append("/")
    parts.extend(positional_or_keyword)
    if args.vararg is not None:
        parts.append(render(args.vararg, None, "*"))
    elif args.kwonlyargs:
        parts.append("*")
    parts.extend(render(arg, default)
                 for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg is not None:
        parts.append(render(args.kwarg, None, "**"))
    return "(" + ", ".join(parts) + ")"


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> tuple[PublicParameter, ...]:
    if isinstance(node, ast.ClassDef):
        init = next((item for item in node.body
                     if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None)
        if init is None:
            return ()
        node = init
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.AST | None] = [None] * (len(positional) - len(args.defaults))
    defaults.extend(args.defaults)
    parameters: list[PublicParameter] = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        if arg.arg in {"self", "cls"}:
            continue
        parameters.append(PublicParameter(
            arg.arg,
            _default_text(arg.annotation) if arg.annotation is not None else None,
            _default_text(default) if default is not None else None,
            "positional_only" if index < len(args.posonlyargs) else "positional",
        ))
    if args.vararg is not None:
        parameters.append(PublicParameter(
            args.vararg.arg,
            _default_text(args.vararg.annotation) if args.vararg.annotation is not None else None,
            None,
            "vararg",
        ))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        parameters.append(PublicParameter(
            arg.arg,
            _default_text(arg.annotation) if arg.annotation is not None else None,
            _default_text(default) if default is not None else None,
            "keyword_only",
        ))
    if args.kwarg is not None:
        parameters.append(PublicParameter(
            args.kwarg.arg,
            _default_text(args.kwarg.annotation) if args.kwarg.annotation is not None else None,
            None,
            "varkw",
        ))
    return tuple(parameters)


def scan_public_api(source_dir: Path = DEFAULT_N4M_SOURCE) -> PublicApiIndex:
    """Read public ``n4m`` exports and source-level signatures by AST.

    The returned index contains every exported name across role modules.  An
    unresolved alias remains represented as ``kind='value'`` so callers can
    report a binding-coverage gap instead of claiming it is callable.
    """
    resolver = _SourceResolver(source_dir)
    symbol_rows: list[PublicSymbol] = []
    for path in sorted(source_dir.rglob("*.py")):
        # Resolve only the public roles package exports, following their
        # generated definitions through AST. Internal role modules stay private.
        if "_impl" in path.parts or ("roles" in path.parts and path.name != "__init__.py"):
            continue
        rel = path.relative_to(source_dir).with_suffix("")
        parts = ["n4m", *rel.parts]
        if parts[-1] == "__init__":
            parts.pop()
        module_name = ".".join(parts)
        for name in sorted(resolver.exports(module_name)):
            resolved = resolver.definition(module_name, name)
            kind = "value"
            signature = None
            parameters: tuple[PublicParameter, ...] = ()
            source_line: int | None = None
            method_id: str | None = None
            source = path.relative_to(source_dir.parent).as_posix()
            if resolved is not None:
                node, origin = resolved
                source = origin.path.relative_to(source_dir.parent).as_posix()
                source_line = node.lineno
                if isinstance(node, ast.ClassDef):
                    kind = "class"
                    signature = _signature(node)
                    parameters = _parameters(node)
                    method_id = _method_id(node)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "function"
                    signature = _signature(node)
                    parameters = _parameters(node)
            symbol_rows.append(PublicSymbol(
                module_name, name, kind, signature, source, parameters,
                source_line, method_id,
            ))
    return PublicApiIndex(symbol_rows)


def _balanced_parentheses(text: str, opening: int) -> tuple[str, int] | None:
    """Return text inside the parenthesis at ``opening`` without evaluating it."""
    if opening >= len(text) or text[opening] != "(":
        return None
    depth = 0
    quote: str | None = None
    escaped = False
    for offset, char in enumerate(text[opening:], start=opening):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[opening + 1:offset], offset
    return None


def _split_signature_parameters(raw: str, language: str) -> tuple[PublicParameter, ...]:
    """Parse a lightweight source signature while retaining text defaults."""
    parts: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(raw + ","):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            part = raw[start:index].strip()
            if part:
                parts.append(part)
            start = index + 1

    parameters: list[PublicParameter] = []
    for part in parts:
        if part in {"...", "varargin"}:
            parameters.append(PublicParameter(part, None, None, "varkw"))
            continue
        name, separator, default = part.partition("=")
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", name):
            continue
        parameters.append(PublicParameter(
            name,
            None,
            default.strip() if separator else None,
            "positional",
        ))
    return tuple(parameters)


def scan_r_public_api(source_dir: Path = DEFAULT_R_SOURCE) -> CrossBindingIndex:
    """Read the current R package's exported functions without running R."""
    namespace = source_dir / "NAMESPACE"
    try:
        namespace_text = namespace.read_text(encoding="utf-8")
    except OSError:
        return CrossBindingIndex("r", ())
    exported = set(re.findall(r"(?m)^\s*export\(\s*([A-Za-z][A-Za-z0-9_.]*)\s*\)",
                              namespace_text))
    definitions: dict[str, tuple[str, Path]] = {}
    for path in sorted((source_dir / "R").glob("*.R")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for match in re.finditer(
                r"(?m)^\s*([A-Za-z][A-Za-z0-9_.]*)\s*(?:<-|=)\s*function\s*(\()",
                text):
            parsed = _balanced_parentheses(text, match.start(2))
            if parsed is None:
                continue
            raw, _ = parsed
            definitions.setdefault(match.group(1), (raw, path))
    symbols: list[CrossBindingSymbol] = []
    repository = source_dir.parents[2]
    for name in sorted(exported):
        definition = definitions.get(name)
        if definition is None:
            continue
        raw, path = definition
        raw = re.sub(r"\s+", " ", raw).strip()
        parameters = _split_signature_parameters(raw, "r")
        symbols.append(CrossBindingSymbol(
            "r", name, "function", f"({raw.strip()})",
            path.relative_to(repository).as_posix(), parameters,
        ))
    return CrossBindingIndex("r", symbols)


def scan_matlab_public_api(source_dir: Path = DEFAULT_MATLAB_SOURCE) -> CrossBindingIndex:
    """Read public ``+n4m`` MATLAB/Octave entry points without running MATLAB."""
    symbols: list[CrossBindingSymbol] = []
    repository = source_dir.parents[2]
    function_pattern = re.compile(
        r"(?m)^\s*function\s+(?:\[[^\]]+\]\s*=\s*|[A-Za-z][A-Za-z0-9_]*\s*=\s*)?"
        r"([A-Za-z][A-Za-z0-9_]*)\s*(\()?"
    )
    for path in sorted(source_dir.glob("*.m")):
        if path.name == "Contents.m":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        class_match = re.search(r"(?m)^\s*classdef\s+([A-Za-z][A-Za-z0-9_]*)", text)
        if class_match:
            symbols.append(CrossBindingSymbol(
                "matlab", class_match.group(1), "class", "(...)",
                path.relative_to(repository).as_posix(), (),
            ))
            continue
        function_match = function_pattern.search(text)
        if function_match is None:
            continue
        name = function_match.group(1)
        opening = function_match.start(2) if function_match.group(2) else -1
        parsed = _balanced_parentheses(text, opening) if opening >= 0 else None
        raw = re.sub(r"\s+", " ", parsed[0]).strip() if parsed is not None else ""
        symbols.append(CrossBindingSymbol(
            "matlab", name, "function", f"({raw})",
            path.relative_to(repository).as_posix(),
            _split_signature_parameters(raw, "matlab"),
        ))
    return CrossBindingIndex("matlab", symbols)


def _declared_binding(catalog_record: Mapping[str, Any]) -> tuple[str, str] | None:
    python = (catalog_record.get("bindings") or {}).get("python") or {}
    # The catalog calls this field ``class`` even for functions.
    module, name = python.get("module"), python.get("class")
    return (module, name) if module and name else None


def _fields(symbol: PublicSymbol) -> dict[str, Any]:
    return {
        "module": symbol.module,
        "symbol": symbol.name,
        "kind": symbol.kind,
        "signature": symbol.signature,
        "parameters": [
            {
                "name": parameter.name,
                "annotation": parameter.annotation,
                "default": parameter.default,
                "kind": parameter.kind,
                "required": parameter.required,
            }
            for parameter in symbol.parameters
        ],
        "source": symbol.source,
        "source_line": symbol.source_line,
        "import": symbol.import_statement,
    }


def binding_for_catalog(method: Mapping[str, Any], public: PublicApiIndex) -> dict[str, Any]:
    """Return the Python entry point of one catalog method.

    A method with an ``estimator`` block is the role class with its method ID, so
    the import accepts the parameters and presets of the catalog. A function that
    the record declares beside its role has its own parameters and is returned
    under ``function``. A method without a role uses the declared function.
    """
    method_id = method["method_id"]
    names = _declared_binding(method)
    declared = public.get(*names) if names else None
    if names and (declared is None or declared.kind not in {"class", "function"}):
        raise ValueError(f"{method_id}: catalog binding {'.'.join(names)} is not a public callable")
    symbol = public.role(method_id) if method.get("estimator") else declared
    if symbol is None:
        raise ValueError(f"{method_id}: no Python entry point carries this method ID")
    binding = _fields(symbol)
    if declared and (declared.source, declared.source_line) != (symbol.source, symbol.source_line):
        binding["function"] = _fields(declared)
    return binding


__all__ = [
    "binding_for_catalog",
    "CrossBindingIndex",
    "CrossBindingSymbol",
    "DEFAULT_N4M_SOURCE",
    "DEFAULT_MATLAB_SOURCE",
    "DEFAULT_R_SOURCE",
    "PublicApiIndex",
    "PublicParameter",
    "PublicSymbol",
    "scan_matlab_public_api",
    "scan_public_api",
    "scan_r_public_api",
]
