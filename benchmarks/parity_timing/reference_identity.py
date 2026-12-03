"""Identify owner implementations in comparison manifests and historical columns."""

import re

_OWNER_NAME = re.compile(r"(?<![a-z0-9])(?:nirs[-_]?4[-_]?all|(?:lib)?n4m|pls4all|n4a)(?![a-z0-9])", re.IGNORECASE)


def is_owner_reference(*identifiers: str | None) -> bool:
    """Match package names, qualified symbols and serialized backend IDs."""
    return any(identifier and _OWNER_NAME.search(identifier) for identifier in identifiers)


def independent_implementation(review: dict) -> str | None:
    """Return a reviewed implementation only if it is named and outside Methods."""
    implementation = review.get("implementation")
    if isinstance(implementation, str) and implementation.strip() and not is_owner_reference(implementation):
        return implementation
    return None
