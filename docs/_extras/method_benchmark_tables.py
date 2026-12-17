"""Replace the generated source slot with qualified method evidence."""

import re

VALIDATION_SLOT = "<!-- method-validation -->"

_SECTION_RE = re.compile(
    r"^### Benchmarks\b.*?(?=\n---\s*\n\s*_See also_:|\Z)",
    re.MULTILINE | re.DOTALL,
)


def replace_benchmark_section(markdown: str, new_block: str) -> str:
    """Fill the article slot, preserving developer material after the results."""
    if VALIDATION_SLOT in markdown:
        return markdown.replace(VALIDATION_SLOT, new_block.rstrip(), 1)
    if "### Benchmarks" in markdown:
        return _SECTION_RE.sub(lambda _: new_block.rstrip() + "\n", markdown, count=1)
    return markdown
