"""Read the preserved Markdown snapshot and replace benchmark sections in Sphinx."""

import json
import re
from pathlib import Path

SNAPSHOT_PATH = Path(__file__).with_name("method-benchmarks.json")

_SECTION_RE = re.compile(
    r"^### Benchmarks\b.*?(?=\n---\s*\n\s*_See also_:|\Z)",
    re.MULTILINE | re.DOTALL,
)

def load_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, str]:
    """Load historical blocks for the reproducible scientific Markdown generator."""
    return json.loads(path.read_text(encoding="utf-8"))["blocks"]


def replace_benchmark_section(markdown: str, new_block: str) -> str:
    """Swap the existing ``### Benchmarks`` section for ``new_block``.

    If the markdown has no Benchmarks heading (e.g. methods/index.md
    or a hand-written page), it is returned unchanged so the hook is
    safe to apply to every source under ``methods/``.
    """
    if "### Benchmarks" not in markdown:
        return markdown
    return _SECTION_RE.sub(lambda _: new_block.rstrip() + "\n", markdown, count=1)
