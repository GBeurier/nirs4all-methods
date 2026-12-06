#!/usr/bin/env bash
# Regenerate the catalog and Markdown from versioned inputs. Qualification
# evidence is supplied separately during the Sphinx build.
set -euo pipefail
cd "$(dirname "$0")/.."
python docs/_extras/build_methods.py --strict --no-bench
python docs/_extras/generate_scientific_reference_index.py
