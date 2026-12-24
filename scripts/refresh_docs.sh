#!/usr/bin/env bash
# Regenerate the catalog and Markdown from versioned inputs. Qualification
# evidence is supplied separately during the Sphinx build.
#
# With the output folder of a finished campaign, also import its results, build
# the site in docs/_build/html and check it against them:
#   scripts/refresh_docs.sh path/to/campaign/out
set -euo pipefail
campaign=${1:+$(realpath "$1")}
cd "$(dirname "$0")/.."
if [[ -n "$campaign" ]]; then
    python docs/_extras/import_campaign.py "$campaign"
fi
python docs/_extras/build_methods.py --strict --no-bench
python docs/_extras/generate_scientific_reference_index.py
if [[ -n "$campaign" ]]; then
    if [[ -z "${N4M_UI_PACKAGE_DIR:-}" ]]; then bash scripts/stage_comparison_ui.sh; fi
    python -m sphinx -W -E -b html docs docs/_build/html --keep-going
    digest=$(sha256sum docs/benchmarks/mf1/anchored-campaign.json.gz | cut -d' ' -f1)
    python scripts/check_reference_campaign_site.py docs/_build/html --sha256 "$digest"
    echo "Site digest for the publication: $digest"
fi
