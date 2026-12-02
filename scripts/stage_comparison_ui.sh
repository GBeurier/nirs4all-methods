#!/usr/bin/env bash
# Stage the released standalone nirs4all-ui browser package for Sphinx.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
destination="$repo/docs/_build/ui"
mkdir -p "$destination"
cp "$repo/docs/comparison-ui/"package{,-lock}.json "$destination/"
# The standalone browser entry already bundles React and its license notices.
npm ci --prefix "$destination" --legacy-peer-deps --ignore-scripts --no-audit --no-fund
