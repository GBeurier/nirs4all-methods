#!/usr/bin/env bash
# Stage the released standalone nirs4all-ui browser package for Sphinx.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
npm install --prefix "$repo/docs/_build/ui" --no-save --ignore-scripts --no-audit --no-fund 'nirs4all-ui@~0.3.3'
