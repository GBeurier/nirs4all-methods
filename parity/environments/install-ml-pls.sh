#!/usr/bin/env bash
# Install the ml-pls reference and publish its folder as N4M_ML_PLS_ROOT.
set -euo pipefail
archive="$RUNNER_TEMP/ml-pls-4.4.1.tgz"
curl -fsSL --retry 3 https://registry.npmjs.org/ml-pls/-/ml-pls-4.4.1.tgz -o "$archive"
echo "acfff57dce8c36053d87526d09ff09af8845d2f633944ba0793bd526f467a383  $archive" | sha256sum --check
root="$RUNNER_TEMP/ml-pls"
npm install --prefix "$root" --ignore-scripts --no-audit --no-fund "$archive"
node -e 'if (require(process.argv[1]).version !== "4.4.1") process.exit(1)' "$root/node_modules/ml-pls/package.json"
echo "N4M_ML_PLS_ROOT=$root" >> "$GITHUB_ENV"
