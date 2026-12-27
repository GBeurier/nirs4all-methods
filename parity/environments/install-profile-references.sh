#!/usr/bin/env bash
# Install the additional live reference profiles on the Linux qualification runners.
set -euo pipefail
python -m pip install --no-deps --require-hashes -r parity/environments/trendfitter.lock
python -m pip install --no-deps --require-hashes -r parity/environments/pydmd.lock
python -m pip install --no-deps --require-hashes -r parity/environments/differint.lock
# Voigt lines, detector noise and attenuated total reflection of the synthesis methods.
python -m pip install --no-deps --require-hashes -r parity/environments/synthesis-references.lock

# The registry's ikpls 1.x and NumPy 1.x remain unchanged.
python -m venv "$RUNNER_TEMP/ikpls"
ikpls="$RUNNER_TEMP/ikpls/bin/python"
"$ikpls" -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 pytest
"$ikpls" -m pip install --no-deps --require-hashes -r parity/environments/ikpls.lock
"$ikpls" -m pip check
echo "N4M_IKPLS_PYTHON=$ikpls" >> "$GITHUB_ENV"

archive="$RUNNER_TEMP/ml-pls-4.4.1.tgz"
curl -fsSL --retry 3 https://registry.npmjs.org/ml-pls/-/ml-pls-4.4.1.tgz -o "$archive"
echo "acfff57dce8c36053d87526d09ff09af8845d2f633944ba0793bd526f467a383  $archive" | sha256sum --check
root="$RUNNER_TEMP/ml-pls"
npm install --prefix "$root" --ignore-scripts --no-audit --no-fund "$archive"
node -e 'if (require(process.argv[1]).version !== "4.4.1") process.exit(1)' "$root/node_modules/ml-pls/package.json"
echo "N4M_ML_PLS_ROOT=$root" >> "$GITHUB_ENV"
