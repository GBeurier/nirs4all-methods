#!/usr/bin/env bash
# Install the additional live reference profiles on the Linux qualification runners.
set -euo pipefail
python -m pip install --no-deps --require-hashes -r parity/environments/trendfitter.lock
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

# Keep the registry's scikit-learn 1.4 and SciPy 1.11 intact. These witnesses
# require multinomial newton-cholesky, quantile_method and SciPy's bootstrap RNG.
python -m venv "$RUNNER_TEMP/n4m-current-references"
current="$RUNNER_TEMP/n4m-current-references/bin/python"
"$current" -m pip install numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 pytest==9.2.0 \
  matplotlib==3.11.2 xarray==2026.9.0 h5netcdf==1.9.0 typing-extensions==4.16.0
"$current" -m pip install --no-deps --require-hashes -r parity/environments/pydmd.lock
"$current" -m pip check
echo "N4M_CURRENT_REFERENCES_PYTHON=$current" >> "$GITHUB_ENV"

bash "$(dirname "$0")/install-ml-pls.sh"
