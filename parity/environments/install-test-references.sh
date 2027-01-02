#!/usr/bin/env bash
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run with Python 3.11 after install-family-references.sh.
set -euo pipefail
root="$RUNNER_TEMP/n4m-family"
registry="$root/registry/bin/python"
python -m venv "$root/registry"
"$registry" -m pip install -r parity/environments/env-py-registry-v1/requirements.lock \
  pytest==9.2.0 mpmath==1.4.1 jsonschema==4.26.0 cloudpickle==3.1.3 pybaselines==1.2.1 PyWavelets==1.9.0

# The proof checks the clean Git checkout as well as the package version.
source_ref=$(sed -n 's/^auswahl @ git+//p' parity/environments/env-py-registry-v1/source-references.lock)
git clone --no-checkout "${source_ref%@*}" "$root/auswahl-source"
git -C "$root/auswahl-source" checkout --detach "${source_ref##*@}"
"$registry" -m pip install --no-deps -r parity/environments/env-py-registry-v1/source-references.lock

# The rank-refusal control is specific to the earlier ikpls NumPy implementation.
python -m venv "$root/ikpls6"
"$root/ikpls6/bin/python" -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 \
  pytest==9.2.0 pyyaml==6.0.5 cloudpickle==3.1.3
"$root/ikpls6/bin/python" -m pip install --no-deps ikpls==6.1.2

# PDS uses the pre-1.3 scikit-learn coefficient layout.
python -m venv "$root/pycaltransfer"
"$root/pycaltransfer/bin/python" -m pip install numpy==1.26.4 scipy==1.13.1 \
  scikit-learn==1.2.2 cloudpickle==3.1.3 matplotlib==3.11.2
"$root/pycaltransfer/bin/python" -m pip install --no-deps pycaltransfer==0.1.8

curl -fsSL --retry 3 https://codeload.github.com/ZataZhang/API_FOR_NIR_ANALYSIS/tar.gz/19dab21d87528fd3e9da4fed2c2294d882289737 \
  -o "$root/nirapi.tgz"
echo "5dc4624734c369199d639191ac40b0c801bab30ae9c20169b4f61841818b64ec  $root/nirapi.tgz" | sha256sum --check
mkdir -p "$root/nirapi"
tar -xzf "$root/nirapi.tgz" --strip-components=1 -C "$root/nirapi"

cran=https://cran.r-project.org/src/contrib
curl -fsSL --retry 3 "$cran/chillR_0.77.tar.gz" -o "$root/chillR.tgz" ||
  curl -fsSL --retry 3 "$cran/Archive/chillR/chillR_0.77.tar.gz" -o "$root/chillR.tgz"
echo "32c92b04bea4741a955e4e19d893fd2527ad50ca549e0fed8ffc1dc4496adb69  $root/chillR.tgz" | sha256sum --check
tar -xzf "$root/chillR.tgz" -C "$root" chillR/R/RMSEP_RPD.R
{
  echo "N4M_CHILLR_METRICS_SOURCE=$root/chillR/R/RMSEP_RPD.R"
  echo "N4M_QUALIFICATION_ENVS=$root"
  echo "N4M_REGISTRY_PYTHON=$registry"
  echo "CAMPAIGN_PARTIAL_PYTHON=$registry"
  echo "N4M_AUSWAHL_PYTHON=$registry"
  echo "N4M_SCIPY_FITPACK_PYTHON=$registry"
  echo "N4M_IKPLS6_PYTHON=$root/ikpls6/bin/python"
  echo "N4M_IKPLS_PYTHON=$root/profiles/bin/python"
  echo "PYTHONPATH=$root/auswahl-source:$root/dasp/src:${PYTHONPATH:-}"
} >> "$GITHUB_ENV"
