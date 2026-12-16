#!/usr/bin/env bash
# Release-only environments for the historical catalog profiles.
set -euo pipefail
root="$RUNNER_TEMP/n4m-family"
mkdir -p "$root"
for lane in profiles legacy dipls; do
  python -m venv "$root/$lane"
  py="$root/$lane/bin/python"
  args=()
  if [[ $lane == profiles ]]; then
    args+=(--extra-index-url https://download.pytorch.org/whl/cpu)
  fi
  "$py" -m pip install --no-cache-dir --require-hashes --no-deps "${args[@]}" \
    -r "parity/environments/family-$lane.lock"
  "$py" -m pip check
done
fetch_source() {
  local repo=$1 revision=$2 sha=$3 target="$root/${1##*/}"
  curl -fsSL --retry 3 "https://codeload.github.com/$repo/tar.gz/$revision" -o "$target.tgz"
  echo "$sha  $target.tgz" | sha256sum --check
  mkdir -p "$target"
  tar -xzf "$target.tgz" --strip-components=1 -C "$target"
}
fetch_source paucablop/chemotools c7a53094c3b4ec789e3e4985c5bea95870426298 \
  38eceaab8c2e9007396487a2d1b04db2a3325a3d2ded4ac869bb07e57d04a83e
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+c7a53094c3 \
  "$root/profiles/bin/python" -m pip install --no-deps "$root/chemotools"
fetch_source dalcannon/PSNV-project fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc \
  9589ee10a862038322126dad350f2925f86c4c7231ebd08014d93c2f9ef3bdd7
# Both the Octave and R profiles come from this same verified upstream archive.
R CMD INSTALL --library="$R_LIBS_USER" "$root/PSNV-project/R"
Rscript --vanilla -e 'stopifnot(requireNamespace("PSNV", quietly = TRUE), packageVersion("PSNV") == "0.1.0")'
fetch_source makapania/dasp 929dea86755921b5668d6f6179037465eb22e324 \
  f55ba63c6c22e393c31812e61811a0e3415a07a21cee0b014d145d1a7d0bc48c
curl -fsSL --retry 3 https://raw.githubusercontent.com/Nshakib30/color-matching-ml/7a89d494e58b84ac31f31e2ffb4c326f060aabec/src/physics/color_metrics.py -o "$root/color_metrics.py"
echo "855e4dabfab1c401cddfc951ea62780bf4a651021e57f01cc96839d25d325284  $root/color_metrics.py" | sha256sum --check
python -m benchmarks.cross_binding.published_references.sources "$root/published"
{
  echo "CAMPAIGN_PYTHON=$root/profiles/bin/python"
  echo "CAMPAIGN_IMGAUG_PYTHON=$root/legacy/bin/python"
  echo "CAMPAIGN_NUMPY126_PYTHON=$root/legacy/bin/python"
  echo "CAMPAIGN_DIPLS_PYTHON=$root/dipls/bin/python"
  echo "N4M_S17A_COLOR_METRICS=$root/color_metrics.py"
  echo "N4M_S17A_PSNV_MATLAB=$root/PSNV-project/Matlab"
  echo "N4M_PUBLISHED_SOURCES=$root/published"
  echo "PYTHONPATH=$root/dasp/src:${PYTHONPATH:-}"
  echo "KERAS_BACKEND=torch"
} >> "$GITHUB_ENV"
