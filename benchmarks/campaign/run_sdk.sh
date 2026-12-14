#!/usr/bin/env bash
# Use the phase-one interpreter recorded for each stock lane, then invoke the
# independent, frozen SDK process. The two Python environments must not mix.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cli=$1
out=$2
shift 2
: "${METHODS_ROOT:?}" "${TMPDIR:?}" "${CAMPAIGN_PYTHON:?}" "${CAMPAIGN_CONDA:?}"
: "${CAMPAIGN_SDK_ENV:?Point this at the frozen catalog environment script}"
cd "$METHODS_ROOT"
export PYTHONPATH="$here:$METHODS_ROOT/benchmarks/campaign:$METHODS_ROOT:$METHODS_ROOT/bindings/python/src${CAMPAIGN_REFERENCE_PYTHONPATH:+:$CAMPAIGN_REFERENCE_PYTHONPATH}"
export N4M_RSCRIPT="$CAMPAIGN_CONDA/bin/Rscript" N4M_OCTAVE="$CAMPAIGN_CONDA/bin/octave-cli"
export N4M_VSN_OCTAVE="$N4M_OCTAVE" OCTAVE_HOME="$CAMPAIGN_CONDA" OCTAVE_EXEC_HOME="$CAMPAIGN_CONDA"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export LC_ALL=C.UTF-8 TZ=UTC PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"/{pairs,hosts,logs}
fail=0
stock() (
    local label=$1 base=${1#reflectance-}
    local profile=dev-release
    [[ $base != current-mixed ]] || profile=analysis-all
    N4M_LIB_PATH=$(realpath "build/$profile/cpp/src/libn4m.so")
    export N4M_LIB_PATH N4M_LIBRARY_PATH="$N4M_LIB_PATH"
    N4M_EXPECTED_LIBRARY_SHA256=$(sha256sum "$N4M_LIB_PATH"|cut -d' ' -f1)
    export N4M_EXPECTED_LIBRARY_SHA256
    export R_LIBS="${CAMPAIGN_REFERENCE_R_LIBS:-$CAMPAIGN_CONDA/lib/R/library}"
    case $base in
        partial-outputs|current-r-metrics|current-mixed) export R_LIBS="$CAMPAIGN_R_MDAT015_LIBS";;
        s17a-mdatools016|s17b) export R_LIBS="$CAMPAIGN_R_MDAT016_LIBS";;
        current-keras) export KERAS_BACKEND=torch;;
    esac
    local py
    py=$("$CAMPAIGN_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["signature"]["commands"][0][0])' "$cli/state/$label.json") || return
    "$py" "$here/reference_tasks.py" "$cli/raw/$label.json" "$out/pairs"
)
sdk() (
    local label=$1 host=$2
    source "$CAMPAIGN_SDK_ENV"
    local entry=()
    case $host in
        r) entry=(--entry "$RS/tests/qualification/catalog.R");;
        octave) entry=(--entry "$CORE/tests/parity/catalog/catalog_octave.m");;
    esac
    "$SDKPY" "$here/sdk_runner.py" "$host" "$out/pairs/$label.tasks" "$out/hosts/$label.$host" \
      --runner "$CT/examples/catalog_runner" --manifest "$B/manifest.json" "${entry[@]}"
)
for lane in "$@"; do
    echo "$lane"
    if [[ ${SDK_ONLY:-0} != 1 ]]; then
        stock "$lane" >"$out/logs/$lane.stock" 2>&1 || { fail=1; echo "$lane stock failed"; continue; }
    fi
    for host in python r octave; do
        if grep -q "\"sdk\": \"$host\"" "$out/pairs/$lane.tasks"; then
            sdk "$lane" "$host" >"$out/logs/$lane.$host" 2>&1 || { fail=1; echo "$lane $host failed"; }
        fi
    done
done
exit "$fail"
