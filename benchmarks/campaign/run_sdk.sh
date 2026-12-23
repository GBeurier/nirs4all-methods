#!/usr/bin/env bash
# Use the phase-one interpreter recorded for each stock lane, then invoke the
# independent, frozen SDK process. The two Python environments must not mix.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# This lane needs the installed SDKs only, no archived CLI measurement.
if [[ ${1:-} == host-controllers ]]; then
    shift
    source "${CAMPAIGN_SDK_ENV:?Point this at the frozen catalog environment script}"
    export PYTHONPATH="$here/../..${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
    exec "$SDKPY" "$here/host_controllers.py" "$@"
fi
cli=$1
out=$2
shift 2
if (( $# == 1 )) && [[ $1 == --all ]]; then
    set -- \
        extended composed s17a-numpy126 s17a-mdatools016 s17a current-registry-models \
        current-r-metrics current-kernel-trejo current-diagnostics current-keras \
        current-mixed current-stock partial-outputs \
        compat-models-dipls compat-models-imgaug compat-models-onpls compat-models \
        s17b archived-spectra archived-folds archived-selection \
        archived-domain archived-diagnostics archived-prediction s16-r \
        s16-auswahl vsn-mba vsn-fruitnir draws-published \
        selectors-deterministic selectors-published reflectance-compat-models reflectance-partial-outputs \
        reflectance-s17a reflectance-s17a-numpy126 reflectance-s17a-mdatools016 reflectance-current-stock \
        reflectance-s17b reflectance-selectors reflectance-s16-r reflectance-s16-auswahl \
        reflectance-vsn-mba dedicated-fit projected-diagnostics projected-stability projected-onpls \
        projected-nipals projected-partial extra-current-stock extra-current-registry-models \
        extra-current-kernel-trejo extra-current-keras extra-current-diagnostics extra-current-mixed \
        extra-s17a extra-s17b extra-compat-models extra-compat-models-imgaug extra-partial-outputs projected-draws
fi
if (( $# == 0 )); then
    echo "Specify --all or one or more stock lane names" >&2
    exit 2
fi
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
    base=${base#extra-}
    local profile=dev-release
    local source_lane=$label
    local extra=()
    if [[ $label == dedicated-fit ]]; then source_lane=compat-models; extra=(--dedicated-fit); fi
    case $label in
        extra-*) source_lane=$base; extra=(--supplement);;
        projected-diagnostics) source_lane=archived-diagnostics; base=current-mixed; extra=(--projection "$label");;
        projected-draws) source_lane=draws-published; extra=(--projection "$label");;
        projected-spa) source_lane=selectors-deterministic; extra=(--projection "$label");;
        projected-stability) source_lane=selectors-published; extra=(--projection "$label");;
        projected-onpls) source_lane=compat-models-onpls; extra=(--projection "$label");;
        projected-nipals) source_lane=compat-models; extra=(--projection "$label");;
        projected-partial) source_lane=partial-outputs; extra=(--projection "$label");;
    esac
    [[ $base != current-mixed ]] || profile=analysis-all
    N4M_LIB_PATH=$(realpath "build/$profile/cpp/src/libn4m.so")
    export N4M_LIB_PATH N4M_LIBRARY_PATH="$N4M_LIB_PATH"
    N4M_EXPECTED_LIBRARY_SHA256=$(sha256sum "$N4M_LIB_PATH"|cut -d' ' -f1)
    export N4M_EXPECTED_LIBRARY_SHA256
    export R_LIBS="${CAMPAIGN_REFERENCE_R_LIBS:-$CAMPAIGN_CONDA/lib/R/library}"
    case $base in
        projected-partial|partial-outputs|current-r-metrics|current-mixed) export R_LIBS="$CAMPAIGN_R_MDAT015_LIBS";;
        s17a-mdatools016|s17b) export R_LIBS="$CAMPAIGN_R_MDAT016_LIBS";;
        current-keras) export KERAS_BACKEND=torch;;
    esac
    local py
    py=$("$CAMPAIGN_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["signature"]["commands"][0][0])' "$cli/state/$source_lane.json") || return
    "$py" "$here/reference_tasks.py" "$cli/raw/$source_lane.json" "$out/pairs" "${extra[@]}"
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
extended() (
    local host=$1
    source "$CAMPAIGN_SDK_ENV"
    local py=$CAMPAIGN_PYTHON
    if [[ $host == python ]]; then py=$SDKPY; fi
    PYTHONPATH="$here:$PYTHONPATH" "$py" "$here/extended.py" "$host" \
        "$(cat "$out/owner")" "$out/extended/$host.json"
)
for lane in "$@"; do
    echo "$lane"
    if [[ $lane == extended ]]; then
        mkdir -p "$out/extended"
        for host in python r octave wasm; do
            extended "$host" >"$out/logs/extended.$host" 2>&1 || { fail=1; echo "extended $host failed"; }
        done
        continue
    fi
    if [[ ${SDK_ONLY:-0} != 1 ]]; then
        stock "$lane" >"$out/logs/$lane.stock" 2>&1 || { fail=1; echo "$lane stock failed"; continue; }
    fi
    for host in python r octave; do
        if grep -q "\"sdk\": \"$host\"" "$out/pairs/$lane.tasks"; then
            sdk "$lane" "$host" >"$out/logs/$lane.$host" 2>&1 || { fail=1; echo "$lane $host failed"; }
        fi
    done
done
if (( fail == 0 )) && [[ " $* " == *" compat-models "* && " $* " == *" archived-domain "* && " $* " == *" archived-folds "* ]]; then
    "$CAMPAIGN_PYTHON" "$here/preset_proofs.py" prepare "$out"
    (
        source "$CAMPAIGN_SDK_ENV"
        PYTHONPATH="$here:$PYTHONPATH" "$SDKPY" "$here/sdk_runner.py" r "$out/presets/tasks" "$out/presets/r" \
            --runner "$CT/examples/catalog_runner" --manifest "$B/manifest.json" --entry "$RS/tests/qualification/catalog.R"
        PYTHONPATH="$here:$PYTHONPATH" "$SDKPY" "$here/sdk_runner.py" python "$out/presets/tasks" "$out/presets/python" \
            --runner "$CT/examples/catalog_runner" --manifest "$B/manifest.json"
    )
    "$CAMPAIGN_PYTHON" "$here/preset_proofs.py" evaluate "$out" "$cli"
fi
exit "$fail"
