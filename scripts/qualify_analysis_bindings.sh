#!/usr/bin/env bash
# Qualify the dedicated APIs with both optional analysis backends enabled.
set -euo pipefail

if [[ $# != 1 ]]; then
  printf 'Usage: %s <dedicated-evidence-directory>\n' "$0" >&2
  exit 2
fi

evidence_dir=$(realpath -m -- "$1")
cd "$(dirname "$0")/.."
revision=$(git rev-parse HEAD)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage"/{r-source,r-library,octave}

cmake --preset analysis-all -DN4M_BUILD_GIT_REVISION="$revision"
cmake --build --preset analysis-all --target n4m_c --parallel "${N4M_JOBS:-4}"
cmake --preset emscripten-analysis -DN4M_BUILD_GIT_REVISION="$revision"
cmake --build --preset emscripten-analysis --target n4m_wasm --parallel "${N4M_JOBS:-4}"
npm --prefix bindings/js run build
N4M_WASM_PRESET=emscripten-analysis npm --prefix bindings/js run stage:wasm

export N4M_LIB_DIR="$PWD/build/analysis-all/cpp/src"
export N4M_LIB_PATH="$N4M_LIB_DIR/libn4m.so"
export N4M_LIBRARY_PATH="$N4M_LIB_PATH"
export N4M_GENERATED_DIR="$PWD/build/analysis-all/generated"
export N4M_INCLUDE_DIR="$PWD/cpp/include"
export N4M_RUNTIME_RPATH="$N4M_LIB_DIR"
export LD_LIBRARY_PATH="$N4M_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
previous_r_libraries=${R_LIBS:-${R_LIBS_USER:-}}
export R_LIBS="$stage/r-library${previous_r_libraries:+:$previous_r_libraries}"

git archive "$revision:bindings/r/n4m" | tar -xf - -C "$stage/r-source"
N4M_R_LINK_PREBUILT=1 R CMD INSTALL --preclean --no-multiarch --no-staged-install \
  -l "$stage/r-library" "$stage/r-source"
git archive "$revision:bindings/matlab" | tar -xf - -C "$stage/octave"
(
  cd "$stage/octave"
  CC="${CC:-gcc}" CXX="${CXX:-g++}" octave-cli --no-gui --quiet --norc \
    --eval "build_mex({'n4m_spectral_mex','n4m_relative_gain_mex','n4m_diagnostic_statistics_mex','n4m_model_agnostic_shap_mex','n4m_composite_filter_mex','n4m_ranking_mex'});"
)

qualification_python="${N4M_QUALIFICATION_PYTHON:-python}"
build_rust_test() {
  local mode="$1"
  shift
  local messages="$stage/rust-$mode.jsonl"
  cargo test --locked --release -p n4m --test dedicated --no-run \
    --target-dir "$PWD/build/analysis-all/rust-$mode" --message-format json "$@" > "$messages" || return
  "$qualification_python" -c '
import json, sys
print(next(row["executable"] for row in map(json.loads, sys.stdin)
           if row.get("executable") and row["target"]["name"] == "dedicated"))
' < "$messages"
}
rust_linked=$(build_rust_test linked)
rust_dynamic=$(build_rust_test dynamic --no-default-features --features dynamic)

"$qualification_python" -m benchmarks.cross_binding.qualify_dedicated_bindings \
  --native "$N4M_LIB_PATH" --runtime-revision "$revision" \
  --octave-package "$stage/octave" --rust-linked "$rust_linked" \
  --rust-dynamic "$rust_dynamic" --out "$evidence_dir"
