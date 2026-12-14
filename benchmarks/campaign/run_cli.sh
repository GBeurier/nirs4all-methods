#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export METHODS_ROOT="$(cd "$here/../.." && pwd)"
: "${CAMPAIGN_ARCHIVE:?Set the local qualification archive directory}"
: "${CAMPAIGN_CONDA:?Set the R and Octave prefix}"
: "${CAMPAIGN_NODE:?Set the Node executable}"
: "${TMPDIR:?Set a private scratch directory}"
export CAMPAIGN_PYTHON="${CAMPAIGN_PYTHON:-$CAMPAIGN_ARCHIVE/python/.venv/bin/python}"
export CAMPAIGN_FIXTURES="${CAMPAIGN_FIXTURES:-$CAMPAIGN_ARCHIVE/measurements/full-reference-campaign.JWrOJU2t}"
export PATH="$(dirname "$CAMPAIGN_PYTHON"):$(dirname "$CAMPAIGN_NODE"):$CAMPAIGN_CONDA/bin:$PATH"
export PYTHONPATH="$METHODS_ROOT:$METHODS_ROOT/bindings/python/src${CAMPAIGN_REFERENCE_PYTHONPATH:+:$CAMPAIGN_REFERENCE_PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export R_LIBS="${CAMPAIGN_REFERENCE_R_LIBS:-$CAMPAIGN_CONDA/lib/R/library}"
export N4M_RSCRIPT="$CAMPAIGN_CONDA/bin/Rscript" N4M_OCTAVE="$CAMPAIGN_CONDA/bin/octave-cli"
export N4M_VSN_OCTAVE="$N4M_OCTAVE" OCTAVE_HOME="$CAMPAIGN_CONDA" OCTAVE_EXEC_HOME="$CAMPAIGN_CONDA"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export LC_ALL=C.UTF-8 TZ=UTC
cd "$METHODS_ROOT"
exec "$CAMPAIGN_PYTHON" "$here/campaign.py" "$@"
