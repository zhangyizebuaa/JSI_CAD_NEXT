#!/usr/bin/env bash
# Run binary under perf record, then write analysis files (no second execution).
# Usage: run_with_perf.sh <omp_threads> <perf.data> <binary> <name-prefix> [write_bundle:0|1]

set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 <omp_threads> <perf.data> <binary> <name-prefix> [write_bundle]" >&2
  exit 1
fi

THREADS="$1"
PERF_DATA="$2"
BINARY="$3"
PREFIX="$4"
WRITE_BUNDLE="${5:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_NUM_THREADS="$THREADS"

PERF_RECORD_FLAGS="${PERF_RECORD_FLAGS:--g --call-graph dwarf,8192 -F 997}"

if ! command -v perf >/dev/null 2>&1; then
  echo "error: perf not found in PATH" >&2
  exit 1
fi

if [ ! -x "$BINARY" ]; then
  echo "error: binary not executable: $BINARY" >&2
  exit 1
fi

echo "==> perf record -> $PERF_DATA (OMP_NUM_THREADS=$THREADS)"
# shellcheck disable=SC2086
perf record $PERF_RECORD_FLAGS -o "$PERF_DATA" -- "$BINARY"

echo "==> perf analyze -> perf_report_${PREFIX}_*.txt ${PREFIX}.folded ..."
bash scripts/perf_analyze_existing.sh "$PERF_DATA" "$BINARY" "$PREFIX"

if [ "$WRITE_BUNDLE" = "1" ]; then
  echo "==> perf bundle -> perf_${PREFIX}_full_bundle.txt"
  bash scripts/perf_write_bundle.sh "$PERF_DATA" "$BINARY" "perf_${PREFIX}_full_bundle.txt"
fi

echo "==> done. See perf_report_${PREFIX}_self.txt, ${PREFIX}.folded, perf_speedscope_${PREFIX}.txt"
