#!/usr/bin/env bash
# Analyze an existing perf.data file; write text reports + folded stacks (+ optional SVG).
# Usage: perf_analyze_existing.sh <perf.data> <binary> <name-prefix>
# Example: perf_analyze_existing.sh perf_dist.data ./build/test_dist dist

set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <perf.data> <binary> <name-prefix>" >&2
  echo "  Writes: perf_report_<prefix>_self.txt, perf_report_<prefix>_caller.txt," >&2
  echo "          <prefix>.folded, [<prefix>.svg], perf_speedscope_<prefix>.txt" >&2
  exit 1
fi

PERF_DATA="$1"
BINARY="$2"
PREFIX="$3"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
FLAMEGRAPH_DIR="${FLAMEGRAPH_DIR:-$REPO_ROOT/FlameGraph-master}"

SELF_OUT="perf_report_${PREFIX}_self.txt"
CALLER_OUT="perf_report_${PREFIX}_caller.txt"
FOLDED_OUT="${PREFIX}.folded"
SVG_OUT="${PREFIX}.svg"
SPEEDSCOPE_NOTE="perf_speedscope_${PREFIX}.txt"
SCRIPT_LOG="perf_script_${PREFIX}.log"

if [ ! -f "$PERF_DATA" ]; then
  echo "error: not found: $PERF_DATA" >&2
  exit 1
fi

if [ ! -x "$BINARY" ]; then
  echo "error: binary not executable: $BINARY" >&2
  exit 1
fi

if ! command -v perf >/dev/null 2>&1; then
  echo "error: perf not in PATH" >&2
  exit 1
fi

echo "==> perf report (self) -> $SELF_OUT"
perf report -i "$PERF_DATA" --stdio --no-children --sort symbol >"$SELF_OUT" 2>&1

echo "==> perf report (caller graph) -> $CALLER_OUT"
perf report -i "$PERF_DATA" --stdio -g graph,0.5,caller >"$CALLER_OUT" 2>&1

STACKCOLLAPSE="$FLAMEGRAPH_DIR/stackcollapse-perf.pl"
FLAMEGRAPH_PL="$FLAMEGRAPH_DIR/flamegraph.pl"

if [ ! -f "$STACKCOLLAPSE" ]; then
  echo "warn: $STACKCOLLAPSE not found; skip folded/SVG (set FLAMEGRAPH_DIR=...)" >&2
  {
    echo "FlameGraph stackcollapse-perf.pl not found."
    echo "Install FlameGraph under: $FLAMEGRAPH_DIR"
    echo "Then re-run: $0 $PERF_DATA $BINARY $PREFIX"
  } >"$SPEEDSCOPE_NOTE"
else
  echo "==> perf script -> $FOLDED_OUT (log: $SCRIPT_LOG)"
  perf script -i "$PERF_DATA" 2>"$SCRIPT_LOG" | perl "$STACKCOLLAPSE" >"$FOLDED_OUT"

  if [ -f "$FLAMEGRAPH_PL" ]; then
    echo "==> flamegraph -> $SVG_OUT"
    perl "$FLAMEGRAPH_PL" "$FOLDED_OUT" >"$SVG_OUT"
  fi

  {
    echo "Speedscope: open the folded stacks file in https://www.speedscope.app/ or run:"
    echo "  npx --yes speedscope $FOLDED_OUT"
    echo ""
    echo "Generated: $(date -Iseconds 2>/dev/null || date)"
    echo "  $SELF_OUT"
    echo "  $CALLER_OUT"
    echo "  $FOLDED_OUT"
    [ -f "$SVG_OUT" ] && echo "  $SVG_OUT"
    echo "  $SCRIPT_LOG"
  } >"$SPEEDSCOPE_NOTE"
fi

echo "Done ($PREFIX)."
