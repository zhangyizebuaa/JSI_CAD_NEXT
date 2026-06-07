#!/usr/bin/env bash
# Sweep OMP_NUM_THREADS and find best wall time for test_dist / test_eval / test_intersect.
#
# Usage:
#   ./scripts/bench_omp_threads.sh [dist|eval|intersect|all]
#   THREADS="32 48 64 96" REPEATS=3 ./scripts/bench_omp_threads.sh dist
#   OUT=bench_48.txt ./scripts/bench_omp_threads.sh dist
#
# Requires: built binaries under ./build/ (run `make all` first).

set -euo pipefail

TARGET="${1:-dist}"
REPEATS="${REPEATS:-3}"
WARMUP="${WARMUP:-1}"
THREADS="${THREADS:-16 24 32 40 48 56 64 80 96 112 128 152 192 256 304 384 456 576}"
# Output: bench_omp_dist.txt (not bench_omp_dist_dist.txt)
OUT="${OUT:-}"
CSV="${CSV:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
OMP_PLACES="${OMP_PLACES:-cores}"

pick_binary() {
  case "$1" in
    dist)      echo "./build/test_dist" ;;
    eval)      echo "./build/test_eval" ;;
    intersect) echo "./build/test_intersect" ;;
    *) echo "unknown target: $1" >&2; exit 1 ;;
  esac
}

pick_time_regex() {
  case "$1" in
    eval) echo 'opted time \(CPU\) :' ;;
    *)    echo 'Check took' ;;
  esac
}

parse_ms() {
  local line="$1"
  local ms
  ms="$(echo "$line" | sed -n 's/.*: \([0-9.][0-9.]*\) ms.*/\1/p')"
  if [ -z "$ms" ]; then
    ms="$(echo "$line" | sed -n 's/.*Check took \([0-9.][0-9.]*\)ms.*/\1/p')"
  fi
  echo "$ms"
}

run_one() {
  local bin="$1"
  local t="$2"
  local regex="$3"
  local out
  out="$(OMP_NUM_THREADS="$t" OMP_PROC_BIND="$OMP_PROC_BIND" OMP_PLACES="$OMP_PLACES" \
    "$bin" 2>&1)" || { echo "RUN_FAILED"; return; }
  local line
  line="$(echo "$out" | grep -E "$regex" | tail -1)"
  parse_ms "$line"
}

bench_target() {
  local name="$1"
  local bin
  bin="$(pick_binary "$name")"
  if [ ! -x "$bin" ]; then
    echo "error: missing $bin — run: make all" >&2
    exit 1
  fi
  local regex
  regex="$(pick_time_regex "$name")"
  local out_file csv_file
  if [ -n "$OUT" ]; then
    out_file="${OUT%.txt}_${name}.txt"
  else
    out_file="bench_omp_${name}.txt"
  fi
  if [ -n "$CSV" ]; then
    csv_file="${CSV%.csv}_${name}.csv"
  else
    csv_file="bench_omp_${name}.csv"
  fi

  local -a thread_arr=($THREADS)
  local n_threads=${#thread_arr[@]}
  local runs_per=$((WARMUP + REPEATS))
  local total_runs=$((n_threads * runs_per))
  local t0
  t0=$(date +%s)

  echo "==> bench $name: $n_threads thread settings x $runs_per runs each = $total_runs executions (~${REPEATS} timed + ${WARMUP} warmup)"
  echo "    threads: $THREADS"
  echo "    writing: $out_file"

  {
    echo "OMP thread sweep — $name"
    echo "Binary:   $bin"
    echo "Repeats:  $REPEATS (+ $WARMUP warmup discard)"
    echo "Bind:     OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    echo "Threads:  $THREADS"
    echo "Date:     $(date -Iseconds 2>/dev/null || date)"
    echo ""
    printf "%-8s" "threads"
    local r
    for r in $(seq 1 "$REPEATS"); do
      printf " %10s" "run${r}_ms"
    done
    printf " %10s %10s %10s\n" "best_ms" "median_ms" "avg_ms"
    echo "------------------------------------------------------------------------"
  } >"$out_file"

  echo "threads,run1_ms,run2_ms,run3_ms,best_ms,median_ms,avg_ms" >"$csv_file"
  if [ "$REPEATS" -gt 3 ]; then
    # widen csv header dynamically — keep simple fixed header for 3, extend if needed
    :
  fi

  local best_t="" best_ms=""
  local -a rows

  local idx=0
  for t in $THREADS; do
    idx=$((idx + 1))
    echo "    [$idx/$n_threads] OMP_NUM_THREADS=$t ..."
    local -a samples=()
    local w
    for w in $(seq 1 "$WARMUP"); do
      run_one "$bin" "$t" "$regex" >/dev/null || true
    done
    local i ms
    for i in $(seq 1 "$REPEATS"); do
      ms="$(run_one "$bin" "$t" "$regex")"
      if [ -z "$ms" ] || [ "$ms" = "RUN_FAILED" ]; then
        echo "warn: $name threads=$t run $i failed" >&2
        ms="nan"
      fi
      samples+=("$ms")
    done

    local best median avg
    best="$(printf '%s\n' "${samples[@]}" | grep -v nan | sort -g | head -1)"
    avg="$(printf '%s\n' "${samples[@]}" | grep -v nan | awk '{s+=$1; n++} END {if(n) printf "%.6f", s/n; else print "nan"}')"
    median="$(printf '%s\n' "${samples[@]}" | grep -v nan | sort -g | awk '
      { a[NR]=$1 }
      END {
        if (NR==0) { print "nan"; exit }
        if (NR%2) print a[(NR+1)/2]; else print (a[NR/2]+a[NR/2+1])/2
      }')"

    printf "%-8s" "$t" >>"$out_file"
    for ms in "${samples[@]}"; do
      printf " %10s" "$ms" >>"$out_file"
    done
    printf " %10s %10s %10s\n" "$best" "$median" "$avg" >>"$out_file"
    echo "         -> best=${best} ms  median=${median} ms"

    if [ -n "$best" ] && [ "$best" != "nan" ]; then
      if [ -z "$best_ms" ] || awk -v a="$best" -v b="$best_ms" 'BEGIN { exit !(a < b) }'; then
        best_ms="$best"
        best_t="$t"
      fi
    fi
  done

  local t1 elapsed
  t1=$(date +%s)
  elapsed=$((t1 - t0))

  {
    echo ""
    echo "Summary: $n_threads thread settings, $total_runs program runs, wall ${elapsed}s"
    echo "BEST: OMP_NUM_THREADS=$best_t  (best_ms=$best_ms)"
    echo ""
    echo "Suggested Makefile / run:"
    case "$name" in
      dist)      echo "  make run_dist OMP_DIST_THREADS=$best_t" ;;
      eval)      echo "  make run_eval OMP_EVAL_THREADS=$best_t" ;;
      intersect) echo "  make run_intersect OMP_INTERSECT_THREADS=$best_t" ;;
    esac
  } >>"$out_file"

  echo "==> Wrote $out_file (best: threads=$best_t ms=$best_ms, total wall ${elapsed}s, $total_runs runs)"
  rows+=("$name:$best_t:$best_ms:$out_file")
}

case "$TARGET" in
  dist|eval|intersect) bench_target "$TARGET" ;;
  all)
    bench_target dist
    bench_target eval
    bench_target intersect
  ;;
  *)
    echo "Usage: $0 [dist|eval|intersect|all]" >&2
    exit 1
    ;;
esac

echo "Done."
