#!/usr/bin/env bash
# Usage: perf_write_bundle.sh <perf.data> <binary> <output.txt>
# Writes stat (re-run), self/cumulative symbol reports, callgraph, and key-symbol grep.

set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <perf.data> <binary> <output.txt>" >&2
  exit 1
fi

PERF_DATA="$1"
BINARY="$2"
OUT="$3"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GUIDE_FILE="$REPO_ROOT/perf_report_guide_zh.txt"

if [ ! -f "$PERF_DATA" ]; then
  echo "error: perf data not found: $PERF_DATA" >&2
  exit 1
fi

if [ ! -x "$BINARY" ]; then
  echo "error: binary not found or not executable: $BINARY" >&2
  exit 1
fi

if ! command -v perf >/dev/null 2>&1; then
  echo "error: perf not found in PATH" >&2
  exit 1
fi

{
  echo "================================================================"
  echo "JSI_CAD perf analysis bundle"
  echo "Generated: $(date -Iseconds 2>/dev/null || date)"
  echo "Perf data:  $PERF_DATA"
  echo "Binary:     $BINARY"
  echo "================================================================"
  echo

  echo "===== perf stat -d (re-run for summary counters) ====="
  perf stat -d "$BINARY" 2>&1 || true
  echo

  echo "===== perf report: symbol overhead (self / no-children) ====="
  perf report -i "$PERF_DATA" --stdio --no-children --sort symbol 2>&1 || true
  echo

  echo "===== perf report: symbol overhead (cumulative / with children) ====="
  perf report -i "$PERF_DATA" --stdio --sort symbol 2>&1 || true
  echo

  echo "===== perf report: call graph (caller, top 150 lines) ====="
  perf report -i "$PERF_DATA" --stdio -g graph,0.5,caller 2>&1 | head -150 || true
  echo

  echo "===== key symbols (grep, self report) ====="
  perf report -i "$PERF_DATA" --stdio --no-children 2>&1 | \
    grep -iE 'check_distance|minimum_distance|Evaluate|Construct|intersection|para_check|Prefix|gomp|OpenMP|CenterDistance|DersBasis|spline|dist|test_dist' || \
    echo "(no matching symbols in grep filter)"
  echo

  echo "===== quick table: top symbols by self overhead (first 35 data lines) ====="
  perf report -i "$PERF_DATA" --stdio --no-children --sort symbol 2>&1 | \
    awk '/^[[:space:]]*[0-9]+\.[0-9]+%/{print; c++; if(c>=35) exit}' || true
  echo

  echo "===== 如何阅读本报告（说明） ====="
  cat <<'GUIDE'
列含义:
  Children = 该函数加上其调用的子函数占采样比例（累计）
  Self     = 仅在该函数内部采到的比例（看热点优先看 Self）
  Symbol   = 函数名；十六进制地址多在 libgomp/libc 内且无符号

推荐阅读顺序:
  1) perf stat 段: time elapsed、CPUs utilized、IPC、LLC-load-misses
  2) symbol (self / no-children): 每个函数自身占比，回答「哪个函数占多少」
  3) symbol (cumulative): 累计占比；OpenMP 程序顶层常接近 100% 在 libgomp
  4) key symbols grep: 本项目的 dist/eval/intersect 相关符号

dist 测试常见结论（OpenMP 版本）:
  - libgomp 累计占比很高: 采样常落在并行 worker/调度，不等于业务只占 1%
  - check_distance_of_aabbs Self 约 1~2% 仍可能是瓶颈（全量扫 (i,j)）
  - CenterDistanceSq(inlined)、EvaluateOneUV、minimum_distance 可参考 grep 段
  - 优化除改代码外，可试 OMP_NUM_THREADS、OMP_PROC_BIND=close、OMP_PLACES=cores

常用命令（重新生成）:
  make profile-perf
  perf record -g --call-graph dwarf,8192 -F 997 -o perf_dist.data -- ./build/test_dist
  make perf-bundle-dist
  less perf_dist_full_bundle.txt

完整说明见本 bundle 末尾「perf_report_guide_zh.txt」一节。

GUIDE
  echo

  if [ -f "$GUIDE_FILE" ]; then
    echo "===== perf_report_guide_zh.txt（完整说明） ====="
    cat "$GUIDE_FILE"
    echo
  fi

  echo "================================================================"
  echo "End of bundle"
  echo "================================================================"
} >"$OUT" 2>&1

echo "Wrote $OUT ($(wc -c <"$OUT" | tr -d ' ') bytes)"
