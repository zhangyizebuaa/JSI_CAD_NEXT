#!/usr/bin/env bash
# Record perf for JSI_CAD_NEXT and pack export for DevKit import / local review.
# Usage: devkit_run_perf.sh <dist|eval|intersect> [omp_threads]

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <dist|eval|intersect> [omp_threads]" >&2
  exit 1
fi

TARGET="$1"
THREADS="${2:-48}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

case "$TARGET" in
  dist) BIN=./build/test_dist; PREFIX=dist ;;
  eval) BIN=./build/test_eval; PREFIX=eval ;;
  intersect) BIN=./build/test_intersect; PREFIX=intersect ;;
  *) echo "unknown target: $TARGET" >&2; exit 1 ;;
esac

make build-perf "$BIN" >/dev/null

EXPORT_DIR="${REPO_ROOT}/devkit_export/${PREFIX}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EXPORT_DIR"

bash scripts/run_with_perf.sh "$THREADS" "${EXPORT_DIR}/perf_${PREFIX}.data" "$BIN" "$PREFIX" 1

cp "$BIN" "$EXPORT_DIR/"
for f in "perf_stat_${PREFIX}.txt" "perf_${PREFIX}_full_bundle.txt" \
         "perf_report_${PREFIX}_self.txt" "perf_report_${PREFIX}_caller.txt" \
         "${PREFIX}.folded" "${PREFIX}.svg"; do
  [ -f "$f" ] && cp "$f" "$EXPORT_DIR/"
done

cat >"$EXPORT_DIR/README_devkit.txt" <<EOF
JSI_CAD_NEXT perf export ($TARGET)
Binary: $REPO_ROOT/$BIN
OMP_NUM_THREADS=$THREADS
Build: make profile-perf

DevKit WebUI: 系统性能分析 -> 导入任务 (upload perf_${PREFIX}.data or this tar)
DevKit online: launch $BIN with OMP_NUM_THREADS=$THREADS (no perf in app args)
EOF

( cd "$(dirname "$EXPORT_DIR")" && tar -czf "$(basename "$EXPORT_DIR").tar.gz" "$(basename "$EXPORT_DIR")" )
echo "Export: ${EXPORT_DIR}.tar.gz"
