CXX             ?= g++
CXXFLAGS        ?= -O3 -g -fno-omit-frame-pointer -std=c++17 -fopenmp -fno-math-errno -I include/ -I src/
LDFLAGS         ?=
USE_ASCEND_ACL  ?= 0
ASCEND_HOME     ?= /usr/local/Ascend/ascend-toolkit/latest
PERF_CXXFLAGS   ?= -O3 -g -fno-omit-frame-pointer -std=c++17 -fopenmp -I include/ -I src/

# OpenMP runtime for `make run_*` (override: make run_dist OMP_DIST_THREADS=64)
OMP_PROC_BIND        ?= close
OMP_PLACES           ?= cores
OMP_DIST_THREADS     ?= 38
OMP_EVAL_THREADS     ?= 242
OMP_INTERSECT_THREADS ?= 248
OMP_RUN_ENV = OMP_PROC_BIND=$(OMP_PROC_BIND) OMP_PLACES=$(OMP_PLACES)

# make run_* : RUN_PERF=1 (default) runs under perf record + writes analysis files.
# Quick run without perf: make run_dist RUN_PERF=0
# Also write perf_*_full_bundle.txt each run: make run_dist RUN_PERF_BUNDLE=1
RUN_PERF         ?= 1
RUN_PERF_BUNDLE  ?= 0
PERF_RECORD_FLAGS ?= -g --call-graph dwarf,8192 -F 997
FLAMEGRAPH_DIR   ?= FlameGraph-master

# aarch64 (Kunpeng): -mcpu=native lets GCC use SVE2 auto-vectorization; no -ffast-math (precision-safe).
UNAME_M              := $(shell uname -m 2>/dev/null)
HOTSPOT_ISA_FLAGS    :=
ifeq ($(UNAME_M),aarch64)
HOTSPOT_ISA_FLAGS    := -mcpu=native -fno-math-errno
endif
# SVE auto-vector on common/distance; explicit SVE prefilters are limited to distance/intersection pair collect.
DIST_SVE_FLAGS       ?= -DJSI_CAD_EXPLICIT_SVE
INTERSECT_SVE_FLAGS  ?= -DJSI_CAD_EXPLICIT_SVE
COMMON_CXXFLAGS      ?= $(CXXFLAGS) $(HOTSPOT_ISA_FLAGS)
EVAL_CXXFLAGS        ?= $(CXXFLAGS)
INTERSECT_CXXFLAGS   ?= $(CXXFLAGS) $(HOTSPOT_ISA_FLAGS) $(INTERSECT_SVE_FLAGS)
DIST_CXXFLAGS        ?= $(CXXFLAGS) $(HOTSPOT_ISA_FLAGS) $(DIST_SVE_FLAGS)
# Legacy alias (no longer adds -ffast-math):
ifeq ($(DIST_NATIVE),1)
DIST_CXXFLAGS        += $(HOTSPOT_ISA_FLAGS)
endif

ifeq ($(USE_ASCEND_ACL),1)
	CXXFLAGS += -DUSE_ASCEND_ACL -I $(ASCEND_HOME)/include
	LDFLAGS += -L $(ASCEND_HOME)/lib64 -lacl
endif

all: build/test_eval build/test_intersect build/test_dist

prepare:
	@mkdir -p build

build/data_i11.o: include/nurbs_data.hpp examples/data/inter_case1-1_data.cu | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c examples/data/inter_case1-1_data.cu -o build/data_i11.o

build/data_i12.o: include/nurbs_data.hpp examples/data/inter_case1-2_data.cu | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c examples/data/inter_case1-2_data.cu -o build/data_i12.o

build/data_i21.o: include/nurbs_data.hpp examples/data/inter_case2-1_data.cu | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c examples/data/inter_case2-1_data.cu -o build/data_i21.o

build/data_i22.o: include/nurbs_data.hpp examples/data/inter_case2-2_data.cu | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c examples/data/inter_case2-2_data.cu -o build/data_i22.o

build/data_d1.o: include/nurbs_data.hpp examples/data/dist_case1.cu | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c examples/data/dist_case1.cu -o build/data_d1.o

build/data_d2.o: include/nurbs_data.hpp examples/data/dist_case2.cu | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c examples/data/dist_case2.cu -o build/data_d2.o

build/common.o: src/common/common.cu src/common/common.cuh | prepare
	$(CXX) $(COMMON_CXXFLAGS) -x c++ -c src/common/common.cu -o build/common.o

build/evaluation.o: src/evaluation/evaluation.cu src/evaluation/evaluation.cuh src/common/common.cuh | prepare
	$(CXX) $(EVAL_CXXFLAGS) -x c++ -c src/evaluation/evaluation.cu -o build/evaluation.o

build/distance_analysis.o: src/distance_analysis/distance_analysis.cu src/distance_analysis/distance_analysis.cuh src/evaluation/evaluation.cuh src/common/common.cuh | prepare
	$(CXX) $(DIST_CXXFLAGS) -x c++ -c src/distance_analysis/distance_analysis.cu -o build/distance_analysis.o

build/intersection.o: src/intersection/intersection.cu src/intersection/intersection.cuh src/evaluation/evaluation.cuh src/common/common.cuh | prepare
	$(CXX) $(INTERSECT_CXXFLAGS) -x c++ -c src/intersection/intersection.cu -o build/intersection.o

build/ascend_hotspots.o: src/ascend/ascend_hotspots.cpp src/ascend/ascend_hotspots.hpp | prepare
	$(CXX) $(CXXFLAGS) -x c++ -c src/ascend/ascend_hotspots.cpp -o build/ascend_hotspots.o

lib: build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/ascend_hotspots.o

data: build/data_i11.o build/data_i12.o build/data_i21.o build/data_i22.o build/data_d1.o build/data_d2.o

build/test_dist: lib data examples/distance_analysis_example.cu include/nurbs_data.hpp include/jsi_cad.hpp
	$(CXX) $(CXXFLAGS) -x c++ examples/distance_analysis_example.cu -x none build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/ascend_hotspots.o build/data_d1.o build/data_d2.o -o build/test_dist $(LDFLAGS)

.PHONY: run_dist run_eval run_intersect run-dist run-eval run-intersect \
	run_dist_fast run_eval_fast run_intersect_fast

ifeq ($(RUN_PERF),1)
run_dist: build-perf
	bash scripts/run_with_perf.sh $(OMP_DIST_THREADS) perf_dist.data ./build/test_dist dist $(RUN_PERF_BUNDLE)
else
run_dist: build/test_dist
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_DIST_THREADS) ./build/test_dist
endif

run-dist: run_dist

run_dist_fast:
	$(MAKE) run_dist RUN_PERF=0

build/test_intersect: lib data examples/intersection_example.cu include/nurbs_data.hpp include/jsi_cad.hpp
	$(CXX) $(CXXFLAGS) -x c++ examples/intersection_example.cu -x none build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/ascend_hotspots.o build/data_i11.o build/data_i12.o build/data_i21.o build/data_i22.o -o build/test_intersect $(LDFLAGS)

ifeq ($(RUN_PERF),1)
run_intersect: build-perf
	bash scripts/run_with_perf.sh $(OMP_INTERSECT_THREADS) perf_intersect.data ./build/test_intersect intersect $(RUN_PERF_BUNDLE)
else
run_intersect: build/test_intersect
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_INTERSECT_THREADS) ./build/test_intersect
endif

run-intersect: run_intersect

run_intersect_fast:
	$(MAKE) run_intersect RUN_PERF=0

build/test_eval: lib data examples/evaluation_example.cu include/nurbs_data.hpp include/jsi_cad.hpp
	$(CXX) $(CXXFLAGS) -x c++ examples/evaluation_example.cu -x none build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/ascend_hotspots.o build/data_d1.o -o build/test_eval $(LDFLAGS)

ifeq ($(RUN_PERF),1)
run_eval: build-perf
	bash scripts/run_with_perf.sh $(OMP_EVAL_THREADS) perf_eval.data ./build/test_eval eval $(RUN_PERF_BUNDLE)
else
run_eval: build/test_eval
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_EVAL_THREADS) ./build/test_eval
endif

run-eval: run_eval

run_eval_fast:
	$(MAKE) run_eval RUN_PERF=0

# Kunpeng DevKit CLI (user install under ~/KunpengDevKit)
DEVKIT_ROOT      ?= /home/zyz/KunpengDevKit
DEVKIT_VERSION   ?= 25.3.0
DEVKIT_HOME      ?= $(DEVKIT_ROOT)/DevKit-CLI-$(DEVKIT_VERSION)-Linux-Kunpeng

.PHONY: devkit-check devkit-perf-dist devkit-perf-eval devkit-perf-intersect

devkit-check:
	@test -x $(DEVKIT_HOME)/devkit || (echo "DevKit not found at $(DEVKIT_HOME)"; exit 1)
	$(DEVKIT_HOME)/devkit version
	$(DEVKIT_HOME)/devkit tuner -h | head -15

devkit-perf-dist: build/test_dist
	bash scripts/devkit_run_perf.sh dist $(OMP_DIST_THREADS)

devkit-perf-eval: build/test_eval
	bash scripts/devkit_run_perf.sh eval $(OMP_EVAL_THREADS)

devkit-perf-intersect: build/test_intersect
	bash scripts/devkit_run_perf.sh intersect $(OMP_INTERSECT_THREADS)

# Sweep OMP_NUM_THREADS; writes bench_omp_<target>.txt (override: THREADS="32 48 64" REPEATS=3)
.PHONY: bench-omp-dist bench-omp-eval bench-omp-intersect bench-omp-all
bench-omp-dist: build/test_dist
	bash scripts/bench_omp_threads.sh dist
bench-omp-eval: build/test_eval
	bash scripts/bench_omp_threads.sh eval
bench-omp-intersect: build/test_intersect
	bash scripts/bench_omp_threads.sh intersect
bench-omp-all: build/test_dist build/test_eval build/test_intersect
	bash scripts/bench_omp_threads.sh all

clean:
	rm -rf build/

profile-gprof:
	$(MAKE) clean
	$(MAKE) all CXXFLAGS="$(PERF_CXXFLAGS) -pg" LDFLAGS="$(LDFLAGS) -pg"

# Rebuild with -g (full clean). Used as step 1 of perf-full-*.
profile-perf:
	$(MAKE) clean
	$(MAKE) all CXXFLAGS="$(PERF_CXXFLAGS)" LDFLAGS="$(LDFLAGS)"

# Rebuild with -g without clean (after profile-perf or for incremental).
build-perf:
	$(MAKE) all CXXFLAGS="$(PERF_CXXFLAGS)" LDFLAGS="$(LDFLAGS)"

# ---------------------------------------------------------------------------
# Standalone perf workflow (make run_* already records+analyzes when RUN_PERF=1).
# Set PERF_FORCE=1 to always re-record on perf-record-* targets.
# ---------------------------------------------------------------------------
PERF_FORCE        ?= 0

.PHONY: perf-help perf-full-dist perf-full-eval perf-full-intersect perf-full-all \
	perf-stat-dist perf-stat-eval perf-stat-intersect perf-stat-all \
	perf-record-dist perf-record-eval perf-record-intersect perf-record-all \
	perf-bundle-dist perf-bundle-eval perf-bundle-intersect perf-bundle-all \
	perf-analyze-dist perf-analyze-eval perf-analyze-intersect perf-analyze-all \
	perf-record-bundle-dist

perf-help:
	@echo "Perf workflow (outputs in project root):"
	@echo ""
	@echo "  Default on every run (RUN_PERF=1):"
	@echo "    make run_dist             # perf record + perf_report_dist_*.txt + dist.folded"
	@echo "    make run_dist RUN_PERF=0  # program only, no perf"
	@echo "    make run_dist RUN_PERF_BUNDLE=1  # also perf_dist_full_bundle.txt"
	@echo "    make run_dist_fast        # alias for RUN_PERF=0"
	@echo ""
	@echo "  One-shot full report (+ perf stat + bundle):"
	@echo "    make perf-full-dist       # profile-perf + stat + record + bundle + analyze (dist)"
	@echo "    make perf-full-eval"
	@echo "    make perf-full-intersect"
	@echo "    make perf-full-all"
	@echo ""
	@echo "  Step by step:"
	@echo "    make profile-perf         # 1) clean build with -g"
	@echo "    make perf-stat-dist       # 2) -> perf_stat_dist.txt"
	@echo "    make perf-record-dist     # 3) -> perf_dist.data  (PERF_FORCE=1 to overwrite)"
	@echo "    make perf-bundle-dist     # 4) -> perf_dist_full_bundle.txt"
	@echo "    make perf-analyze-dist    # 5) -> perf_report_dist_*.txt dist.folded dist.svg ..."
	@echo ""
	@echo "  Speedscope: npx --yes speedscope dist.folded  (see perf_speedscope_dist.txt)"
	@echo "  Override threads: make perf-full-dist OMP_DIST_THREADS=64"
	@echo "  Force re-record:  make perf-record-dist PERF_FORCE=1"

# --- perf stat (writes text files); needs build-perf (-g). Run profile-perf once first. ---
perf-stat-dist: build-perf
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_DIST_THREADS) \
		perf stat -d ./build/test_dist 2> perf_stat_dist.txt
	@echo "Wrote perf_stat_dist.txt"

perf-stat-eval: build-perf
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_EVAL_THREADS) \
		perf stat -d ./build/test_eval 2> perf_stat_eval.txt
	@echo "Wrote perf_stat_eval.txt"

perf-stat-intersect: build-perf
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_INTERSECT_THREADS) \
		perf stat -d ./build/test_intersect 2> perf_stat_intersect.txt
	@echo "Wrote perf_stat_intersect.txt"

perf-stat-all: perf-stat-dist perf-stat-eval perf-stat-intersect

# --- perf record (writes perf_*.data) ---
perf-record-dist: build-perf
ifeq ($(PERF_FORCE),1)
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_DIST_THREADS) \
		perf record $(PERF_RECORD_FLAGS) -o perf_dist.data -- ./build/test_dist
else
	@test -f perf_dist.data || \
		( $(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_DIST_THREADS) \
		  perf record $(PERF_RECORD_FLAGS) -o perf_dist.data -- ./build/test_dist )
endif
	@echo "perf_dist.data ready"

perf-record-eval: build-perf
ifeq ($(PERF_FORCE),1)
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_EVAL_THREADS) \
		perf record $(PERF_RECORD_FLAGS) -o perf_eval.data -- ./build/test_eval
else
	@test -f perf_eval.data || \
		( $(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_EVAL_THREADS) \
		  perf record $(PERF_RECORD_FLAGS) -o perf_eval.data -- ./build/test_eval )
endif
	@echo "perf_eval.data ready"

perf-record-intersect: build-perf
ifeq ($(PERF_FORCE),1)
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_INTERSECT_THREADS) \
		perf record $(PERF_RECORD_FLAGS) -o perf_intersect.data -- ./build/test_intersect
else
	@test -f perf_intersect.data || \
		( $(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_INTERSECT_THREADS) \
		  perf record $(PERF_RECORD_FLAGS) -o perf_intersect.data -- ./build/test_intersect )
endif
	@echo "perf_intersect.data ready"

perf-record-all: perf-record-dist perf-record-eval perf-record-intersect

# --- bundle: stat re-run + self/cumulative reports -> one txt ---
perf-bundle-dist: perf-record-dist
	bash scripts/perf_write_bundle.sh perf_dist.data ./build/test_dist perf_dist_full_bundle.txt

perf-bundle-eval: perf-record-eval
	bash scripts/perf_write_bundle.sh perf_eval.data ./build/test_eval perf_eval_full_bundle.txt

perf-bundle-intersect: perf-record-intersect
	bash scripts/perf_write_bundle.sh perf_intersect.data ./build/test_intersect perf_intersect_full_bundle.txt

perf-bundle-all: perf-bundle-dist perf-bundle-eval perf-bundle-intersect
	@echo "Wrote perf_dist_full_bundle.txt perf_eval_full_bundle.txt perf_intersect_full_bundle.txt"

# Alias: force re-record + bundle (dist only).
perf-record-bundle-dist: profile-perf
	$(OMP_RUN_ENV) OMP_NUM_THREADS=$(OMP_DIST_THREADS) \
		perf record $(PERF_RECORD_FLAGS) -o perf_dist.data -- ./build/test_dist
	bash scripts/perf_write_bundle.sh perf_dist.data ./build/test_dist perf_dist_full_bundle.txt

# --- analyze existing perf_*.data (no re-run of test_*) ---
perf-analyze-dist: build-perf
	@test -f perf_dist.data || (echo "missing perf_dist.data — run: make perf-record-dist"; exit 1)
	bash scripts/perf_analyze_existing.sh perf_dist.data ./build/test_dist dist

perf-analyze-eval: build-perf
	@test -f perf_eval.data || (echo "missing perf_eval.data — run: make perf-record-eval"; exit 1)
	bash scripts/perf_analyze_existing.sh perf_eval.data ./build/test_eval eval

perf-analyze-intersect: build-perf
	@test -f perf_intersect.data || (echo "missing perf_intersect.data — run: make perf-record-intersect"; exit 1)
	bash scripts/perf_analyze_existing.sh perf_intersect.data ./build/test_intersect intersect

perf-analyze-all: perf-analyze-dist perf-analyze-eval perf-analyze-intersect
	@echo "Wrote perf_report_*_self.txt perf_report_*_caller.txt *.folded perf_speedscope_*.txt"

# --- full pipeline per target ---
perf-full-dist: profile-perf
	$(MAKE) perf-stat-dist
	$(MAKE) perf-record-dist PERF_FORCE=1
	$(MAKE) perf-bundle-dist
	$(MAKE) perf-analyze-dist
	@echo "=== perf-full-dist done ==="
	@echo "  perf_stat_dist.txt perf_dist.data perf_dist_full_bundle.txt"
	@echo "  perf_report_dist_self.txt perf_report_dist_caller.txt dist.folded"

perf-full-eval: profile-perf
	$(MAKE) perf-stat-eval
	$(MAKE) perf-record-eval PERF_FORCE=1
	$(MAKE) perf-bundle-eval
	$(MAKE) perf-analyze-eval
	@echo "=== perf-full-eval done ==="

perf-full-intersect: profile-perf
	$(MAKE) perf-stat-intersect
	$(MAKE) perf-record-intersect PERF_FORCE=1
	$(MAKE) perf-bundle-intersect
	$(MAKE) perf-analyze-intersect
	@echo "=== perf-full-intersect done ==="

perf-full-all: perf-full-dist perf-full-eval perf-full-intersect
	@echo "=== perf-full-all done ==="
