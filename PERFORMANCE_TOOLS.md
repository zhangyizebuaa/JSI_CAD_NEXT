# Performance Analysis Tools (Kunpeng CPU Path)

This project now supports three profiling layers:

1. In-code scope timers (`CAD_PROFILE=1`)
2. `perf` sampling counters
3. `gprof` call graph profiling

Use them together: timers locate slow phases, `perf` explains CPU bottlenecks, `gprof` shows call relationships.

## 1) In-code Scope Timers

### What it does
- Prints function scope elapsed time to stderr.
- Enabled only when `CAD_PROFILE` env var is set to a non-zero value.

### Where it is instrumented
- `evalWithCuda`
- `EG_spline2dDeriv_irrational`
- `EG_spline2dDeriv_irrational_opt`
- `minimum_distance`
- `check_distance_of_aabbs`
- `run_evaluation_and_construction_task_*`
- `intersection`
- `check_intersection_of_aabbs`

### How to use
```bash
make all
CAD_PROFILE=1 ./build/test_eval
CAD_PROFILE=1 ./build/test_dist
CAD_PROFILE=1 ./build/test_intersect
```

Output format:
```text
[cad-profile] check_distance_of_aabbs: 123.456789 ms
```

---

## 2) Linux perf (recommended first external tool)

### Why use
- Lowest friction on Linux.
- Good for hotspot and CPU micro-architecture analysis.
- Works well on OpenMP CPU workloads.

### Build with symbols
```bash
make profile-perf
```

### Quick metrics
```bash
make perf-stat-eval
make perf-stat-dist
make perf-stat-intersect
```

### Hot function report
```bash
perf record -g ./build/test_dist
perf report
```

Useful `perf stat` events:
```bash
perf stat -e cycles,instructions,cache-references,cache-misses,branches,branch-misses ./build/test_dist
```

---

## 3) gprof (call graph view)

### Why use
- Easy call-graph style view.
- Useful for validating "which function family dominates time".

### Build and run
```bash
make profile-gprof
./build/test_dist
gprof ./build/test_dist gmon.out > gprof_dist.txt
```

Repeat for other executables:
```bash
./build/test_eval
gprof ./build/test_eval gmon.out > gprof_eval.txt
```

> Note: gprof can be less accurate for heavily threaded OpenMP timing. Prefer `perf` for final decisions.

---

## Tool Comparison

- `CAD_PROFILE`:
  - Best for: pipeline-phase timing and quick regression checks
  - Cost: very low setup, low runtime overhead
  - Limitation: no instruction/cache-level insight

- `perf`:
  - Best for: true hotspot + IPC/cache/branch analysis
  - Cost: medium
  - Limitation: needs familiarity with report symbols and call stacks

- `gprof`:
  - Best for: quick call graph overview
  - Cost: medium (needs `-pg` rebuild)
  - Limitation: weaker for modern highly-threaded profiling

---

## Suggested Workflow for This Project

1. `CAD_PROFILE=1 ./build/test_dist` to confirm slow phase.
2. `perf stat` for IPC/cache behavior.
3. `perf record -g` + `perf report` to find exact hot loops.
4. Optimize one hotspot.
5. Re-run `CAD_PROFILE` and `perf stat` to verify gain.
