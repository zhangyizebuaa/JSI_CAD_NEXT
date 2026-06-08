#include "distance_analysis.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(JSI_CAD_EXPLICIT_SVE) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#define JSI_CAD_HAS_SVE 1
#define JSI_CAD_SVE_TOPK 1
#else
#define JSI_CAD_HAS_SVE 0
#define JSI_CAD_SVE_TOPK 0
#endif

#include "evaluation/evaluation.cuh"
#include "jsi_cad.hpp"
#include "common/profiler.hpp"

static int global_nuv = 64;
static int next_nuv = 16;
static int k_of_topk = 8;
static int max_layers = 4;
static bool use_time = false;

static constexpr float kDistInf = 1.0e30f;
static constexpr int kDistTile = 64;
static constexpr int kMaxPairsPerRound = 2048;

struct IdxPair {
  int i;
  int j;
};

struct PairRef {
  size_t chain;
  int slot;  // aligned patch index when side1.size()==side2.size()
  int i;
  int j;
};

struct DistChain {
  std::vector<AABBResult> side1;
  std::vector<AABBResult> side2;
};

static std::pair<size_t, size_t> find_aabb(size_t id, std::vector<AABBResult> &aabbs);

// Default on. CAD_DIST_PAIR_REFINE=0 restores legacy bilateral mask refine.
static bool dist_use_pair_refine() {
  const char *e = std::getenv("CAD_DIST_PAIR_REFINE");
  return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
}

static inline float CenterDistanceSq(size_t i, size_t j, const float *c1, const float *c2) {
  const float dx = c1[i * 3] - c2[j * 3];
  const float dy = c1[i * 3 + 1] - c2[j * 3 + 1];
  const float dz = c1[i * 3 + 2] - c2[j * 3 + 2];
  return dx * dx + dy * dy + dz * dz;
}

static inline void TopKPushSqDispatch(float *buf, int k, float d2);

#if JSI_CAD_HAS_SVE
static inline svfloat32_t CenterDistanceSqSVE(size_t i, int j, const float *c1, const float *c2, svbool_t pg) {
  const svint32_t x_idx = svindex_s32(j * 3, 3);
  const svint32_t y_idx = svindex_s32(j * 3 + 1, 3);
  const svint32_t z_idx = svindex_s32(j * 3 + 2, 3);
  const svfloat32_t x1 = svdup_f32(c1[i * 3]);
  const svfloat32_t y1 = svdup_f32(c1[i * 3 + 1]);
  const svfloat32_t z1 = svdup_f32(c1[i * 3 + 2]);
  const svfloat32_t dx = svsub_f32_x(pg, x1, svld1_gather_s32index_f32(pg, c2, x_idx));
  const svfloat32_t dy = svsub_f32_x(pg, y1, svld1_gather_s32index_f32(pg, c2, y_idx));
  const svfloat32_t dz = svsub_f32_x(pg, z1, svld1_gather_s32index_f32(pg, c2, z_idx));
  svfloat32_t d2 = svmul_f32_x(pg, dx, dx);
  d2 = svadd_f32_x(pg, d2, svmul_f32_x(pg, dy, dy));
  return svadd_f32_x(pg, d2, svmul_f32_x(pg, dz, dz));
}

static inline bool DistSVEBatchCannotEnterTopK(size_t i, int j, int j_end, const float *c1, const float *c2,
                                               float current_kth) {
  if (!std::isfinite(current_kth) || current_kth >= kDistInf) return false;
  const svbool_t pg = svwhilelt_b32(j, j_end);
  const float batch_min = svminv_f32(pg, CenterDistanceSqSVE(i, j, c1, c2, pg));
  const float eps = 1.0e-6f * std::max(1.0f, std::fabs(current_kth));
  return batch_min >= current_kth + eps;
}
#endif

static inline void TopKPushSq(float *buf, int k, float d2) {
  if (d2 >= buf[k - 1]) return;
  buf[k - 1] = d2;
  for (int t = k - 1; t > 0 && buf[t] < buf[t - 1]; --t) {
    const float tmp = buf[t];
    buf[t] = buf[t - 1];
    buf[t - 1] = tmp;
  }
}

static inline void TopKPushSq8(float *buf, float d2) {
  if (d2 >= buf[7]) return;
  buf[7] = d2;
  if (buf[7] < buf[6]) std::swap(buf[7], buf[6]);
  if (buf[6] < buf[5]) std::swap(buf[6], buf[5]);
  if (buf[5] < buf[4]) std::swap(buf[5], buf[4]);
  if (buf[4] < buf[3]) std::swap(buf[4], buf[3]);
  if (buf[3] < buf[2]) std::swap(buf[3], buf[2]);
  if (buf[2] < buf[1]) std::swap(buf[2], buf[1]);
  if (buf[1] < buf[0]) std::swap(buf[1], buf[0]);
}

static inline void TopKPushSqDispatch(float *buf, int k, float d2) {
  if (k == 8) {
    TopKPushSq8(buf, d2);
  } else {
    TopKPushSq(buf, k, d2);
  }
}

static std::vector<float> g_dist_thread_top_pool;

static float *DistThreadTopPool(int nthreads, int topk) {
  const size_t need = static_cast<size_t>(nthreads) * static_cast<size_t>(topk);
  if (g_dist_thread_top_pool.size() < need) {
    g_dist_thread_top_pool.assign(need, kDistInf);
  } else {
    std::fill(g_dist_thread_top_pool.begin(), g_dist_thread_top_pool.begin() + static_cast<std::ptrdiff_t>(need),
              kDistInf);
  }
  return g_dist_thread_top_pool.data();
}

static void gather_idx_kernel_host(int *data_out, size_t size, int max_num, const int *pos, const int *pre) {
  for (size_t i = 0; i < size; ++i) {
    if (pre[i] && pre[i] < max_num) data_out[pos[i] - 1] = static_cast<int>(i);
  }
}

static void construct_aabbs_distance_host(int un, int vn, const float *points, float *center, float *radius,
                                          float *diagonal) {
  const float k = 0.0f;
#pragma omp parallel for schedule(static) collapse(2) if (un * vn > 2048)
  for (int i = 0; i < un - 1; ++i) {
    for (int j = 0; j < vn - 1; ++j) {
      int id = i * (vn - 1) + j;
      int p0 = i * vn + j;
      int p1 = i * vn + j + 1;
      int p2 = (i + 1) * vn + j;
      int p3 = (i + 1) * vn + j + 1;
      float xmin =
          std::min(points[p0 * ONE_UV_SIZE], std::min(points[p1 * ONE_UV_SIZE],
                                                       std::min(points[p2 * ONE_UV_SIZE], points[p3 * ONE_UV_SIZE])));
      float ymin = std::min(points[p0 * ONE_UV_SIZE + 1],
                            std::min(points[p1 * ONE_UV_SIZE + 1],
                                     std::min(points[p2 * ONE_UV_SIZE + 1], points[p3 * ONE_UV_SIZE + 1])));
      float zmin = std::min(points[p0 * ONE_UV_SIZE + 2],
                            std::min(points[p1 * ONE_UV_SIZE + 2],
                                     std::min(points[p2 * ONE_UV_SIZE + 2], points[p3 * ONE_UV_SIZE + 2])));
      float xmax =
          std::max(points[p0 * ONE_UV_SIZE], std::max(points[p1 * ONE_UV_SIZE],
                                                       std::max(points[p2 * ONE_UV_SIZE], points[p3 * ONE_UV_SIZE])));
      float ymax = std::max(points[p0 * ONE_UV_SIZE + 1],
                            std::max(points[p1 * ONE_UV_SIZE + 1],
                                     std::max(points[p2 * ONE_UV_SIZE + 1], points[p3 * ONE_UV_SIZE + 1])));
      float zmax = std::max(points[p0 * ONE_UV_SIZE + 2],
                            std::max(points[p1 * ONE_UV_SIZE + 2],
                                     std::max(points[p2 * ONE_UV_SIZE + 2], points[p3 * ONE_UV_SIZE + 2])));
      float x_span = xmax - xmin + 2.0f * k;
      float y_span = ymax - ymin + 2.0f * k;
      float z_span = zmax - zmin + 2.0f * k;
      center[id * 3] = (xmin - k + xmax + k) / 2.0f;
      center[id * 3 + 1] = (ymin - k + ymax + k) / 2.0f;
      center[id * 3 + 2] = (zmin - k + zmax + k) / 2.0f;
      radius[id * 3] = x_span / 2.0f;
      radius[id * 3 + 1] = y_span / 2.0f;
      radius[id * 3 + 2] = z_span / 2.0f;
      diagonal[id] = std::sqrt(x_span * x_span + y_span * y_span + z_span * z_span);
    }
  }
}

AABBResult run_evaluation_and_construction_task(EvalAndConstructTask &task, CadStream stream) {
  CAD_PROFILE_SCOPE("run_evaluation_and_construction_task_dist");
  (void)stream;
  int nuv = task.nuv;
  float ustep = (task.ustop - task.ustart) / nuv;
  float vstep = (task.vstop - task.vstart) / nuv;
  int naabb_width = nuv - 1;

  float *results = static_cast<float *>(allocate_from_workspace(ONE_UV_SIZE * nuv * nuv * sizeof(float)));
  float *center = static_cast<float *>(allocate_from_workspace(3 * naabb_width * naabb_width * sizeof(float)));
  float *radius = static_cast<float *>(allocate_from_workspace(3 * naabb_width * naabb_width * sizeof(float)));
  float *diagonal = static_cast<float *>(allocate_from_workspace(naabb_width * naabb_width * sizeof(float)));

  EG_spline2dDeriv_irrational(task.d_ivec, task.d_data, ustep, vstep, task.ustart, task.vstart, nuv, results);
  construct_aabbs_distance_host(nuv, nuv, results, center, radius, diagonal);

  AABBResult res;
  res.naabb_width = naabb_width;
  res.d_aabb_center = center;
  res.d_aabb_radius = radius;
  res.d_aabb_diagonal = diagonal;
  res.eval_task_side = task.eval_task_side;
  res.ustart = task.ustart;
  res.vstart = task.vstart;
  res.ustop = task.ustop;
  res.vstop = task.vstop;
  res.nuv = task.nuv;
  return res;
}

CheckDistanceResult check_distance_of_aabbs(CheckDistanceTask t) {
  CAD_PROFILE_SCOPE("check_distance_of_aabbs");
  const size_t num_elements = t.aabb_cnt1 * t.aabb_cnt2;
  int *mask1 = static_cast<int *>(allocate_from_workspace(t.aabb_cnt1 * sizeof(int)));
  int *mask2 = static_cast<int *>(allocate_from_workspace(t.aabb_cnt2 * sizeof(int)));
  cadMemset(mask1, 0, t.aabb_cnt1 * sizeof(int));
  cadMemset(mask2, 0, t.aabb_cnt2 * sizeof(int));

  const float *__restrict c1 = t.d_aabb_layer1_center;
  const float *__restrict c2 = t.d_aabb_layer2_center;
  const int topk = std::max(1, k_of_topk);
  const size_t k_index = std::min(static_cast<size_t>(topk), num_elements) - 1;

  float kth_distance = 0.0f;
  float kth_sq = 0.0f;

  if (num_elements == 0) {
    CheckDistanceResult empty{};
    empty.d_mask_1 = mask1;
    empty.d_mask_2 = mask2;
    empty.naabbs_1 = t.aabb_cnt1;
    empty.naabbs_2 = t.aabb_cnt2;
    empty.h_kth_distance = 0.0f;
    return empty;
  }

  if (num_elements == 1) {
    kth_sq = CenterDistanceSq(0, 0, c1, c2);
    kth_distance = std::sqrt(kth_sq);
    mask1[0] = 1;
    mask2[0] = 1;
    CheckDistanceResult res;
    res.d_mask_1 = mask1;
    res.d_mask_2 = mask2;
    res.naabbs_1 = t.aabb_cnt1;
    res.naabbs_2 = t.aabb_cnt2;
    res.h_kth_distance = kth_distance;
    return res;
  }

#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  float *thread_top = DistThreadTopPool(nthreads, topk);
  const long long cnt1_ll = static_cast<long long>(t.aabb_cnt1);
  const long long cnt2_ll = static_cast<long long>(t.aabb_cnt2);

#ifdef _OPENMP
#pragma omp parallel if (num_elements > 4096)
  {
    const int tid = omp_get_thread_num();
    float *local = thread_top + static_cast<size_t>(tid) * static_cast<size_t>(topk);
#pragma omp for collapse(2) schedule(static) nowait
    for (long long i0 = 0; i0 < cnt1_ll; i0 += kDistTile) {
      for (long long j0 = 0; j0 < cnt2_ll; j0 += kDistTile) {
        const long long i1 = std::min(i0 + kDistTile, cnt1_ll);
        const long long j1 = std::min(j0 + kDistTile, cnt2_ll);
        for (long long i = i0; i < i1; ++i) {
          for (long long j = j0; j < j1; ++j) {
            TopKPushSqDispatch(local, topk, CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(j), c1, c2));
          }
        }
      }
    }
  }
#else
  float *local = thread_top;
  for (long long i0 = 0; i0 < cnt1_ll; i0 += kDistTile) {
    for (long long j0 = 0; j0 < cnt2_ll; j0 += kDistTile) {
      const long long i1 = std::min(i0 + kDistTile, cnt1_ll);
      const long long j1 = std::min(j0 + kDistTile, cnt2_ll);
      for (long long i = i0; i < i1; ++i) {
        for (long long j = j0; j < j1; ++j) {
          TopKPushSqDispatch(local, topk, CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(j), c1, c2));
        }
      }
    }
  }
#endif

  std::vector<float> merged(static_cast<size_t>(nthreads) * static_cast<size_t>(topk));
  size_t m = 0;
  for (int tid = 0; tid < nthreads; ++tid) {
    const float *src = thread_top + static_cast<size_t>(tid) * static_cast<size_t>(topk);
    for (int s = 0; s < topk; ++s) {
      if (src[s] < kDistInf) merged[m++] = src[s];
    }
  }
  if (m == 0) {
    kth_sq = 0.0f;
  } else {
    const size_t kk = std::min(k_index, m - 1);
    const auto k_end = merged.begin() + static_cast<std::ptrdiff_t>(kk) + 1;
    std::partial_sort(merged.begin(), k_end, merged.begin() + static_cast<std::ptrdiff_t>(m));
    kth_sq = merged[kk];
  }
  kth_distance = std::sqrt(kth_sq);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (num_elements > 4096)
  for (long long i0 = 0; i0 < cnt1_ll; i0 += kDistTile) {
    for (long long j0 = 0; j0 < cnt2_ll; j0 += kDistTile) {
      const long long i1 = std::min(i0 + kDistTile, cnt1_ll);
      const long long j1 = std::min(j0 + kDistTile, cnt2_ll);
      for (long long i = i0; i < i1; ++i) {
        const size_t iu = static_cast<size_t>(i);
        for (long long j = j0; j < j1; ++j) {
          const size_t ju = static_cast<size_t>(j);
          if (mask1[iu] && mask2[ju]) continue;
          if (CenterDistanceSq(iu, ju, c1, c2) <= kth_sq) {
            mask1[iu] = 1;
            mask2[ju] = 1;
          }
        }
      }
    }
  }
#else
  for (long long i0 = 0; i0 < cnt1_ll; i0 += kDistTile) {
    for (long long j0 = 0; j0 < cnt2_ll; j0 += kDistTile) {
      const long long i1 = std::min(i0 + kDistTile, cnt1_ll);
      const long long j1 = std::min(j0 + kDistTile, cnt2_ll);
      for (long long i = i0; i < i1; ++i) {
        const size_t iu = static_cast<size_t>(i);
        for (long long j = j0; j < j1; ++j) {
          const size_t ju = static_cast<size_t>(j);
          if (mask1[iu] && mask2[ju]) continue;
          if (CenterDistanceSq(iu, ju, c1, c2) <= kth_sq) {
            mask1[iu] = 1;
            mask2[ju] = 1;
          }
        }
      }
    }
  }
#endif

  CheckDistanceResult res;
  res.d_mask_1 = mask1;
  res.d_mask_2 = mask2;
  res.naabbs_1 = t.aabb_cnt1;
  res.naabbs_2 = t.aabb_cnt2;
  res.h_kth_distance = kth_distance;
  return res;
}

static int chain_aabb_count(const std::vector<AABBResult> &side) {
  int n = 0;
  for (const auto &a : side) {
    n += a.naabb_width * a.naabb_width;
  }
  return n;
}

// One patch per side: use workspace pointers directly (no merge).
static void chain_matrix_view(const DistChain &ch, const float **c1, const float **c2, int *n1, int *n2) {
  if (ch.side1.size() == 1 && ch.side2.size() == 1) {
    *n1 = ch.side1[0].naabb_width * ch.side1[0].naabb_width;
    *n2 = ch.side2[0].naabb_width * ch.side2[0].naabb_width;
    *c1 = ch.side1[0].d_aabb_center;
    *c2 = ch.side2[0].d_aabb_center;
    return;
  }
  static thread_local std::vector<float> buf1, buf2;
  int pos1 = 0;
  int pos2 = 0;
  int total1 = chain_aabb_count(ch.side1);
  int total2 = chain_aabb_count(ch.side2);
  buf1.resize(static_cast<size_t>(total1) * 3);
  buf2.resize(static_cast<size_t>(total2) * 3);
  for (const auto &a : ch.side1) {
    const int ec = a.naabb_width * a.naabb_width;
    cadMemcpy(buf1.data() + 3 * pos1, a.d_aabb_center, ec * 3 * sizeof(float), CadMemcpyKind::DeviceToHost);
    pos1 += ec;
  }
  for (const auto &a : ch.side2) {
    const int ec = a.naabb_width * a.naabb_width;
    cadMemcpy(buf2.data() + 3 * pos2, a.d_aabb_center, ec * 3 * sizeof(float), CadMemcpyKind::DeviceToHost);
    pos2 += ec;
  }
  *n1 = total1;
  *n2 = total2;
  *c1 = buf1.data();
  *c2 = buf2.data();
}

static float dist_merge_thread_top_kth_sq(float *thread_top, int nthreads, int topk, size_t num_elements) {
  std::vector<float> merged(static_cast<size_t>(nthreads) * static_cast<size_t>(topk));
  size_t m = 0;
  for (int tid = 0; tid < nthreads; ++tid) {
    const float *src = thread_top + static_cast<size_t>(tid) * static_cast<size_t>(topk);
    for (int s = 0; s < topk; ++s) {
      if (src[s] < kDistInf) merged[m++] = src[s];
    }
  }
  if (m == 0) return 0.0f;
  const size_t k_index = std::min(static_cast<size_t>(topk), num_elements) - 1;
  const size_t kk = std::min(k_index, m - 1);
  const auto k_end = merged.begin() + static_cast<std::ptrdiff_t>(kk) + 1;
  std::partial_sort(merged.begin(), k_end, merged.begin() + static_cast<std::ptrdiff_t>(m));
  return merged[kk];
}

static void dist_matrix_topk(int n1, int n2, const float *c1, const float *c2, float *thread_top, int topk,
                             int nthreads) {
  if (n1 <= 0 || n2 <= 0) return;
  const long long cnt1_ll = n1;
  const long long cnt2_ll = n2;
#ifdef _OPENMP
#pragma omp parallel if (static_cast<long long>(n1) * n2 > 4096)
  {
    const int tid = omp_get_thread_num();
    float *local = thread_top + static_cast<size_t>(tid) * static_cast<size_t>(topk);
#pragma omp for collapse(2) schedule(static) nowait
    for (long long i0 = 0; i0 < cnt1_ll; i0 += kDistTile) {
      for (long long j0 = 0; j0 < cnt2_ll; j0 += kDistTile) {
        const long long i1 = std::min(i0 + kDistTile, cnt1_ll);
        const long long j1 = std::min(j0 + kDistTile, cnt2_ll);
        for (long long i = i0; i < i1; ++i) {
#if JSI_CAD_HAS_SVE && JSI_CAD_SVE_TOPK
          if (topk == 8) {
            const int vl = static_cast<int>(svcntw());
            for (long long j = j0; j < j1; j += vl) {
              const long long je = std::min(j + vl, j1);
              if (DistSVEBatchCannotEnterTopK(static_cast<size_t>(i), static_cast<int>(j), static_cast<int>(je), c1,
                                              c2, local[7])) {
                continue;
              }
              for (long long jj = j; jj < je; ++jj) {
                TopKPushSq8(local, CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(jj), c1, c2));
              }
            }
            continue;
          }
#endif
          for (long long j = j0; j < j1; ++j) {
            TopKPushSqDispatch(local, topk, CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(j), c1, c2));
          }
        }
      }
    }
  }
#else
  float *local = thread_top;
  for (long long i0 = 0; i0 < cnt1_ll; i0 += kDistTile) {
    for (long long j0 = 0; j0 < cnt2_ll; j0 += kDistTile) {
      const long long i1 = std::min(i0 + kDistTile, cnt1_ll);
      const long long j1 = std::min(j0 + kDistTile, cnt2_ll);
      for (long long i = i0; i < i1; ++i) {
#if JSI_CAD_HAS_SVE && JSI_CAD_SVE_TOPK
        if (topk == 8) {
          const int vl = static_cast<int>(svcntw());
          for (long long j = j0; j < j1; j += vl) {
            const long long je = std::min(j + vl, j1);
            if (DistSVEBatchCannotEnterTopK(static_cast<size_t>(i), static_cast<int>(j), static_cast<int>(je), c1, c2,
                                            local[7])) {
              continue;
            }
            for (long long jj = j; jj < je; ++jj) {
              TopKPushSq8(local, CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(jj), c1, c2));
            }
          }
          continue;
        }
#endif
        for (long long j = j0; j < j1; ++j) {
          TopKPushSqDispatch(local, topk, CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(j), c1, c2));
        }
      }
    }
  }
#endif
}

static int dist_matrix_collect_pairs(int n1, int n2, const float *c1, const float *c2, float kth_sq, IdxPair *out,
                                     int max_out) {
  if (n1 <= 0 || n2 <= 0 || max_out <= 0) return 0;
#ifdef _OPENMP
  std::vector<std::vector<IdxPair>> thread_bufs;
#pragma omp parallel if (static_cast<long long>(n1) * n2 > 4096)
  {
    const int tid = omp_get_thread_num();
#pragma omp single
    { thread_bufs.resize(static_cast<size_t>(omp_get_num_threads())); }
    auto &local = thread_bufs[static_cast<size_t>(tid)];
#if JSI_CAD_HAS_SVE
#pragma omp for schedule(static) nowait
#else
#pragma omp for collapse(2) schedule(static) nowait
#endif
    for (int i = 0; i < n1; ++i) {
#if JSI_CAD_HAS_SVE
      const int vl = static_cast<int>(svcntw());
      const svfloat32_t kth = svdup_f32(kth_sq + 1.0e-5f);
      for (int j = 0; j < n2; j += vl) {
        const svbool_t pg = svwhilelt_b32(j, n2);
        const svfloat32_t d2v = CenterDistanceSqSVE(static_cast<size_t>(i), j, c1, c2, pg);
        const svbool_t hit = svcmple_f32(pg, d2v, kth);
        if (!svptest_any(pg, hit)) continue;
        const int end = std::min(j + vl, n2);
        for (int jj = j; jj < end; ++jj) {
          if (CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(jj), c1, c2) <= kth_sq) {
            local.push_back(IdxPair{i, jj});
          }
        }
      }
#else
      for (int j = 0; j < n2; ++j) {
        if (CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(j), c1, c2) <= kth_sq) {
          local.push_back({i, j});
        }
      }
#endif
    }
  }
  int count = 0;
  for (auto &local : thread_bufs) {
    for (const auto &p : local) {
      if (count >= max_out) return count;
      out[count++] = p;
    }
  }
  return count;
#else
  int count = 0;
  for (int i = 0; i < n1; ++i) {
#if JSI_CAD_HAS_SVE
    const int vl = static_cast<int>(svcntw());
    const svfloat32_t kth = svdup_f32(kth_sq + 1.0e-5f);
    for (int j = 0; j < n2; j += vl) {
      const svbool_t pg = svwhilelt_b32(j, n2);
      const svfloat32_t d2v = CenterDistanceSqSVE(static_cast<size_t>(i), j, c1, c2, pg);
      const svbool_t hit = svcmple_f32(pg, d2v, kth);
      if (!svptest_any(pg, hit)) continue;
      const int end = std::min(j + vl, n2);
      for (int jj = j; jj < end; ++jj) {
        if (count >= max_out) return count;
        if (CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(jj), c1, c2) <= kth_sq) {
          out[count].i = i;
          out[count].j = jj;
          ++count;
        }
      }
    }
#else
    for (int j = 0; j < n2; ++j) {
      if (count >= max_out) return count;
      if (CenterDistanceSq(static_cast<size_t>(i), static_cast<size_t>(j), c1, c2) <= kth_sq) {
        out[count].i = i;
        out[count].j = j;
        ++count;
      }
    }
#endif
  }
  return count;
#endif
}

// Top-K pass + pair enumeration (no bilateral mask pass — saves one full matrix scan vs check_distance + collect).
static float dist_matrix_topk_then_collect_pairs(int n1, int n2, const float *c1, const float *c2, int topk,
                                                 IdxPair *out_pairs, int max_out, int *out_count) {
  if (out_count) *out_count = 0;
  if (n1 <= 0 || n2 <= 0 || max_out <= 0) return 0.0f;
  const int tk = std::max(1, topk);
  const size_t num_elements = static_cast<size_t>(n1) * static_cast<size_t>(n2);
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  float *thread_top = DistThreadTopPool(nthreads, tk);
  dist_matrix_topk(n1, n2, c1, c2, thread_top, tk, nthreads);
  const float kth_sq = dist_merge_thread_top_kth_sq(thread_top, nthreads, tk, num_elements);
  const int n = dist_matrix_collect_pairs(n1, n2, c1, c2, kth_sq, out_pairs, max_out);
  if (out_count) *out_count = n;
  if (n >= max_out) {
    printf("WARNING: distance pair cap %d hit\n", max_out);
  }
  return std::sqrt(kth_sq);
}

static bool dist_chain_is_aligned(const DistChain &ch) {
  return ch.side1.size() == ch.side2.size() && ch.side1.size() > 1;
}

static float dist_unified_chain_check(const DistChain &ch, std::vector<PairRef> &out_pairs) {
  out_pairs.clear();
  if (ch.side1.size() != 1 || ch.side2.size() != 1) return 0.0f;
  const auto &a1 = ch.side1[0];
  const auto &a2 = ch.side2[0];
  const int n1 = a1.naabb_width * a1.naabb_width;
  const int n2 = a2.naabb_width * a2.naabb_width;
  std::vector<IdxPair> local(static_cast<size_t>(kMaxPairsPerRound));
  int np = 0;
  const float kth_dist = dist_matrix_topk_then_collect_pairs(n1, n2, a1.d_aabb_center, a2.d_aabb_center, k_of_topk,
                                                             local.data(), kMaxPairsPerRound, &np);
  out_pairs.reserve(static_cast<size_t>(np));
  for (int k = 0; k < np; ++k) {
    out_pairs.push_back({0, 0, local[static_cast<size_t>(k)].i, local[static_cast<size_t>(k)].j});
  }
  return kth_dist;
}

static float dist_aligned_chain_check(const DistChain &ch, std::vector<PairRef> &out_pairs) {
  out_pairs.clear();
  const size_t p = ch.side1.size();
  if (p == 0 || p != ch.side2.size()) return 0.0f;

  const int topk = std::max(1, k_of_topk);
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  float *thread_top = DistThreadTopPool(nthreads, topk);
  size_t total_elems = 0;
  for (size_t k = 0; k < p; ++k) {
    const int n1 = ch.side1[k].naabb_width * ch.side1[k].naabb_width;
    const int n2 = ch.side2[k].naabb_width * ch.side2[k].naabb_width;
    total_elems += static_cast<size_t>(n1) * static_cast<size_t>(n2);
    dist_matrix_topk(n1, n2, ch.side1[k].d_aabb_center, ch.side2[k].d_aabb_center, thread_top, topk, nthreads);
  }
  if (total_elems == 0) return 0.0f;

  const float kth_sq = dist_merge_thread_top_kth_sq(thread_top, nthreads, topk, total_elems);

  std::vector<IdxPair> local(static_cast<size_t>(kMaxPairsPerRound));
  for (size_t slot = 0; slot < p && static_cast<int>(out_pairs.size()) < kMaxPairsPerRound; ++slot) {
    const int n1 = ch.side1[slot].naabb_width * ch.side1[slot].naabb_width;
    const int n2 = ch.side2[slot].naabb_width * ch.side2[slot].naabb_width;
    const int room = kMaxPairsPerRound - static_cast<int>(out_pairs.size());
    const int n = dist_matrix_collect_pairs(n1, n2, ch.side1[slot].d_aabb_center, ch.side2[slot].d_aabb_center, kth_sq,
                                            local.data(), room);
    for (int t = 0; t < n; ++t) {
      out_pairs.push_back({0, static_cast<int>(slot), local[static_cast<size_t>(t)].i, local[static_cast<size_t>(t)].j});
    }
  }
  if (static_cast<int>(out_pairs.size()) >= kMaxPairsPerRound) {
    printf("WARNING: distance pair cap %d hit\n", kMaxPairsPerRound);
  }
  return std::sqrt(kth_sq);
}

static float dist_chains_check(const std::vector<DistChain> &chains, std::vector<PairRef> &out_pairs) {
  if (chains.size() == 1) {
    const auto &ch = chains[0];
    if (ch.side1.size() == 1 && ch.side2.size() == 1) {
      return dist_unified_chain_check(ch, out_pairs);
    }
    if (dist_chain_is_aligned(ch)) {
      return dist_aligned_chain_check(ch, out_pairs);
    }
  }
  out_pairs.clear();
  if (chains.empty()) return 0.0f;
  size_t total_elems = 0;
  for (const auto &ch : chains) {
    const int n1 = chain_aabb_count(ch.side1);
    const int n2 = chain_aabb_count(ch.side2);
    total_elems += static_cast<size_t>(n1) * static_cast<size_t>(n2);
  }
  if (total_elems == 0) return 0.0f;
  const int topk = std::max(1, k_of_topk);
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  float *thread_top = DistThreadTopPool(nthreads, topk);
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const float *c1 = nullptr;
    const float *c2 = nullptr;
    int n1 = 0;
    int n2 = 0;
    chain_matrix_view(chains[ci], &c1, &c2, &n1, &n2);
    dist_matrix_topk(n1, n2, c1, c2, thread_top, topk, nthreads);
  }
  const float kth_sq = dist_merge_thread_top_kth_sq(thread_top, nthreads, topk, total_elems);
  std::vector<IdxPair> local_pairs(static_cast<size_t>(kMaxPairsPerRound));
  for (size_t ci = 0; ci < chains.size() && static_cast<int>(out_pairs.size()) < kMaxPairsPerRound; ++ci) {
    const float *c1 = nullptr;
    const float *c2 = nullptr;
    int n1 = 0;
    int n2 = 0;
    chain_matrix_view(chains[ci], &c1, &c2, &n1, &n2);
    const int room = kMaxPairsPerRound - static_cast<int>(out_pairs.size());
    const int n = dist_matrix_collect_pairs(n1, n2, c1, c2, kth_sq, local_pairs.data(), room);
    for (int k = 0; k < n; ++k) {
      out_pairs.push_back({ci, 0, local_pairs[static_cast<size_t>(k)].i, local_pairs[static_cast<size_t>(k)].j});
    }
  }
  if (static_cast<int>(out_pairs.size()) >= kMaxPairsPerRound) {
    printf("WARNING: distance pair cap %d hit\n", kMaxPairsPerRound);
  }
  return std::sqrt(kth_sq);
}

static EvalAndConstructTask make_refine_task(const EvalAndConstructTask &tmpl, const AABBResult &aabb, int bbox_id,
                                             int side, int nuv) {
  const float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
  const float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;
  const int x = bbox_id % aabb.naabb_width;
  const int y = bbox_id / aabb.naabb_width;
  EvalAndConstructTask t = tmpl;
  t.eval_task_side = side;
  t.nuv = nuv;
  t.ustart = aabb.ustart + ustep * x;
  t.ustop = t.ustart + ustep;
  t.vstart = aabb.vstart + vstep * y;
  t.vstop = t.vstart + vstep;
  return t;
}

static float minimum_distance_pair_refine(const EvalAndConstructTask &t1, const EvalAndConstructTask &t2) {
  std::vector<DistChain> chains(1);
  {
    EvalAndConstructTask a = t1;
    EvalAndConstructTask b = t2;
    chains[0].side1.push_back(run_evaluation_and_construction_task(a, cuda_streams[current_stream_id]));
    current_stream_id = (current_stream_id + 1) % num_cuda_streams;
    chains[0].side2.push_back(run_evaluation_and_construction_task(b, cuda_streams[current_stream_id]));
    current_stream_id = (current_stream_id + 1) % num_cuda_streams;
  }

  float current_min_dist = 0.0f;
  int round = 0;
  while (true) {
    ++round;
    const size_t aligned_slots = chains.empty() ? 0 : chains[0].side1.size();
    printf("Round: %d (pair refine, aligned_slots=%zu)\n", round, aligned_slots);

    std::vector<PairRef> pairs;
    current_min_dist = dist_chains_check(chains, pairs);
    printf("[current_min_dist] %lf\n", current_min_dist);
    printf("  pairs to refine: %zu\n", pairs.size());

    if (pairs.empty()) break;
    if (round == max_layers) break;
    if (round == 1) global_nuv = next_nuv;

    if (chains.size() != 1) {
      printf("ERROR! expected single aligned chain\n");
      std::exit(-1);
    }
    auto &ch = chains[0];
    struct DistRefineJob {
      EvalAndConstructTask e1;
      EvalAndConstructTask e2;
    };
    std::vector<DistRefineJob> jobs;
    jobs.reserve(pairs.size());
    for (const auto &pr : pairs) {
      std::vector<AABBResult> slot1{ch.side1[static_cast<size_t>(pr.slot)]};
      std::vector<AABBResult> slot2{ch.side2[static_cast<size_t>(pr.slot)]};
      auto r1 = find_aabb(static_cast<size_t>(pr.i), slot1);
      auto r2 = find_aabb(static_cast<size_t>(pr.j), slot2);
      if (r1.first == static_cast<size_t>(-1) || r2.first == static_cast<size_t>(-1)) {
        printf("ERROR! bad pair ref slot=%d i=%d j=%d\n", pr.slot, pr.i, pr.j);
        std::exit(-1);
      }
      jobs.push_back({make_refine_task(t1, slot1[r1.first], static_cast<int>(r1.second), 1, global_nuv),
                      make_refine_task(t2, slot2[r2.first], static_cast<int>(r2.second), 2, global_nuv)});
    }

    DistChain next;
    next.side1.resize(jobs.size());
    next.side2.resize(jobs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (jobs.size() > 2)
#endif
    for (size_t k = 0; k < jobs.size(); ++k) {
#ifdef _OPENMP
      const int sid = omp_get_thread_num() % num_cuda_streams;
#else
      const int sid = 0;
#endif
      EvalAndConstructTask je1 = jobs[k].e1;
      EvalAndConstructTask je2 = jobs[k].e2;
      next.side1[k] = run_evaluation_and_construction_task(je1, cuda_streams[sid]);
      next.side2[k] = run_evaluation_and_construction_task(je2, cuda_streams[sid]);
    }
    chains[0] = std::move(next);
  }
  return current_min_dist;
}

static std::pair<size_t, size_t> find_aabb(size_t id, std::vector<AABBResult> &aabbs) {
  size_t total = 0;
  for (size_t i = 0; i < aabbs.size(); i++) {
    auto &aabb = aabbs[i];
    total += static_cast<size_t>(aabb.naabb_width) * aabb.naabb_width;
    if (total > id) return {i, id - (total - static_cast<size_t>(aabb.naabb_width) * aabb.naabb_width)};
  }
  return {static_cast<size_t>(-1), static_cast<size_t>(-1)};
}

float minimum_distance(const EvalAndConstructTask &t1, const EvalAndConstructTask &t2) {
  CAD_PROFILE_SCOPE("minimum_distance");
  std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
  if (dist_use_pair_refine()) {
    const float d = minimum_distance_pair_refine(t1, t2);
    if (use_time) {
      auto end = std::chrono::steady_clock::now();
      printf("Elapsed: %lfms\n", std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count() / 1000.0);
    }
    return d;
  }
  float current_min_dist = 0.0f;
  std::queue<EvalAndConstructTask> eval_queue;
  std::vector<AABBResult> aabb_1_queue;
  std::vector<AABBResult> aabb_2_queue;
  eval_queue.push(t1);
  eval_queue.push(t2);
  size_t naabbs_1 = static_cast<size_t>(t1.nuv - 1) * (t1.nuv - 1);
  size_t naabbs_2 = static_cast<size_t>(t2.nuv - 1) * (t2.nuv - 1);

  int round = 0;
  while (true) {
    ++round;
    printf("Round: %d\n", round);
    float *d_center_1 = static_cast<float *>(allocate_from_workspace(3 * naabbs_1 * sizeof(float)));
    float *d_radius_1 = static_cast<float *>(allocate_from_workspace(3 * naabbs_1 * sizeof(float)));
    float *d_diagonal_1 = static_cast<float *>(allocate_from_workspace(naabbs_1 * sizeof(float)));
    float *d_center_2 = static_cast<float *>(allocate_from_workspace(3 * naabbs_2 * sizeof(float)));
    float *d_radius_2 = static_cast<float *>(allocate_from_workspace(3 * naabbs_2 * sizeof(float)));
    float *d_diagonal_2 = static_cast<float *>(allocate_from_workspace(naabbs_2 * sizeof(float)));
    int pos_side1 = 0;
    int pos_side2 = 0;

    while (!eval_queue.empty()) {
      auto task = eval_queue.front();
      eval_queue.pop();
      auto result = run_evaluation_and_construction_task(task, cuda_streams[current_stream_id]);
      int elem_cnt = result.naabb_width * result.naabb_width;
      if (result.eval_task_side == 1) {
        aabb_1_queue.push_back(result);
        cadMemcpy(d_center_1 + 3 * pos_side1, result.d_aabb_center, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
        cadMemcpy(d_radius_1 + 3 * pos_side1, result.d_aabb_radius, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
        cadMemcpy(d_diagonal_1 + pos_side1, result.d_aabb_diagonal, elem_cnt * sizeof(float), CadMemcpyKind::DeviceToDevice);
        pos_side1 += elem_cnt;
      } else {
        aabb_2_queue.push_back(result);
        cadMemcpy(d_center_2 + 3 * pos_side2, result.d_aabb_center, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
        cadMemcpy(d_radius_2 + 3 * pos_side2, result.d_aabb_radius, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
        cadMemcpy(d_diagonal_2 + pos_side2, result.d_aabb_diagonal, elem_cnt * sizeof(float), CadMemcpyKind::DeviceToDevice);
        pos_side2 += elem_cnt;
      }
      current_stream_id = (current_stream_id + 1) % num_cuda_streams;
    }

    CheckDistanceTask check_distance;
    check_distance.aabb_cnt1 = naabbs_1;
    check_distance.aabb_cnt2 = naabbs_2;
    check_distance.d_aabb_layer1_center = d_center_1;
    check_distance.d_aabb_layer2_center = d_center_2;
    check_distance.d_aabb_layer1_radius = d_radius_1;
    check_distance.d_aabb_layer2_radius = d_radius_2;
    check_distance.d_aabb_layer1_diagonal = d_diagonal_1;
    check_distance.d_aabb_layer2_diagonal = d_diagonal_2;
    auto checked_result = check_distance_of_aabbs(check_distance);
    if (checked_result.naabbs_1 == 0 || checked_result.naabbs_2 == 0) break;
    current_min_dist = checked_result.h_kth_distance;
    printf("[current_min_dist] %lf\n", checked_result.h_kth_distance);

    int *d_prefix_sum_1 =
        static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_1));
    int *d_prefix_sum_2 =
        static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_2));
    int count_possible_dist_1 =
        std::min(PrefixSumAdd(checked_result.d_mask_1, d_prefix_sum_1, checked_result.naabbs_1), k_of_topk);
    int count_possible_dist_2 =
        std::min(PrefixSumAdd(checked_result.d_mask_2, d_prefix_sum_2, checked_result.naabbs_2), k_of_topk);
    int *d_dist_ids_1 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * count_possible_dist_1));
    int *d_dist_ids_2 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * count_possible_dist_2));
    auto *h_dist_ids_1 = static_cast<int *>(std::malloc(sizeof(int32_t) * count_possible_dist_1));
    auto *h_dist_ids_2 = static_cast<int *>(std::malloc(sizeof(int32_t) * count_possible_dist_2));
    gather_idx_kernel_host(d_dist_ids_1, checked_result.naabbs_1, k_of_topk, d_prefix_sum_1, checked_result.d_mask_1);
    gather_idx_kernel_host(d_dist_ids_2, checked_result.naabbs_2, k_of_topk, d_prefix_sum_2, checked_result.d_mask_2);
    cadMemcpy(h_dist_ids_1, d_dist_ids_1, sizeof(int) * count_possible_dist_1, CadMemcpyKind::DeviceToHost);
    cadMemcpy(h_dist_ids_2, d_dist_ids_2, sizeof(int) * count_possible_dist_2, CadMemcpyKind::DeviceToHost);

    if (round == 1) global_nuv = next_nuv;
    if (round == max_layers) break;

    size_t new_naabbs_1 = 0;
    for (int i = 0; i < count_possible_dist_1; i++) {
      auto res = find_aabb(h_dist_ids_1[i], aabb_1_queue);
      if (res.first == static_cast<size_t>(-1)) {
        printf("ERROR! idx == -1 for %d\n", h_dist_ids_1[i]);
        std::exit(-1);
      }
      auto &aabb = aabb_1_queue[res.first];
      int bbox_id = static_cast<int>(res.second);
      float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
      float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;
      int x = bbox_id % aabb.naabb_width;
      int y = bbox_id / aabb.naabb_width;
      EvalAndConstructTask t;
      t.d_data = t1.d_data;
      t.d_ivec = t1.d_ivec;
      t.d_ndata = t1.d_ndata;
      t.eval_task_side = 1;
      t.nuv = global_nuv;
      t.ustart = aabb.ustart + ustep * x;
      t.ustop = t.ustart + ustep;
      t.vstart = aabb.vstart + vstep * y;
      t.vstop = t.vstart + vstep;
      new_naabbs_1 += static_cast<size_t>(t.nuv - 1) * (t.nuv - 1);
      eval_queue.push(t);
    }

    size_t new_naabbs_2 = 0;
    for (int i = 0; i < count_possible_dist_2; i++) {
      auto res = find_aabb(h_dist_ids_2[i], aabb_2_queue);
      if (res.first == static_cast<size_t>(-1)) {
        printf("ERROR! idx == -1\n");
        std::exit(-1);
      }
      auto &aabb = aabb_2_queue[res.first];
      int bbox_id = static_cast<int>(res.second);
      float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
      float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;
      int x = bbox_id % aabb.naabb_width;
      int y = bbox_id / aabb.naabb_width;
      EvalAndConstructTask t;
      t.d_data = t2.d_data;
      t.d_ivec = t2.d_ivec;
      t.d_ndata = t2.d_ndata;
      t.eval_task_side = 2;
      t.nuv = global_nuv;
      t.ustart = aabb.ustart + ustep * x;
      t.ustop = t.ustart + ustep;
      t.vstart = aabb.vstart + vstep * y;
      t.vstop = t.vstart + vstep;
      new_naabbs_2 += static_cast<size_t>(t.nuv - 1) * (t.nuv - 1);
      eval_queue.push(t);
    }

    std::free(h_dist_ids_1);
    std::free(h_dist_ids_2);
    aabb_1_queue.clear();
    aabb_2_queue.clear();
    naabbs_1 = new_naabbs_1;
    naabbs_2 = new_naabbs_2;
    if (eval_queue.empty()) break;
  }

  if (use_time) {
    auto end = std::chrono::steady_clock::now();
    printf("Elapsed: %lfms\n", std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count() / 1000.0);
  }
  return current_min_dist;
}
