#include "intersection.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <utility>

#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(JSI_CAD_EXPLICIT_SVE) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#define JSI_CAD_HAS_SVE 1
#else
#define JSI_CAD_HAS_SVE 0
#endif

#include "common/common.cuh"
#include "common/profiler.hpp"
#include "evaluation/evaluation.cuh"
#include "jsi_cad.hpp"

static int global_nuv = 16;
static constexpr int kMaxIntersectPairsPerRound = 2048;
static constexpr int kMaxIntersectPairsCollect = 65536;
static constexpr int kAlignSlotThreshold = 512;

struct IntersectPair {
  int i;
  int j;
};

struct IntersectPairRef {
  size_t chain;
  int slot;  // aligned: side1[slot] only pairs with side2[slot]
  int i;
  int j;
};

struct IntersectChain {
  std::vector<AABBResult> side1;
  std::vector<AABBResult> side2;
};

static bool intersect_use_pair_refine() {
  const char *e = std::getenv("CAD_INTERSECT_PAIR_REFINE");
  return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
}

static std::pair<int, int> find_aabb(int id, std::vector<AABBResult> &aabbs);

static inline bool AabbOverlap(int i, int j, const float *center1, const float *radius1, const float *center2,
                               const float *radius2) {
  float x_center_1 = center1[i * 3];
  float y_center_1 = center1[i * 3 + 1];
  float z_center_1 = center1[i * 3 + 2];
  float x_half_size_1 = radius1[i * 3];
  float y_half_size_1 = radius1[i * 3 + 1];
  float z_half_size_1 = radius1[i * 3 + 2];
  float x_center_2 = center2[j * 3];
  float y_center_2 = center2[j * 3 + 1];
  float z_center_2 = center2[j * 3 + 2];
  float x_half_size_2 = radius2[j * 3];
  float y_half_size_2 = radius2[j * 3 + 1];
  float z_half_size_2 = radius2[j * 3 + 2];
  return std::fabs(x_center_1 - x_center_2) < (x_half_size_1 + x_half_size_2) &&
         std::fabs(y_center_1 - y_center_2) < (y_half_size_1 + y_half_size_2) &&
         std::fabs(z_center_1 - z_center_2) < (z_half_size_1 + z_half_size_2);
}

#if JSI_CAD_HAS_SVE
static inline int AabbOverlapFlagsSVE(int i, int j, int j_end, const float *center1, const float *radius1,
                                      const float *center2, const float *radius2, uint32_t *flags) {
  const svbool_t pg = svwhilelt_b32(j, j_end);
  const svint32_t x_idx = svindex_s32(j * 3, 3);
  const svint32_t y_idx = svindex_s32(j * 3 + 1, 3);
  const svint32_t z_idx = svindex_s32(j * 3 + 2, 3);

  const svfloat32_t cx1 = svdup_f32(center1[i * 3]);
  const svfloat32_t cy1 = svdup_f32(center1[i * 3 + 1]);
  const svfloat32_t cz1 = svdup_f32(center1[i * 3 + 2]);
  const svfloat32_t rx1 = svdup_f32(radius1[i * 3]);
  const svfloat32_t ry1 = svdup_f32(radius1[i * 3 + 1]);
  const svfloat32_t rz1 = svdup_f32(radius1[i * 3 + 2]);

  const svfloat32_t cx2 = svld1_gather_s32index_f32(pg, center2, x_idx);
  const svfloat32_t cy2 = svld1_gather_s32index_f32(pg, center2, y_idx);
  const svfloat32_t cz2 = svld1_gather_s32index_f32(pg, center2, z_idx);
  const svfloat32_t rx2 = svld1_gather_s32index_f32(pg, radius2, x_idx);
  const svfloat32_t ry2 = svld1_gather_s32index_f32(pg, radius2, y_idx);
  const svfloat32_t rz2 = svld1_gather_s32index_f32(pg, radius2, z_idx);

  svbool_t hit = svcmplt_f32(pg, svabs_f32_x(pg, svsub_f32_x(pg, cx1, cx2)), svadd_f32_x(pg, rx1, rx2));
  hit = svand_b_z(pg, hit,
                  svcmplt_f32(pg, svabs_f32_x(pg, svsub_f32_x(pg, cy1, cy2)), svadd_f32_x(pg, ry1, ry2)));
  hit = svand_b_z(pg, hit,
                  svcmplt_f32(pg, svabs_f32_x(pg, svsub_f32_x(pg, cz1, cz2)), svadd_f32_x(pg, rz1, rz2)));
  if (!svptest_any(pg, hit)) return 0;
  svst1_u32(pg, flags, svsel_u32(hit, svdup_u32(1), svdup_u32(0)));
  return static_cast<int>(svcntp_b32(svptrue_b32(), pg));
}
#endif

static void gather_idx_kernel_host(int *data_out, size_t size, const int *pos, const int *pre) {
  for (size_t i = 0; i < size; ++i) {
    if (pre[i]) data_out[pos[i] - 1] = static_cast<int>(i);
  }
}

static void construct_aabbs_host(int un, int vn, const float *points, float *center, float *radius, float *diagonal) {
#pragma omp parallel for schedule(static) collapse(2) if ((un - 1) * (vn - 1) > 256)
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
      float x_span = xmax - xmin;
      float y_span = ymax - ymin;
      float z_span = zmax - zmin;
      center[id * 3] = (xmin + xmax) / 2.0f;
      center[id * 3 + 1] = (ymin + ymax) / 2.0f;
      center[id * 3 + 2] = (zmin + zmax) / 2.0f;
      radius[id * 3] = x_span / 2.0f;
      radius[id * 3 + 1] = y_span / 2.0f;
      radius[id * 3 + 2] = z_span / 2.0f;
      diagonal[id] = std::sqrt(x_span * x_span + y_span * y_span + z_span * z_span);
    }
  }
}

static void para_check_aabbs_host(int aabb_cnt1, const float *center1, const float *radius1, int aabb_cnt2,
                                  const float *center2, const float *radius2, int *mask1, int *mask2) {
  const long long pairs = static_cast<long long>(aabb_cnt1) * static_cast<long long>(aabb_cnt2);
#ifdef _OPENMP
  if (pairs > 4096) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < aabb_cnt1; ++i) {
      for (int j = 0; j < aabb_cnt2; ++j) {
        if (AabbOverlap(i, j, center1, radius1, center2, radius2)) {
#pragma omp atomic write
          mask1[i] = 1;
#pragma omp atomic write
          mask2[j] = 1;
        }
      }
    }
    return;
  }
#endif
  for (int i = 0; i < aabb_cnt1; ++i) {
    int hit = 0;
    for (int j = 0; j < aabb_cnt2; ++j) {
      if (AabbOverlap(i, j, center1, radius1, center2, radius2)) {
        hit = 1;
        break;
      }
    }
    mask1[i] = hit;
  }
  for (int j = 0; j < aabb_cnt2; ++j) {
    int hit = 0;
    for (int i = 0; i < aabb_cnt1; ++i) {
      if (AabbOverlap(i, j, center1, radius1, center2, radius2)) {
        hit = 1;
        break;
      }
    }
    mask2[j] = hit;
  }
}

static AABBResult run_evaluation_and_construction_task(EvalAndConstructTask &task) {
  CAD_PROFILE_SCOPE("run_evaluation_and_construction_task_intersection");
  int nuv = task.nuv;
  float ustep = (task.ustop - task.ustart) / nuv;
  float vstep = (task.vstop - task.vstart) / nuv;
  int naabb_width = nuv - 1;
  float *results = static_cast<float *>(allocate_from_workspace(ONE_UV_SIZE * nuv * nuv * sizeof(float)));
  float *center = static_cast<float *>(allocate_from_workspace(3 * naabb_width * naabb_width * sizeof(float)));
  float *radius = static_cast<float *>(allocate_from_workspace(3 * naabb_width * naabb_width * sizeof(float)));
  float *diagonal = static_cast<float *>(allocate_from_workspace(naabb_width * naabb_width * sizeof(float)));
  EG_spline2dDeriv_irrational(task.d_ivec, task.d_data, ustep, vstep, task.ustart, task.vstart, nuv, results);
  construct_aabbs_host(nuv, nuv, results, center, radius, diagonal);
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

static CheckedIntersectionResult check_intersection_of_aabbs(CheckIntersectTask t) {
  CAD_PROFILE_SCOPE("check_intersection_of_aabbs");
  int *mask1 = static_cast<int *>(allocate_from_workspace(t.aabb_cnt1 * sizeof(int)));
  int *mask2 = static_cast<int *>(allocate_from_workspace(t.aabb_cnt2 * sizeof(int)));
  cadMemset(mask1, 0, t.aabb_cnt1 * sizeof(int));
  cadMemset(mask2, 0, t.aabb_cnt2 * sizeof(int));
  para_check_aabbs_host(t.aabb_cnt1, t.d_aabb_layer1_center, t.d_aabb_layer1_radius, t.aabb_cnt2,
                        t.d_aabb_layer2_center, t.d_aabb_layer2_radius, mask1, mask2);
  CheckedIntersectionResult res;
  res.d_mask_1 = mask1;
  res.d_mask_2 = mask2;
  res.naabbs_1 = t.aabb_cnt1;
  res.naabbs_2 = t.aabb_cnt2;
  return res;
}

static std::pair<int, int> find_aabb(int id, std::vector<AABBResult> &aabbs) {
  int total = 0;
  for (int i = 0; i < static_cast<int>(aabbs.size()); i++) {
    auto &aabb = aabbs[i];
    total += aabb.naabb_width * aabb.naabb_width;
    if (total > id) return {i, id - (total - aabb.naabb_width * aabb.naabb_width)};
  }
  return {-1, -1};
}

static int chain_aabb_count(const std::vector<AABBResult> &side) {
  int n = 0;
  for (const auto &a : side) {
    n += a.naabb_width * a.naabb_width;
  }
  return n;
}

static void chain_overlap_view(const IntersectChain &ch, const float **c1, const float **r1, const float **c2,
                               const float **r2, int *n1, int *n2) {
  if (ch.side1.size() == 1 && ch.side2.size() == 1) {
    *n1 = ch.side1[0].naabb_width * ch.side1[0].naabb_width;
    *n2 = ch.side2[0].naabb_width * ch.side2[0].naabb_width;
    *c1 = ch.side1[0].d_aabb_center;
    *r1 = ch.side1[0].d_aabb_radius;
    *c2 = ch.side2[0].d_aabb_center;
    *r2 = ch.side2[0].d_aabb_radius;
    return;
  }
  static thread_local std::vector<float> buf_c1, buf_r1, buf_c2, buf_r2;
  int pos1 = 0;
  int pos2 = 0;
  const int total1 = chain_aabb_count(ch.side1);
  const int total2 = chain_aabb_count(ch.side2);
  buf_c1.resize(static_cast<size_t>(total1) * 3);
  buf_r1.resize(static_cast<size_t>(total1) * 3);
  buf_c2.resize(static_cast<size_t>(total2) * 3);
  buf_r2.resize(static_cast<size_t>(total2) * 3);
  for (const auto &a : ch.side1) {
    const int ec = a.naabb_width * a.naabb_width;
    cadMemcpy(buf_c1.data() + 3 * pos1, a.d_aabb_center, ec * 3 * sizeof(float), CadMemcpyKind::DeviceToHost);
    cadMemcpy(buf_r1.data() + 3 * pos1, a.d_aabb_radius, ec * 3 * sizeof(float), CadMemcpyKind::DeviceToHost);
    pos1 += ec;
  }
  for (const auto &a : ch.side2) {
    const int ec = a.naabb_width * a.naabb_width;
    cadMemcpy(buf_c2.data() + 3 * pos2, a.d_aabb_center, ec * 3 * sizeof(float), CadMemcpyKind::DeviceToHost);
    cadMemcpy(buf_r2.data() + 3 * pos2, a.d_aabb_radius, ec * 3 * sizeof(float), CadMemcpyKind::DeviceToHost);
    pos2 += ec;
  }
  *n1 = total1;
  *n2 = total2;
  *c1 = buf_c1.data();
  *r1 = buf_r1.data();
  *c2 = buf_c2.data();
  *r2 = buf_r2.data();
}

static int intersect_matrix_collect_pairs(int n1, const float *c1, const float *r1, int n2, const float *c2,
                                          const float *r2, IntersectPair *out, int max_out) {
  if (n1 <= 0 || n2 <= 0 || max_out <= 0) return 0;
#ifdef _OPENMP
  std::vector<std::vector<IntersectPair>> thread_bufs;
#pragma omp parallel if (static_cast<long long>(n1) * n2 > 4096)
  {
    const int tid = omp_get_thread_num();
#pragma omp single
    { thread_bufs.resize(static_cast<size_t>(omp_get_num_threads())); }
    auto &local = thread_bufs[static_cast<size_t>(tid)];
#if JSI_CAD_HAS_SVE
#pragma omp for schedule(static) nowait
    for (int i = 0; i < n1; ++i) {
      const int vl = static_cast<int>(svcntw());
      uint32_t hit_flags[64];
      for (int j = 0; j < n2; j += vl) {
        const int j_end = std::min(j + vl, n2);
        const int lanes = AabbOverlapFlagsSVE(i, j, j_end, c1, r1, c2, r2, hit_flags);
        if (lanes == 0) continue;
        for (int lane = 0; lane < lanes; ++lane) {
          if (!hit_flags[lane]) continue;
          const int jj = j + lane;
          if (AabbOverlap(i, jj, c1, r1, c2, r2)) local.push_back({i, jj});
        }
      }
    }
#else
#pragma omp for collapse(2) schedule(static) nowait
    for (int i = 0; i < n1; ++i) {
      for (int j = 0; j < n2; ++j) {
        if (AabbOverlap(i, j, c1, r1, c2, r2)) {
          local.push_back({i, j});
        }
      }
    }
#endif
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
    uint32_t hit_flags[64];
    for (int j = 0; j < n2; j += vl) {
      const int j_end = std::min(j + vl, n2);
      const int lanes = AabbOverlapFlagsSVE(i, j, j_end, c1, r1, c2, r2, hit_flags);
      if (lanes == 0) continue;
      for (int lane = 0; lane < lanes; ++lane) {
        if (!hit_flags[lane]) continue;
        const int jj = j + lane;
        if (count >= max_out) return count;
        if (AabbOverlap(i, jj, c1, r1, c2, r2)) {
          out[count].i = i;
          out[count].j = jj;
          ++count;
        }
      }
    }
#else
    for (int j = 0; j < n2; ++j) {
      if (count >= max_out) return count;
      if (AabbOverlap(i, j, c1, r1, c2, r2)) {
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

static bool intersect_chain_is_aligned(const IntersectChain &ch) {
  return ch.side1.size() == ch.side2.size() && ch.side1.size() > 1;
}

static int intersect_unified_chain_check(const IntersectChain &ch, std::vector<IntersectPairRef> &out_pairs) {
  out_pairs.clear();
  if (ch.side1.size() != 1 || ch.side2.size() != 1) return 0;
  const auto &a1 = ch.side1[0];
  const auto &a2 = ch.side2[0];
  const int n1 = a1.naabb_width * a1.naabb_width;
  const int n2 = a2.naabb_width * a2.naabb_width;
  std::vector<IntersectPair> local(static_cast<size_t>(kMaxIntersectPairsCollect));
  const int np = intersect_matrix_collect_pairs(n1, a1.d_aabb_center, a1.d_aabb_radius, n2, a2.d_aabb_center,
                                                a2.d_aabb_radius, local.data(), kMaxIntersectPairsCollect);
  out_pairs.reserve(static_cast<size_t>(np));
  for (int k = 0; k < np; ++k) {
    out_pairs.push_back({0, 0, local[static_cast<size_t>(k)].i, local[static_cast<size_t>(k)].j});
  }
  if (np >= kMaxIntersectPairsCollect) {
    printf("WARNING: intersect pair collect cap %d hit\n", kMaxIntersectPairsCollect);
  }
  return np;
}

static int intersect_aligned_chain_check(const IntersectChain &ch, std::vector<IntersectPairRef> &out_pairs) {
  out_pairs.clear();
  const size_t p = ch.side1.size();
  if (p == 0 || p != ch.side2.size()) return 0;

  const int collect_cap =
      (p <= static_cast<size_t>(kAlignSlotThreshold)) ? kMaxIntersectPairsCollect : kMaxIntersectPairsPerRound;
  std::vector<IntersectPair> local(static_cast<size_t>(collect_cap));
  for (size_t slot = 0; slot < p && static_cast<int>(out_pairs.size()) < collect_cap; ++slot) {
    const int n1 = ch.side1[slot].naabb_width * ch.side1[slot].naabb_width;
    const int n2 = ch.side2[slot].naabb_width * ch.side2[slot].naabb_width;
    const int room = collect_cap - static_cast<int>(out_pairs.size());
    const int n = intersect_matrix_collect_pairs(n1, ch.side1[slot].d_aabb_center, ch.side1[slot].d_aabb_radius, n2,
                                                 ch.side2[slot].d_aabb_center, ch.side2[slot].d_aabb_radius,
                                                 local.data(), room);
    for (int t = 0; t < n; ++t) {
      out_pairs.push_back({0, static_cast<int>(slot), local[static_cast<size_t>(t)].i, local[static_cast<size_t>(t)].j});
    }
  }
  if (static_cast<int>(out_pairs.size()) >= collect_cap) {
    printf("WARNING: intersect pair collect cap %d hit (slots=%zu)\n", collect_cap, p);
  }
  return static_cast<int>(out_pairs.size());
}

static int intersect_chains_check(const std::vector<IntersectChain> &chains, std::vector<IntersectPairRef> &out_pairs) {
  if (chains.size() == 1) {
    const auto &ch = chains[0];
    if (ch.side1.size() == 1 && ch.side2.size() == 1) {
      return intersect_unified_chain_check(ch, out_pairs);
    }
    if (intersect_chain_is_aligned(ch)) {
      return intersect_aligned_chain_check(ch, out_pairs);
    }
  }
  out_pairs.clear();
  std::vector<IntersectPair> local(static_cast<size_t>(kMaxIntersectPairsPerRound));
  for (size_t ci = 0; ci < chains.size() && static_cast<int>(out_pairs.size()) < kMaxIntersectPairsPerRound; ++ci) {
    const auto &ch = chains[ci];
    if (ch.side1.size() != ch.side2.size()) continue;
    for (size_t slot = 0; slot < ch.side1.size(); ++slot) {
      const int n1 = ch.side1[slot].naabb_width * ch.side1[slot].naabb_width;
      const int n2 = ch.side2[slot].naabb_width * ch.side2[slot].naabb_width;
      const int room = kMaxIntersectPairsPerRound - static_cast<int>(out_pairs.size());
      const int n = intersect_matrix_collect_pairs(n1, ch.side1[slot].d_aabb_center, ch.side1[slot].d_aabb_radius, n2,
                                                   ch.side2[slot].d_aabb_center, ch.side2[slot].d_aabb_radius,
                                                   local.data(), room);
      for (int k = 0; k < n; ++k) {
        out_pairs.push_back({ci, static_cast<int>(slot), local[static_cast<size_t>(k)].i,
                             local[static_cast<size_t>(k)].j});
      }
    }
  }
  if (static_cast<int>(out_pairs.size()) >= kMaxIntersectPairsPerRound) {
    printf("WARNING: intersect pair cap %d hit\n", kMaxIntersectPairsPerRound);
  }
  return static_cast<int>(out_pairs.size());
}

static EvalAndConstructTask make_intersect_refine_task(const EvalAndConstructTask &tmpl, const AABBResult &aabb,
                                                       int bbox_id, int side, int nuv) {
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

static void run_intersect_refine_batch(const std::vector<EvalAndConstructTask> &tasks, std::vector<AABBResult> &out) {
  out.resize(tasks.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (tasks.size() > 4)
#endif
  for (size_t k = 0; k < tasks.size(); ++k) {
    EvalAndConstructTask t = tasks[k];
    out[k] = run_evaluation_and_construction_task(t);
  }
}

// One legacy-style round: merged AABB grid + bilateral mask refine (independent side queues).
static bool intersection_merged_mask_round(std::vector<AABBResult> &aabb_1_queue, std::vector<AABBResult> &aabb_2_queue,
                                           const EvalAndConstructTask &t1, const EvalAndConstructTask &t2, int round,
                                           int *count_1, int *count_2) {
  int naabbs_1 = 0;
  int naabbs_2 = 0;
  for (const auto &aabb : aabb_1_queue) {
    naabbs_1 += aabb.naabb_width * aabb.naabb_width;
  }
  for (const auto &aabb : aabb_2_queue) {
    naabbs_2 += aabb.naabb_width * aabb.naabb_width;
  }

  float *center_1 = static_cast<float *>(allocate_from_workspace(3 * naabbs_1 * sizeof(float)));
  float *radius_1 = static_cast<float *>(allocate_from_workspace(3 * naabbs_1 * sizeof(float)));
  float *center_2 = static_cast<float *>(allocate_from_workspace(3 * naabbs_2 * sizeof(float)));
  float *radius_2 = static_cast<float *>(allocate_from_workspace(3 * naabbs_2 * sizeof(float)));
  int pos = 0;
  for (auto &aabb : aabb_1_queue) {
    const int elem_cnt = aabb.naabb_width * aabb.naabb_width;
    cadMemcpy(center_1 + 3 * pos, aabb.d_aabb_center, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
    cadMemcpy(radius_1 + 3 * pos, aabb.d_aabb_radius, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
    pos += elem_cnt;
  }
  pos = 0;
  for (auto &aabb : aabb_2_queue) {
    const int elem_cnt = aabb.naabb_width * aabb.naabb_width;
    cadMemcpy(center_2 + 3 * pos, aabb.d_aabb_center, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
    cadMemcpy(radius_2 + 3 * pos, aabb.d_aabb_radius, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
    pos += elem_cnt;
  }

  CheckIntersectTask check_intersection;
  check_intersection.aabb_cnt1 = naabbs_1;
  check_intersection.aabb_cnt2 = naabbs_2;
  check_intersection.d_aabb_layer1_center = center_1;
  check_intersection.d_aabb_layer2_center = center_2;
  check_intersection.d_aabb_layer1_radius = radius_1;
  check_intersection.d_aabb_layer2_radius = radius_2;
  const auto checked_result = check_intersection_of_aabbs(check_intersection);

  int *prefix_sum_1 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_1));
  int *prefix_sum_2 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_2));
  const int count_intersections_1 = PrefixSumAdd(checked_result.d_mask_1, prefix_sum_1, checked_result.naabbs_1);
  const int count_intersections_2 = PrefixSumAdd(checked_result.d_mask_2, prefix_sum_2, checked_result.naabbs_2);
  if (count_1) *count_1 = count_intersections_1;
  if (count_2) *count_2 = count_intersections_2;
  printf("Round %d: count_intersections_1 = %d, count_intersections_2 = %d (merged mask)\n", round,
         count_intersections_1, count_intersections_2);
  if (count_intersections_1 + count_intersections_2 > 512 && global_nuv > 4) global_nuv /= 2;
  if (count_intersections_1 == 0 && count_intersections_2 == 0) return false;

  int *intersection_ids_1 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * count_intersections_1));
  int *intersection_ids_2 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * count_intersections_2));
  auto *h_intersection_ids_1 = static_cast<int *>(std::malloc(sizeof(int32_t) * count_intersections_1));
  auto *h_intersection_ids_2 = static_cast<int *>(std::malloc(sizeof(int32_t) * count_intersections_2));
  gather_idx_kernel_host(intersection_ids_1, checked_result.naabbs_1, prefix_sum_1, checked_result.d_mask_1);
  gather_idx_kernel_host(intersection_ids_2, checked_result.naabbs_2, prefix_sum_2, checked_result.d_mask_2);
  cadMemcpy(h_intersection_ids_1, intersection_ids_1, sizeof(int32_t) * count_intersections_1, CadMemcpyKind::DeviceToHost);
  cadMemcpy(h_intersection_ids_2, intersection_ids_2, sizeof(int32_t) * count_intersections_2, CadMemcpyKind::DeviceToHost);

  std::vector<EvalAndConstructTask> tasks_1;
  std::vector<EvalAndConstructTask> tasks_2;
  tasks_1.reserve(static_cast<size_t>(count_intersections_1));
  tasks_2.reserve(static_cast<size_t>(count_intersections_2));
  for (int i = 0; i < count_intersections_1; i++) {
    auto res = find_aabb(h_intersection_ids_1[i], aabb_1_queue);
    if (res.first < 0) {
      printf("ERROR! idx == -1\n");
      std::exit(-1);
    }
    tasks_1.push_back(
        make_intersect_refine_task(t1, aabb_1_queue[static_cast<size_t>(res.first)], res.second, 1, global_nuv));
  }
  for (int i = 0; i < count_intersections_2; i++) {
    auto res = find_aabb(h_intersection_ids_2[i], aabb_2_queue);
    if (res.first < 0) {
      printf("ERROR! idx == -1\n");
      std::exit(-1);
    }
    tasks_2.push_back(
        make_intersect_refine_task(t2, aabb_2_queue[static_cast<size_t>(res.first)], res.second, 2, global_nuv));
  }
  run_intersect_refine_batch(tasks_1, aabb_1_queue);
  run_intersect_refine_batch(tasks_2, aabb_2_queue);

  std::free(h_intersection_ids_1);
  std::free(h_intersection_ids_2);
  return true;
}

static bool intersect_should_use_merged(size_t aligned_slots, int npairs) {
  (void)npairs;
  return aligned_slots > static_cast<size_t>(kAlignSlotThreshold);
}

// Aligned-slot check (side1[k] x side2[k]) + paired refine; falls back to merged mask when slots/pairs explode.
static void intersection_pair_refine(EvalAndConstructTask t1, EvalAndConstructTask t2) {
  CAD_PROFILE_SCOPE("intersection_pair_refine");
  std::vector<IntersectChain> chains(1);
  bool use_merged = false;
  std::vector<AABBResult> aabb_1_queue;
  std::vector<AABBResult> aabb_2_queue;
  {
    EvalAndConstructTask a = t1;
    EvalAndConstructTask b = t2;
    chains[0].side1.push_back(run_evaluation_and_construction_task(a));
    chains[0].side2.push_back(run_evaluation_and_construction_task(b));
  }

  int round = 0;
  while (true) {
    ++round;
    if (use_merged) {
      printf("Round: %d (pair refine -> merged mask)\n", round);
      int c1 = 0;
      int c2 = 0;
      const bool cont = intersection_merged_mask_round(aabb_1_queue, aabb_2_queue, t1, t2, round, &c1, &c2);
      if (round == 6) break;
      if (!cont) break;
      continue;
    }

    const size_t aligned_slots = chains.empty() ? 0 : chains[0].side1.size();
    printf("Round: %d (pair refine, aligned_slots=%zu)\n", round, aligned_slots);

    if (intersect_should_use_merged(aligned_slots, 0)) {
      printf("  -> switch to merged mask (slots=%zu)\n", aligned_slots);
      use_merged = true;
      aabb_1_queue = std::move(chains[0].side1);
      aabb_2_queue = std::move(chains[0].side2);
      int c1 = 0;
      int c2 = 0;
      const bool cont = intersection_merged_mask_round(aabb_1_queue, aabb_2_queue, t1, t2, round, &c1, &c2);
      if (round == 6) break;
      if (!cont) break;
      continue;
    }

    std::vector<IntersectPairRef> pairs;
    const int npairs = intersect_chains_check(chains, pairs);
    printf("Round %d: overlap pairs = %d\n", round, npairs);
    if (round == 6) break;
    if (npairs == 0) break;
    if (npairs > 512 && global_nuv > 4) global_nuv /= 2;

    if (chains.size() != 1) {
      printf("ERROR! expected single aligned intersect chain\n");
      std::exit(-1);
    }
    auto &ch = chains[0];
    std::vector<EvalAndConstructTask> tasks_1;
    std::vector<EvalAndConstructTask> tasks_2;
    tasks_1.reserve(pairs.size());
    tasks_2.reserve(pairs.size());
    for (const auto &pr : pairs) {
      std::vector<AABBResult> slot1{ch.side1[static_cast<size_t>(pr.slot)]};
      std::vector<AABBResult> slot2{ch.side2[static_cast<size_t>(pr.slot)]};
      auto r1 = find_aabb(pr.i, slot1);
      auto r2 = find_aabb(pr.j, slot2);
      if (r1.first < 0 || r2.first < 0) {
        printf("ERROR! bad intersect pair slot=%d i=%d j=%d\n", pr.slot, pr.i, pr.j);
        std::exit(-1);
      }
      tasks_1.push_back(
          make_intersect_refine_task(t1, slot1[static_cast<size_t>(r1.first)], r1.second, 1, global_nuv));
      tasks_2.push_back(
          make_intersect_refine_task(t2, slot2[static_cast<size_t>(r2.first)], r2.second, 2, global_nuv));
    }

    IntersectChain next;
    run_intersect_refine_batch(tasks_1, next.side1);
    run_intersect_refine_batch(tasks_2, next.side2);
    chains[0] = std::move(next);
  }
}

void intersection(EvalAndConstructTask t1, EvalAndConstructTask t2) {
  if (intersect_use_pair_refine()) {
    intersection_pair_refine(t1, t2);
    return;
  }
  CAD_PROFILE_SCOPE("intersection");
  std::queue<EvalAndConstructTask> eval_queue;
  std::vector<AABBResult> aabb_1_queue;
  std::vector<AABBResult> aabb_2_queue;
  eval_queue.push(t1);
  eval_queue.push(t2);
  int round = 0;

  while (true) {
    ++round;
    printf("Round: %d\n", round);
    int naabbs_1 = 0;
    int naabbs_2 = 0;
    if (!eval_queue.empty()) {
      while (!eval_queue.empty()) {
        auto task = eval_queue.front();
        eval_queue.pop();
        auto result = run_evaluation_and_construction_task(task);
        if (result.eval_task_side == 1) {
          naabbs_1 += result.naabb_width * result.naabb_width;
          aabb_1_queue.push_back(result);
        } else {
          naabbs_2 += result.naabb_width * result.naabb_width;
          aabb_2_queue.push_back(result);
        }
      }
    } else {
      for (const auto &aabb : aabb_1_queue) {
        naabbs_1 += aabb.naabb_width * aabb.naabb_width;
      }
      for (const auto &aabb : aabb_2_queue) {
        naabbs_2 += aabb.naabb_width * aabb.naabb_width;
      }
    }

    float *center_1 = static_cast<float *>(allocate_from_workspace(3 * naabbs_1 * sizeof(float)));
    float *radius_1 = static_cast<float *>(allocate_from_workspace(3 * naabbs_1 * sizeof(float)));
    float *center_2 = static_cast<float *>(allocate_from_workspace(3 * naabbs_2 * sizeof(float)));
    float *radius_2 = static_cast<float *>(allocate_from_workspace(3 * naabbs_2 * sizeof(float)));
    int pos = 0;
    for (auto &aabb : aabb_1_queue) {
      int elem_cnt = aabb.naabb_width * aabb.naabb_width;
      cadMemcpy(center_1 + 3 * pos, aabb.d_aabb_center, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
      cadMemcpy(radius_1 + 3 * pos, aabb.d_aabb_radius, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
      pos += elem_cnt;
    }
    pos = 0;
    for (auto &aabb : aabb_2_queue) {
      int elem_cnt = aabb.naabb_width * aabb.naabb_width;
      cadMemcpy(center_2 + 3 * pos, aabb.d_aabb_center, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
      cadMemcpy(radius_2 + 3 * pos, aabb.d_aabb_radius, elem_cnt * 3 * sizeof(float), CadMemcpyKind::DeviceToDevice);
      pos += elem_cnt;
    }

    CheckIntersectTask check_intersection;
    check_intersection.aabb_cnt1 = naabbs_1;
    check_intersection.aabb_cnt2 = naabbs_2;
    check_intersection.d_aabb_layer1_center = center_1;
    check_intersection.d_aabb_layer2_center = center_2;
    check_intersection.d_aabb_layer1_radius = radius_1;
    check_intersection.d_aabb_layer2_radius = radius_2;
    auto checked_result = check_intersection_of_aabbs(check_intersection);

    int *prefix_sum_1 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_1));
    int *prefix_sum_2 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_2));
    int count_intersections_1 = PrefixSumAdd(checked_result.d_mask_1, prefix_sum_1, checked_result.naabbs_1);
    int count_intersections_2 = PrefixSumAdd(checked_result.d_mask_2, prefix_sum_2, checked_result.naabbs_2);
    int *intersection_ids_1 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * count_intersections_1));
    int *intersection_ids_2 = static_cast<int *>(allocate_from_workspace(sizeof(int32_t) * count_intersections_2));
    auto *h_intersection_ids_1 = static_cast<int *>(std::malloc(sizeof(int32_t) * count_intersections_1));
    auto *h_intersection_ids_2 = static_cast<int *>(std::malloc(sizeof(int32_t) * count_intersections_2));
    gather_idx_kernel_host(intersection_ids_1, checked_result.naabbs_1, prefix_sum_1, checked_result.d_mask_1);
    gather_idx_kernel_host(intersection_ids_2, checked_result.naabbs_2, prefix_sum_2, checked_result.d_mask_2);
    cadMemcpy(h_intersection_ids_1, intersection_ids_1, sizeof(int32_t) * count_intersections_1, CadMemcpyKind::DeviceToHost);
    cadMemcpy(h_intersection_ids_2, intersection_ids_2, sizeof(int32_t) * count_intersections_2, CadMemcpyKind::DeviceToHost);

    printf("Round %d: count_intersections_1 = %d, count_intersections_2 = %d\n", round, count_intersections_1,
           count_intersections_2);
    if (round == 6) break;
    if (count_intersections_1 + count_intersections_2 > 512 && global_nuv > 4) global_nuv /= 2;

    std::vector<EvalAndConstructTask> tasks_1;
    std::vector<EvalAndConstructTask> tasks_2;
    tasks_1.reserve(static_cast<size_t>(count_intersections_1));
    tasks_2.reserve(static_cast<size_t>(count_intersections_2));
    for (int i = 0; i < count_intersections_1; i++) {
      auto res = find_aabb(h_intersection_ids_1[i], aabb_1_queue);
      if (res.first < 0) {
        printf("ERROR! idx == -1\n");
        std::exit(-1);
      }
      auto &aabb = aabb_1_queue[res.first];
      float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
      float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;
      int x = res.second % aabb.naabb_width;
      int y = res.second / aabb.naabb_width;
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
      tasks_1.push_back(t);
    }
    for (int i = 0; i < count_intersections_2; i++) {
      auto res = find_aabb(h_intersection_ids_2[i], aabb_2_queue);
      if (res.first < 0) {
        printf("ERROR! idx == -1\n");
        std::exit(-1);
      }
      auto &aabb = aabb_2_queue[res.first];
      float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
      float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;
      int x = res.second % aabb.naabb_width;
      int y = res.second / aabb.naabb_width;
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
      tasks_2.push_back(t);
    }
    run_intersect_refine_batch(tasks_1, aabb_1_queue);
    run_intersect_refine_batch(tasks_2, aabb_2_queue);

    std::free(h_intersection_ids_1);
    std::free(h_intersection_ids_2);
  }
}
