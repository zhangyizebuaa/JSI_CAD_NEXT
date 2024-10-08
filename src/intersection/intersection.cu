#include "intersection.cuh"
#include <iostream>
#include <queue>
#include <chrono>
#include <atomic>

#include "jsi_cad.hpp"
#include "common/common.cuh"
#include "evaluation/evaluation.cuh"

static int global_nuv = 16;

__global__ void gather_idx_kernel(int *dataOUT, const size_t size, int* pos, int *pre) {
	int gidx = blockIdx.x*blockDim.x + threadIdx.x;
	if(gidx >= size) return;
    if (pre[gidx])
	    dataOUT[pos[gidx]-1] = gidx;
}

//input
//un,vn: the number of u and v
//points: input points (x1|y1|z1|x2|y2|z2|...)
//output
//center: aabbs' center points
//x_radius, y_radius, z_radius
//diagonal: aabbs' diagonals
__global__ void construct_aabbs(int un, int vn, float *points, float *center, float *radius, float *diagonal){
    int id, p0, p1, p2, p3;
    float x_span, y_span, z_span;
    float xmin, ymin, zmin, xmax, ymax, zmax;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= un - 1 || j >= vn - 1) {
        return;
    }

    //bbox id
    id = i * (vn - 1) + j;
    //four points id
    p0 = i * vn + j;
    p1 = i * vn + j + 1;
    p2 = (i + 1) * vn + j;
    p3 = (i + 1) * vn + j + 1;
    //compute aabbs
    xmin = min(points[p0 * ONE_UV_SIZE],     min(points[p1 * ONE_UV_SIZE],     min(points[p2 * ONE_UV_SIZE],     points[p3 * ONE_UV_SIZE])));
    ymin = min(points[p0 * ONE_UV_SIZE + 1], min(points[p1 * ONE_UV_SIZE + 1], min(points[p2 * ONE_UV_SIZE + 1], points[p3 * ONE_UV_SIZE + 1])));
    zmin = min(points[p0 * ONE_UV_SIZE + 2], min(points[p1 * ONE_UV_SIZE + 2], min(points[p2 * ONE_UV_SIZE + 2], points[p3 * ONE_UV_SIZE + 2])));
    xmax = max(points[p0 * ONE_UV_SIZE],     max(points[p1 * ONE_UV_SIZE],     max(points[p2 * ONE_UV_SIZE],     points[p3 * ONE_UV_SIZE])));
    ymax = max(points[p0 * ONE_UV_SIZE + 1], max(points[p1 * ONE_UV_SIZE + 1], max(points[p2 * ONE_UV_SIZE + 1], points[p3 * ONE_UV_SIZE + 1])));
    zmax = max(points[p0 * ONE_UV_SIZE + 2], max(points[p1 * ONE_UV_SIZE + 2], max(points[p2 * ONE_UV_SIZE + 2], points[p3 * ONE_UV_SIZE + 2])));
    x_span = xmax - xmin;
    y_span = ymax - ymin;
    z_span = zmax - zmin;
    center[id * 3 + 0] = (xmin + xmax) / 2;
    center[id * 3 + 1] = (ymin + ymax) / 2;
    center[id * 3 + 2] = (zmin + zmax) / 2;
    radius[id * 3 + 0] = x_span / 2;
    radius[id * 3 + 1] = y_span / 2;
    radius[id * 3 + 2] = z_span / 2;
    diagonal[id] = sqrt(x_span * x_span + y_span * y_span + z_span * z_span);
}


__global__ void para_check_aabbs(int aabb_cnt1, float *aabb_layer1_center, float *aabb_layer1_radius, int aabb_cnt2, float *aabb_layer2_center, float *aabb_layer2_radius, int *mask1, int *mask2) {
    int global_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    int global_idx_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (global_idx_x >= aabb_cnt1 || global_idx_y >= aabb_cnt2) {
        return;
    }

    float x_center_1 = *(aabb_layer1_center + global_idx_x * 3 + 0);
    float y_center_1 = *(aabb_layer1_center + global_idx_x * 3 + 1);
    float z_center_1 = *(aabb_layer1_center + global_idx_x * 3 + 2);
    float x_half_size_1 = *(aabb_layer1_radius + global_idx_x * 3 + 0);
    float y_half_size_1 = *(aabb_layer1_radius + global_idx_x * 3 + 1);
    float z_half_size_1 = *(aabb_layer1_radius + global_idx_x * 3 + 2);

    float x_center_2 = *(aabb_layer2_center + global_idx_y * 3 + 0);
    float y_center_2 = *(aabb_layer2_center + global_idx_y * 3 + 1);
    float z_center_2 = *(aabb_layer2_center + global_idx_y * 3 + 2);
    float x_half_size_2 = *(aabb_layer2_radius + global_idx_y * 3 + 0);
    float y_half_size_2 = *(aabb_layer2_radius + global_idx_y * 3 + 1);
    float z_half_size_2 = *(aabb_layer2_radius + global_idx_y * 3 + 2);

    if (fabs(x_center_1 - x_center_2) < (x_half_size_1 + x_half_size_2) &&
        fabs(y_center_1 - y_center_2) < (y_half_size_1 + y_half_size_2) &&
        fabs(z_center_1 - z_center_2) < (z_half_size_1 + z_half_size_2)) {
            atomicOr(mask1 + global_idx_x, 1);
            atomicOr(mask2 + global_idx_y, 1);
        }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        printf("Typical resolution in this round: %lf\n", sqrt((x_half_size_1 + x_half_size_2) * (x_half_size_1 + x_half_size_2) + (y_half_size_1 + y_half_size_2) * (y_half_size_1 + y_half_size_2) + (z_half_size_1 + z_half_size_2) * (z_half_size_1 + z_half_size_2)));
        printf("x: [%lf, %lf], y: [%lf, %lf], z: [%lf, %lf]\n", fabs(x_center_1 - x_center_2), (x_half_size_1 + x_half_size_2),
                fabs(y_center_1 - y_center_2), (y_half_size_1 + y_half_size_2),
                fabs(z_center_1 - z_center_2), (z_half_size_1 + z_half_size_2));
    }
}

AABBResult run_evaluation_and_construction_task(EvalAndConstructTask &task) {
    int nuv = task.nuv;

    float ustart = task.ustart;
    float vstart = task.vstart;
    float ustop = task.ustop;
    float vstop = task.vstop;
    float ustep = (ustop - ustart) / nuv;
    float vstep = (vstop - vstart) / nuv;
    int naabb_width = nuv - 1;

    float *d_results;
    float *d_center;
    float *d_radius;
    float *d_diagonal;

    checkError(cudaMalloc((void**)&d_results, ONE_UV_SIZE * nuv * nuv *  sizeof(float)), "alloc d_results");
    checkError(cudaMalloc((void**)&d_center, 3 * naabb_width * naabb_width * sizeof(float)), "alloc d_center");
    checkError(cudaMalloc((void**)&d_radius, 3 * naabb_width * naabb_width * sizeof(float)), "alloc d_radius");
    checkError(cudaMalloc((void**)&d_diagonal, naabb_width * naabb_width * sizeof(float)), "alloc d_diagonal");

    dim3 dimBlock(16, 16);
	dim3 dimGrid((nuv + dimBlock.x - 1) / dimBlock.x, (nuv + dimBlock.y - 1) / dimBlock.y);

    EG_spline2dDeriv_irrational<<<dimGrid, dimBlock>>>(task.d_ivec, task.d_data, ustep, vstep, ustart, vstart, nuv, d_results);
    construct_aabbs<<<dimGrid, dimBlock>>>(nuv, nuv, d_results, d_center, d_radius, d_diagonal);

    checkError(cudaFree(d_results), "free d_results");

    AABBResult res;
    res.naabb_width = naabb_width;
    res.d_aabb_center = d_center;
    res.d_aabb_radius = d_radius;
    res.d_aabb_diagonal = d_diagonal;
    res.eval_task_side = task.eval_task_side;

    res.ustart = task.ustart;
    res.vstart = task.vstart;
    res.ustop = task.ustop;
    res.vstop = task.vstop;
    res.nuv = task.nuv;

    return res;
}

CheckedIntersectionResult check_intersection_of_aabbs(CheckIntersectTask t) {
    int *d_mask_1;
    int *d_mask_2;
    checkError(cudaMalloc((void**)&d_mask_1, t.aabb_cnt1 * sizeof(int)), "alloc 1 d_mask");
    checkError(cudaMemset(d_mask_1, 0, t.aabb_cnt1 * sizeof(int)), "set zero for d_mask_1");
    checkError(cudaMalloc((void**)&d_mask_2, t.aabb_cnt2 * sizeof(int)), "alloc 2 d_mask");
    checkError(cudaMemset(d_mask_2, 0, t.aabb_cnt2 * sizeof(int)), "set zero for d_mask_2");

    dim3 dimBlock_search(16, 16);
	dim3 dimGrid_search((t.aabb_cnt1 + dimBlock_search.x - 1) / dimBlock_search.x, (t.aabb_cnt2 + dimBlock_search.y - 1) / dimBlock_search.y);
    para_check_aabbs<<<dimGrid_search, dimBlock_search>>>(t.aabb_cnt1, t.d_aabb_layer1_center, t.d_aabb_layer1_radius, t.aabb_cnt2, t.d_aabb_layer2_center, t.d_aabb_layer2_radius, d_mask_1, d_mask_2);

    CheckedIntersectionResult res;
    res.d_mask_1 = d_mask_1;
    res.d_mask_2 = d_mask_2;
    res.naabbs_1 = t.aabb_cnt1;
    res.naabbs_2 = t.aabb_cnt2;

    return res;
}

std::pair<int, int> find_aabb(int id, std::vector<AABBResult>& aabbs) {
    int total = 0;
    for (int i = 0; i < aabbs.size(); i++) {
        auto &aabb = aabbs[i];
        total += aabb.naabb_width * aabb.naabb_width;
        if (total > id) {
            return {i, id - (total - aabb.naabb_width * aabb.naabb_width)};
        }
    }
    return {-1, -1};
}

void intersection(EvalAndConstructTask t1, EvalAndConstructTask t2) {
    std::queue<EvalAndConstructTask> eval_queue;
    std::vector<AABBResult> aabb_1_queue;
    std::vector<AABBResult> aabb_2_queue;

    std::queue<CheckIntersectTask> check_intersection_queue;
    std::queue<CheckedIntersectionResult> intersection_res_queue;

    // push initiall eval queue and check queue
    eval_queue.push(t1);
    eval_queue.push(t2);

    int n = 0;
    while(true) {
        n++;
        printf("Round: %d\n", n);

        int naabbs_1 = 0;
        int naabbs_2 = 0;
        // do evaluation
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
        eval_queue = std::queue<EvalAndConstructTask>();
        // merge eval results
        float *d_center_1;
        float *d_radius_1;
        float *d_diagonal_1;
        float *d_center_2;
        float *d_radius_2;
        float *d_diagonal_2;
        checkError(cudaMalloc((void**)&d_center_1, 3 * naabbs_1 * sizeof(float)), "alloc 1 d_center");
        checkError(cudaMalloc((void**)&d_radius_1, 3 * naabbs_1 * sizeof(float)), "alloc 1 d_radius");
        checkError(cudaMalloc((void**)&d_diagonal_1, naabbs_1 * sizeof(float)), "alloc 1 d_diagonal");
        checkError(cudaMalloc((void**)&d_center_2, 3 * naabbs_2 * sizeof(float)), "alloc 2 d_center");
        checkError(cudaMalloc((void**)&d_radius_2, 3 * naabbs_2 * sizeof(float)), "alloc 2 d_radius");
        checkError(cudaMalloc((void**)&d_diagonal_2, naabbs_2 * sizeof(float)), "alloc 2 d_diagonal");
        int pos = 0;
        for (auto& aabb : aabb_1_queue) {
            int elem_cnt = aabb.naabb_width * aabb.naabb_width;
            checkError(cudaMemcpy(d_center_1 + 3 * pos, aabb.d_aabb_center, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice), "copy 1 d_center");
            checkError(cudaMemcpy(d_radius_1 + 3 * pos, aabb.d_aabb_radius, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice), "copy 1 d_radius");
            checkError(cudaMemcpy(d_diagonal_1 + pos, aabb.d_aabb_diagonal, elem_cnt * sizeof(float), cudaMemcpyDeviceToDevice), "copy 1 d_diagonal");
            checkError(cudaFree(aabb.d_aabb_center), "free 1 d_center");
            checkError(cudaFree(aabb.d_aabb_radius), "free 1 d_radius");
            checkError(cudaFree(aabb.d_aabb_diagonal), "free 1 d_diagonal");
            pos += elem_cnt;
        }
        pos = 0;
        for (auto& aabb : aabb_2_queue) {
            int elem_cnt = aabb.naabb_width * aabb.naabb_width;
            checkError(cudaMemcpy(d_center_2 + 3 * pos, aabb.d_aabb_center, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice), "copy 2 d_center");
            checkError(cudaMemcpy(d_radius_2 + 3 * pos, aabb.d_aabb_radius, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice), "copy 2 d_radius");
            checkError(cudaMemcpy(d_diagonal_2 + pos, aabb.d_aabb_diagonal, elem_cnt * sizeof(float), cudaMemcpyDeviceToDevice), "copy 2 d_diagonal");
            checkError(cudaFree(aabb.d_aabb_center), "free 2 d_center");
            checkError(cudaFree(aabb.d_aabb_radius), "free 2 d_radius");
            checkError(cudaFree(aabb.d_aabb_diagonal), "free 2 d_diagonal");
            pos += elem_cnt;
        }

        CheckIntersectTask check_intersection;
        check_intersection.aabb_cnt1 = naabbs_1;
        check_intersection.aabb_cnt2 = naabbs_2;
        check_intersection.d_aabb_layer1_center = d_center_1;
        check_intersection.d_aabb_layer2_center = d_center_2;
        check_intersection.d_aabb_layer1_radius = d_radius_1;
        check_intersection.d_aabb_layer2_radius = d_radius_2;
        // run check on merged results
        auto checked_result = check_intersection_of_aabbs(check_intersection);
        // todo: check precision and quit with center
        checkError(cudaFree(check_intersection.d_aabb_layer1_center), "free d_aabb_layer1_center");
        checkError(cudaFree(check_intersection.d_aabb_layer1_radius), "free d_aabb_layer1_radius");
        checkError(cudaFree(check_intersection.d_aabb_layer2_center), "free d_aabb_layer2_center");
        checkError(cudaFree(check_intersection.d_aabb_layer2_radius), "free d_aabb_layer2_radius");

        float *h_diagonal_1 = (float*)malloc(naabbs_1 * sizeof(float));
        cudaMemcpy(h_diagonal_1, d_diagonal_1, naabbs_1 * sizeof(float), cudaMemcpyDeviceToHost);
        checkError(cudaFree(d_diagonal_1), "free d_diagonal_1");
        checkError(cudaFree(d_diagonal_2), "free d_diagonal_2");
        if(checked_result.naabbs_1 == 0 || checked_result.naabbs_2 == 0) {
            exit(-1);
        }
        // reduce check results
        int *d_prefixSum_1 = nullptr;
        int *d_prefixSum_2 = nullptr;
        checkError(cudaMalloc((void**)&d_prefixSum_1, sizeof(int32_t) * checked_result.naabbs_1), "alloc prerfixsum for 1");
        checkError(cudaMalloc((void**)&d_prefixSum_2, sizeof(int32_t) * checked_result.naabbs_2), "alloc prerfixsum for 2"); 
        int count_intersections_1 = PrefixSumAdd(checked_result.d_mask_1, d_prefixSum_1, checked_result.naabbs_1);
        int count_intersections_2 = PrefixSumAdd(checked_result.d_mask_2, d_prefixSum_2, checked_result.naabbs_2);
        // retrieve intersections
        int *d_intersection_ids_1;
        int *d_intersection_ids_2;
        checkError(cudaMalloc((void**)&d_intersection_ids_1, sizeof(int32_t) * count_intersections_1), "alloc intersection for 1");
        checkError(cudaMalloc((void**)&d_intersection_ids_2, sizeof(int32_t) * count_intersections_2), "alloc intersection for 2");
        int *h_intersection_ids_1 = (int *)(malloc(sizeof(int32_t) * count_intersections_1));
        int *h_intersection_ids_2 = (int *)(malloc(sizeof(int32_t) * count_intersections_2));

        int grid_size_1 = (checked_result.naabbs_1 + 256 - 1) / 256;
        dim3 block_dim_1(256);
        dim3 grid_dim_1(grid_size_1);
        gather_idx_kernel<<<grid_dim_1, block_dim_1>>>(d_intersection_ids_1, checked_result.naabbs_1, d_prefixSum_1, checked_result.d_mask_1);
        cudaMemcpy(h_intersection_ids_1, d_intersection_ids_1, sizeof(int) * count_intersections_1, cudaMemcpyDeviceToHost);
        int grid_size_2 = (checked_result.naabbs_2 + 256 - 1) / 256;
        dim3 block_dim_2(256);
        dim3 grid_dim_2(grid_size_2);
        gather_idx_kernel<<<grid_dim_2, block_dim_2>>>(d_intersection_ids_2, checked_result.naabbs_2, d_prefixSum_2, checked_result.d_mask_2);
        cudaMemcpy(h_intersection_ids_2, d_intersection_ids_2, sizeof(int) * count_intersections_2, cudaMemcpyDeviceToHost);
        // cudaFree
        checkError(cudaFree(d_intersection_ids_1), "free d_intersection_ids_1");
        checkError(cudaFree(d_intersection_ids_2), "free d_intersection_ids_2");

        // add new eval tasks
        printf("Round %d: count_intersections_1 = %d, count_intersections_2 = %d\n", n, count_intersections_1, count_intersections_2);
        if(n == 6) {
            break;
        }

        if (count_intersections_1 + count_intersections_1 > 512 && global_nuv > 4) {
            global_nuv /= 2;
        }
        for (int i = 0; i < count_intersections_1; i++) {
            auto res = find_aabb(h_intersection_ids_1[i], aabb_1_queue);
            int idx = res.first;
            int bbox_id = res.second;
            if(idx == -1) {
                printf("ERROR! idx == -1\n");
                exit(-1);
            }

            auto& aabb = aabb_1_queue[idx];
            float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
            float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;

            int x = bbox_id % aabb.naabb_width;
            int y = bbox_id / aabb.naabb_width;
            float bbox_ustart = aabb.ustart + ustep * x;
            float bbox_vstart = aabb.vstart + vstep * y;

            if (i < 3) {
                printf("Example intersection coord: (%lf, %lf)\n", bbox_ustart + ustep / 2, bbox_vstart + vstep / 2);
            }

            EvalAndConstructTask t;
            t.d_data = t1.d_data;
            t.d_ivec = t1.d_ivec;
            t.d_ndata = t1.d_ndata;
            t.eval_task_side = 1;
            t.nuv = global_nuv;
            t.ustart = bbox_ustart;
            t.ustop = bbox_ustart + ustep;
            t.vstart = bbox_vstart;
            t.vstop = bbox_vstart + vstep;

            // printf("id: %d, %d\n", idx, bbox_id);
            // printf("1: (%lf, %lf)\n",t.ustart, t.vstart);

            eval_queue.push(t);
        }
        for (int i = 0; i < count_intersections_2; i++) {
            auto res = find_aabb(h_intersection_ids_2[i], aabb_2_queue);
            int idx = res.first;
            int bbox_id = res.second;
            if(idx == -1) {
                printf("ERROR! idx == -1\n");
                exit(-1);
            }

            auto& aabb = aabb_2_queue[idx];
            float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
            float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;

            int x = bbox_id % aabb.naabb_width;
            int y = bbox_id / aabb.naabb_width;
            float bbox_ustart = aabb.ustart + ustep * x;
            float bbox_vstart = aabb.vstart + vstep * y;

            EvalAndConstructTask t;
            t.d_data = t2.d_data;
            t.d_ivec = t2.d_ivec;
            t.d_ndata = t2.d_ndata;
            t.eval_task_side = 2;
            t.nuv = global_nuv;
            t.ustart = bbox_ustart;
            t.ustop = bbox_ustart + ustep;
            t.vstart = bbox_vstart;
            t.vstop = bbox_vstart + vstep;

            eval_queue.push(t);
        }

        aabb_1_queue.clear();
        aabb_2_queue.clear();
    }
    return;
}
