#include "distance_analysis.cuh"
#include <climits>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <chrono>
#include <cub/cub.cuh>

#include "jsi_cad.hpp"
#include "evaluation/evaluation.cuh"

static int global_nuv = 64;
static int next_nuv = 16;
static int k_of_topk = 8;
static int max_layers = 4;
static int eval_block_x = 8;
static int eval_block_y = 8;
static bool use_time = false;

__global__ void gather_idx_kernel(int *dataOUT, const size_t size, int max_num, int* pos, int *pre) {
    int gidx = blockIdx.x*blockDim.x + threadIdx.x;
    if(gidx >= size) return;
    if (pre[gidx] && pre[gidx] < max_num)
        dataOUT[pos[gidx]-1] = gidx;
}

//input
//un,vn: the number of u and v
//points: input points (x1|y1|z1|x2|y2|z2|...)
//output
//center: aabbs' center points
//x_radius, y_radius, z_radius
//diagonal: aabbs' diagonals
__global__ void construct_aabbs_distance(int un, int vn, float *points, float *center, float *radius, float *diagonal){
    int id, p0, p1, p2, p3;
    float x_span, y_span, z_span;
    float xmin, ymin, zmin, xmax, ymax, zmax;
    float k = 0;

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
    x_span = xmax - xmin + 2 * k;
    y_span = ymax - ymin + 2 * k;
    z_span = zmax - zmin + 2 * k;
    center[id * 3 + 0] = (xmin - k + xmax + k) / 2;
    center[id * 3 + 1] = (ymin - k + ymax + k) / 2;
    center[id * 3 + 2] = (zmin - k + zmax + k) / 2;
    radius[id * 3 + 0] = x_span / 2;
    radius[id * 3 + 1] = y_span / 2;
    radius[id * 3 + 2] = z_span / 2;
    diagonal[id] = sqrt(x_span * x_span + y_span * y_span + z_span * z_span);
}


__global__ void para_check_aabbs_distance(int aabb_cnt1, float *aabb_layer1_center, int aabb_cnt2, float *aabb_layer2_center, float *distance_ab) {
    int global_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    int global_idx_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (global_idx_x >= aabb_cnt1 || global_idx_y >= aabb_cnt2) {
        return;
    }

    float x_center_1 = *(aabb_layer1_center + global_idx_x * 3 + 0);
    float y_center_1 = *(aabb_layer1_center + global_idx_x * 3 + 1);
    float z_center_1 = *(aabb_layer1_center + global_idx_x * 3 + 2);

    float x_center_2 = *(aabb_layer2_center + global_idx_y * 3 + 0);
    float y_center_2 = *(aabb_layer2_center + global_idx_y * 3 + 1);
    float z_center_2 = *(aabb_layer2_center + global_idx_y * 3 + 2);

    float dist = sqrt(((fabs(x_center_1 - x_center_2)) * (fabs(x_center_1 - x_center_2))) +
        ((fabs(y_center_1 - y_center_2)) * (fabs(y_center_1 - y_center_2))) +
        ((fabs(z_center_1 - z_center_2)) * (fabs(z_center_1 - z_center_2))));
    
    distance_ab[global_idx_x * aabb_cnt2 + global_idx_y] = dist;
}

__global__ void para_mark_mask(int *mask1, int *mask2, int aabb_cnt1, int aabb_cnt2, float *d_distance, float d_max_distance) {
    size_t global_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t global_idx_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (global_idx_x >= aabb_cnt1 || global_idx_y >= aabb_cnt2) {
        return;
    }
    size_t dist_id = global_idx_x * aabb_cnt2 + global_idx_y;
    float dist = d_distance[dist_id];
    if (dist <= d_max_distance) {
        atomicOr(mask1 + global_idx_x, 1);
        // printf("Mask: %d: %lf < %lf\n", global_idx_y, dist, d_max_distance);
        atomicOr(mask2 + global_idx_y, 1);
    }
}

AABBResult run_evaluation_and_construction_task(EvalAndConstructTask &task, cudaStream_t stream) {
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

    d_results = (float*)allocate_from_workspace(ONE_UV_SIZE * nuv * nuv *  sizeof(float));
    d_center = (float*)allocate_from_workspace(3 * naabb_width * naabb_width * sizeof(float));
    d_radius = (float*)allocate_from_workspace(3 * naabb_width * naabb_width * sizeof(float));
    d_diagonal = (float*)allocate_from_workspace(naabb_width * naabb_width * sizeof(float));

    dim3 dimBlock_eval(eval_block_x, eval_block_y);
    dim3 dimGrid_eval((nuv + dimBlock_eval.x - 1) / dimBlock_eval.x, (nuv + dimBlock_eval.y - 1) / dimBlock_eval.y);

    EG_spline2dDeriv_irrational<<<dimGrid_eval, dimBlock_eval, 0, stream>>>(task.d_ivec, task.d_data, ustep, vstep, ustart, vstart, nuv, d_results);

    dim3 dimBlock(16, 16);
    dim3 dimGrid((nuv + dimBlock.x - 1) / dimBlock.x, (nuv + dimBlock.y - 1) / dimBlock.y);

    construct_aabbs_distance<<<dimGrid, dimBlock, 0, stream>>>(nuv, nuv, d_results, d_center, d_radius, d_diagonal);

    // checkError(cudaFree(d_results), "free d_results");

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

CheckDistanceResult check_distance_of_aabbs(CheckDistanceTask t) {
    size_t num_elements_sz = t.aabb_cnt1 * t.aabb_cnt2;
    printf("num_elements: %lu\n", num_elements_sz);
    // if (num_elements_sz > INT_MAX) {
    //     printf("num_elements: %lu * %lu = %lu > INTMAX\n", t.aabb_cnt1, t.aabb_cnt2, num_elements_sz);
    //     exit(-1);
    // }
    size_t num_elements = num_elements_sz;

    int *d_mask_1;
    int *d_mask_2;
    float *d_distance_ab;
    float *d_distance_ab_sorted;
    d_mask_1 = (int*)allocate_from_workspace(t.aabb_cnt1 * sizeof(int));
    checkError(cudaMemsetAsync(d_mask_1, 0, t.aabb_cnt1 * sizeof(int)), "set zero for d_mask_1");
    d_mask_2 = (int*)allocate_from_workspace(t.aabb_cnt2 * sizeof(int));
    checkError(cudaMemsetAsync(d_mask_2, 0, t.aabb_cnt2 * sizeof(int)), "set zero for d_mask_2");
    d_distance_ab = (float*)allocate_from_workspace(num_elements * sizeof(float));
    d_distance_ab_sorted = (float*)allocate_from_workspace(num_elements * sizeof(float));

    dim3 dimBlock_search(16, 16);
    dim3 dimGrid_search((t.aabb_cnt1 + dimBlock_search.x - 1) / dimBlock_search.x, (t.aabb_cnt2 + dimBlock_search.y - 1) / dimBlock_search.y);
    para_check_aabbs_distance<<<dimGrid_search, dimBlock_search>>>(t.aabb_cnt1, t.d_aabb_layer1_center, t.aabb_cnt2, t.d_aabb_layer2_center, d_distance_ab);

    // Allocate temporary storage
    size_t  temp_storage_bytes  = 0;
    void    *d_temp_storage     = NULL;
    cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_distance_ab, d_distance_ab_sorted, num_elements);
    d_temp_storage = allocate_from_workspace(temp_storage_bytes);
    cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_distance_ab, d_distance_ab_sorted, num_elements);

    // get kth elem
    size_t k = min((size_t)k_of_topk, num_elements) - 1;
    float h_kth_distance = 0;

    if (d_distance_ab_sorted == nullptr) {
        printf("Error: d_distance_ab_sorted allocation failed!\n");
        exit(-1);
    }

    checkError(cudaMemcpy(&h_kth_distance, d_distance_ab_sorted + k, sizeof(float), cudaMemcpyDeviceToHost), "copy kth");

    // filter by min max dist
    para_mark_mask<<<dimGrid_search, dimBlock_search>>>(d_mask_1, d_mask_2, t.aabb_cnt1, t.aabb_cnt2, d_distance_ab, h_kth_distance);

    // checkError(cudaFree(d_distance_ab), "free d_distance_ab");
    // checkError(cudaFree(d_distance_ab_sorted), "free d_distance_ab_sorted");

    CheckDistanceResult res;
    res.d_mask_1 = d_mask_1;
    res.d_mask_2 = d_mask_2;
    res.naabbs_1 = t.aabb_cnt1;
    res.naabbs_2 = t.aabb_cnt2;
    res.h_kth_distance = h_kth_distance;

    return res;
}

std::pair<size_t, size_t> find_aabb(size_t id, std::vector<AABBResult>& aabbs) {
    size_t total = 0;
    for (int i = 0; i < aabbs.size(); i++) {
        auto &aabb = aabbs[i];
        total += (size_t)aabb.naabb_width * aabb.naabb_width;
        if (total > id) {
            return std::pair<size_t, size_t>(i, id - (total - (size_t)aabb.naabb_width * aabb.naabb_width));
        }
    }
    return std::pair<size_t, size_t>(-1, -1);
}

float minimum_distance(const EvalAndConstructTask &t1, const EvalAndConstructTask &t2) {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point find_aabb_begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point eval_construct_begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point merge_begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point dist_begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point gather_begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point find_aabb_end = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point eval_construct_end = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point merge_end = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point dist_end = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point gather_end = std::chrono::steady_clock::now();

    long long total_find_aabb = 0;
    long long total_eval_construct = 0;
    long long total_merge = 0;
    long long total_dist = 0;
    long long total_gather = 0;


    float current_min_dist = 0;
    std::queue<EvalAndConstructTask> eval_queue;
    std::vector<AABBResult> aabb_1_queue;
    std::vector<AABBResult> aabb_2_queue;

    std::queue<CheckDistanceTask> check_distance_queue;
    std::queue<CheckDistanceResult> intersection_res_queue;

    // push initiall eval queue and check queue
    eval_queue.push(t1);
    eval_queue.push(t2);
    size_t naabbs_1 = (t1.nuv - 1) * (t1.nuv - 1);
    size_t naabbs_2 = (t2.nuv - 1) * (t2.nuv - 1);

    int n = 0;
    while(true) {
        n++;
        printf("Round: %d\n", n);

        eval_construct_begin = std::chrono::steady_clock::now();

        float *d_center_1;
        float *d_radius_1;
        float *d_diagonal_1;
        float *d_center_2;
        float *d_radius_2;
        float *d_diagonal_2;
        d_center_1 = (float*)allocate_from_workspace(3 * naabbs_1 * sizeof(float));
        d_radius_1 = (float*)allocate_from_workspace(3 * naabbs_1 * sizeof(float));
        d_diagonal_1 = (float*)allocate_from_workspace(naabbs_1 * sizeof(float));
        d_center_2 = (float*)allocate_from_workspace(3 * naabbs_2 * sizeof(float));
        d_radius_2 = (float*)allocate_from_workspace(3 * naabbs_2 * sizeof(float));
        d_diagonal_2 = (float*)allocate_from_workspace(naabbs_2 * sizeof(float));
        int pos_side1 = 0;
        int pos_side2 = 0;

        // do evaluation
        while (!eval_queue.empty()) {
            auto task = eval_queue.front();
            eval_queue.pop();
            auto result = run_evaluation_and_construction_task(task, cuda_streams[current_stream_id]);
            int elem_cnt = result.naabb_width * result.naabb_width;

            if (result.eval_task_side == 1) {
                aabb_1_queue.push_back(result);
                checkError(cudaMemcpyAsync(d_center_1 + 3 * pos_side1, result.d_aabb_center, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice, cuda_streams[current_stream_id]), "copy 1 d_center");
                checkError(cudaMemcpyAsync(d_radius_1 + 3 * pos_side1, result.d_aabb_radius, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice, cuda_streams[current_stream_id]), "copy 1 d_radius");
                checkError(cudaMemcpyAsync(d_diagonal_1 + pos_side1, result.d_aabb_diagonal, elem_cnt * sizeof(float), cudaMemcpyDeviceToDevice, cuda_streams[current_stream_id]), "copy 1 d_diagonal");
                pos_side1 += elem_cnt;
                current_stream_id = (current_stream_id + 1) % num_cuda_streams;
            } else {
                aabb_2_queue.push_back(result);
                checkError(cudaMemcpyAsync(d_center_2 + 3 * pos_side2, result.d_aabb_center, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice, cuda_streams[current_stream_id]), "copy 2 d_center");
                checkError(cudaMemcpyAsync(d_radius_2 + 3 * pos_side2, result.d_aabb_radius, elem_cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice, cuda_streams[current_stream_id]), "copy 2 d_radius");
                checkError(cudaMemcpyAsync(d_diagonal_2 + pos_side2, result.d_aabb_diagonal, elem_cnt * sizeof(float), cudaMemcpyDeviceToDevice, cuda_streams[current_stream_id]), "copy 2 d_diagonal");
                pos_side2 += elem_cnt;
                current_stream_id = (current_stream_id + 1) % num_cuda_streams;
            }
        }
        eval_queue = std::queue<EvalAndConstructTask>();
        if (use_time) {cudaDeviceSynchronize();}
        eval_construct_end = std::chrono::steady_clock::now();

        merge_begin = std::chrono::steady_clock::now();
        // merge eval results
        for (int i = 0; i < num_cuda_streams; i++) {
            cudaEvent_t event;
            cudaEventCreate(&event);
            cudaEventRecord(event, cuda_streams[i]);
            cudaStreamWaitEvent(0, event);
            cudaEventDestroy(event);
        }
        merge_end = std::chrono::steady_clock::now();

        dist_begin = std::chrono::steady_clock::now();
        CheckDistanceTask check_distance;
        check_distance.aabb_cnt1 = naabbs_1;
        check_distance.aabb_cnt2 = naabbs_2;
        check_distance.d_aabb_layer1_center = d_center_1;
        check_distance.d_aabb_layer2_center = d_center_2;
        check_distance.d_aabb_layer1_radius = d_radius_1;
        check_distance.d_aabb_layer2_radius = d_radius_2;
        check_distance.d_aabb_layer1_diagonal = d_diagonal_1;
        check_distance.d_aabb_layer2_diagonal = d_diagonal_2;
        // run check on merged results
        auto checked_result = check_distance_of_aabbs(check_distance);
        
        if(checked_result.naabbs_1 == 0 || checked_result.naabbs_2 == 0) {
            break;
        }
        current_min_dist = checked_result.h_kth_distance;
        printf("[current_min_dist] %lf\n", checked_result.h_kth_distance);
        dist_end = std::chrono::steady_clock::now();

        gather_begin = std::chrono::steady_clock::now();
        // reduce check results
        int *d_prefixSum_1 = nullptr;
        int *d_prefixSum_2 = nullptr;
        d_prefixSum_1 = (int*)allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_1);
        d_prefixSum_2 = (int*)allocate_from_workspace(sizeof(int32_t) * checked_result.naabbs_1);
        int count_possible_dist_1 = min(PrefixSumAdd(checked_result.d_mask_1, d_prefixSum_1, checked_result.naabbs_1), k_of_topk);
        int count_possible_dist_2 = min(PrefixSumAdd(checked_result.d_mask_2, d_prefixSum_2, checked_result.naabbs_2), k_of_topk);
        // retrieve possible dist
        int *d_dist_ids_1;
        int *d_dist_ids_2;
        d_dist_ids_1 = (int*)allocate_from_workspace(sizeof(int32_t) * count_possible_dist_1);
        d_dist_ids_2 = (int*)allocate_from_workspace(sizeof(int32_t) * count_possible_dist_1);
        int *h_dist_ids_1 = (int *)(malloc(sizeof(int32_t) * count_possible_dist_1));
        int *h_dist_ids_2 = (int *)(malloc(sizeof(int32_t) * count_possible_dist_2));

        int grid_size_1 = (checked_result.naabbs_1 + 128 - 1) / 128;
        dim3 block_dim_1(128);
        dim3 grid_dim_1(grid_size_1);
        gather_idx_kernel<<<grid_dim_1, block_dim_1>>>(d_dist_ids_1, checked_result.naabbs_1, k_of_topk, d_prefixSum_1, checked_result.d_mask_1);
        int grid_size_2 = (checked_result.naabbs_2 + 128 - 1) / 128;
        dim3 block_dim_2(128);
        dim3 grid_dim_2(grid_size_2);
        gather_idx_kernel<<<grid_dim_2, block_dim_2>>>(d_dist_ids_2, checked_result.naabbs_2, k_of_topk, d_prefixSum_2, checked_result.d_mask_2);
        cudaMemcpy(h_dist_ids_1, d_dist_ids_1, sizeof(int) * count_possible_dist_1, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dist_ids_2, d_dist_ids_2, sizeof(int) * count_possible_dist_2, cudaMemcpyDeviceToHost);
        
        if (use_time) {cudaDeviceSynchronize();}
        gather_end = std::chrono::steady_clock::now();

        // add new eval tasks
        end = std::chrono::steady_clock::now();
        printf("Round %d: took %lfms, count_possible_dist_1 = %d, count_possible_dist_2 = %d\n", n, std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count()/1000.0, count_possible_dist_1, count_possible_dist_2);
        begin = std::chrono::steady_clock::now();
        
        if (n == 1) {
            global_nuv = next_nuv;
        }

        if(n == max_layers) {
            // exit(-1);
            break;
        }

        find_aabb_begin = std::chrono::steady_clock::now();
        size_t new_naabbs_1 = 0;
        for (int i = 0; i < count_possible_dist_1; i++) {
            auto res = find_aabb(h_dist_ids_1[i], aabb_1_queue);
            int idx = res.first;
            int bbox_id = res.second;
            if(idx == -1) {
                printf("ERROR! idx == -1 for %d\n", h_dist_ids_1[i]);
                exit(-1);
            }

            auto& aabb = aabb_1_queue[idx];
            float ustep = (aabb.ustop - aabb.ustart) / aabb.nuv;
            float vstep = (aabb.vstop - aabb.vstart) / aabb.nuv;

            int x = bbox_id % aabb.naabb_width;
            int y = bbox_id / aabb.naabb_width;
            float bbox_ustart = aabb.ustart + ustep * x;
            float bbox_vstart = aabb.vstart + vstep * y;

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

            new_naabbs_1 += (t.nuv - 1) * (t.nuv - 1);

            if (i == 0) {
                printf("[1]: (%lf, %lf)\n",(t.ustart + t.ustop) / 2, (t.vstart + t.vstop) / 2);
            }

            eval_queue.push(t);
        }

        size_t new_naabbs_2 = 0;
        for (int i = 0; i < count_possible_dist_2; i++) {
            auto res = find_aabb(h_dist_ids_2[i], aabb_2_queue);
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

            new_naabbs_2 += (t.nuv - 1) * (t.nuv - 1);

            if (i == 0) {
                printf("[2]: (%lf, %lf)\n",(t.ustart + t.ustop) / 2, (t.vstart + t.vstop) / 2);
            }

            eval_queue.push(t);
        }

        aabb_1_queue.clear();
        aabb_2_queue.clear();
        naabbs_1 = new_naabbs_1;
        naabbs_2 = new_naabbs_2;

        if (eval_queue.empty()) {
            break;
        }
        find_aabb_end = std::chrono::steady_clock::now();

        total_find_aabb += std::chrono::duration_cast<std::chrono::microseconds>(find_aabb_end - find_aabb_begin).count();
        total_eval_construct += std::chrono::duration_cast<std::chrono::microseconds>(eval_construct_end - eval_construct_begin).count();
        total_merge += std::chrono::duration_cast<std::chrono::microseconds>(merge_end - merge_begin).count();
        total_dist += std::chrono::duration_cast<std::chrono::microseconds>(dist_end - dist_begin).count();
        total_gather += std::chrono::duration_cast<std::chrono::microseconds>(gather_end - gather_begin).count();
    }

    printf("Total find_aabb: %lfms\n", total_find_aabb / 1000.0);
    printf("Total eval_construct: %lfms\n", total_eval_construct / 1000.0);
    printf("Total merge: %lfms\n", total_merge / 1000.0);
    printf("Total dist: %lfms\n", total_dist / 1000.0);
    printf("Total gather: %lfms\n", total_gather / 1000.0);
    return current_min_dist;
}
