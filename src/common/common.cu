#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <cstdio>

#include <cuda.h>

#include "jsi_cad.hpp"
#include "common.cuh"

// global utils

void *workspace = nullptr;  
size_t workspace_size = 4LL * 1024 * 1024 * 1024;
std::atomic<size_t> workspace_offset(0);  // 主机端原子变量

int current_stream_id = 0;
cudaStream_t cuda_streams[num_cuda_streams];

void* allocate_from_workspace(size_t size) {
    if (size % 256 != 0) {
        size += 256 - size % 256;
    }
    size_t current_offset = workspace_offset.fetch_add(size);  // 原子加操作
    if (current_offset + size > workspace_size) {
        printf("Error: Out of workspace memory!\n");
        return nullptr;
    }
    return (char*)workspace + current_offset;
}

void init_cad() {
    checkError(cudaMalloc(&workspace, workspace_size), "alloc workspace");
    for (int i = 0; i < num_cuda_streams; i++) {
        cudaStreamCreate(&cuda_streams[i]);
    }
    workspace_offset.store(0);
}

void deinit_cad() {
    checkError(cudaFree(workspace), "free workspace");
    for (int i = 0; i < num_cuda_streams; i++) {
        cudaStreamDestroy(cuda_streams[i]);
    }
    workspace_offset.store(0);
}

// prefix sum utils

#define max(a,b) \
   ({ __typeof__ (a) _a = (a); \
       __typeof__ (b) _b = (b); \
     _a > _b ? _a : _b; })

#define min(a,b) \
   ({ __typeof__ (a) _a = (a); \
       __typeof__ (b) _b = (b); \
     _a > _b ? _b : _a; })

__device__ void ScanWarp(int32_t* shm_data) {
    int32_t lane = threadIdx.x & 31;
    volatile int32_t* vshm_data = shm_data;
    if (lane >= 1) {
      vshm_data[0] += vshm_data[-1];
    }
    __syncwarp();
    if (lane >= 2) {
      vshm_data[0] += vshm_data[-2];
    }
    __syncwarp();
    if (lane >= 4) {
      vshm_data[0] += vshm_data[-4];
    }
    __syncwarp();
    if (lane >= 8) {
      vshm_data[0] += vshm_data[-8];
    }
    __syncwarp();
    if (lane >= 16) {
      vshm_data[0] += vshm_data[-16];
    }
    __syncwarp();
}

__device__ void ScanBlock(int32_t* shm_data) {
  int32_t warp_id = threadIdx.x >> 5;
  int32_t lane = threadIdx.x & 31;       // 31 = 00011111
  extern __shared__ int32_t warp_sum[];  // warp_sum[32]
  // scan each warp
  ScanWarp(shm_data);
  __syncthreads();
  // write sum of each warp to warp_sum
  if (lane == 31) {
    warp_sum[warp_id] = *shm_data;
  }
  __syncthreads();
  // use a single warp to scan warp_sum
  if (warp_id == 0) {
    ScanWarp(warp_sum + lane);
  }
  __syncthreads();
  // add base
  if (warp_id > 0) {
    *shm_data += warp_sum[warp_id - 1];
  }
  __syncthreads();
}

__global__ void ScanAndWritePartSumKernel(const int32_t* input, int32_t* part, int32_t* output, size_t size, size_t part_num) {    

    extern __shared__ int32_t shm[];
  for (size_t part_i = blockIdx.x; part_i < part_num; part_i += gridDim.x) {
    // store this part input to shm
    size_t index = part_i * blockDim.x + threadIdx.x;
    shm[32 + threadIdx.x] = index < size ? input[index] : 0;
    __syncthreads();
    // scan on shared memory
    ScanBlock(shm + 32 + threadIdx.x);
    __syncthreads();
    // write result
    if (index < size) {
      output[index] = shm[32 + threadIdx.x];
    }
    if (threadIdx.x == blockDim.x - 1) {
      part[part_i] = shm[32 + threadIdx.x];
    }
  }
}
__global__ void ScanPartSumKernel(int32_t* part, size_t part_num) {
  int32_t acc = 0;
  for (size_t i = 0; i < part_num; ++i) {
    acc += part[i];
    part[i] = acc;
  }
}
__global__ void AddBaseSumKernel(int32_t* part, int32_t* output, size_t n,
                                 size_t part_num) {
  for (size_t part_i = blockIdx.x; part_i < part_num; part_i += gridDim.x) {
    if (part_i == 0) {
      continue;
    }
    int32_t index = part_i * blockDim.x + threadIdx.x;
    if (index < n) {
      output[index] += part[part_i - 1];
    }
  }
}

int PrefixSumAdd(const int32_t* d_input, int32_t* d_output, size_t size) {
  size_t part_size = 1024;  // tuned
  size_t part_num = (size + part_size - 1) / part_size;
  size_t block_num = min(part_num, 128);
  // use buffer[0:part_num] to save the metric of part
  int32_t* d_buffer;
  // cudaMalloc((void**)&d_buffer, sizeof(int32_t) * part_num);
  d_buffer = (int32_t *)allocate_from_workspace(sizeof(int32_t) * part_num);
  // after following step, part[i] = part_sum[i]
  size_t shm_size = (32 + part_size) * sizeof(int32_t);

  ScanAndWritePartSumKernel<<<block_num, part_size, shm_size>>>(d_input, d_buffer, d_output, size, part_num);
  // after following step, part[i] = part_sum[0] + part_sum[1] + ... part_sum[i]
  ScanPartSumKernel<<<1, 1>>>(d_buffer, part_num);
  // make final result
  AddBaseSumKernel<<<block_num, part_size>>>(d_buffer, d_output, size, part_num);
  int total_num = -1;
  cudaMemcpy(&total_num, d_buffer + part_num - 1, sizeof(int32_t), cudaMemcpyDeviceToHost);
  // cudaFree(d_buffer);
  return total_num;
}

#undef max
#undef min

// compute for K

#define MAX(a,b) \
   ({ __typeof__ (a) _a = (a); \
       __typeof__ (b) _b = (b); \
     _a > _b ? _a : _b; })

#define MIN(a,b) \
   ({ __typeof__ (a) _a = (a); \
       __typeof__ (b) _b = (b); \
     _a > _b ? _b : _a; })

#define BLOCKDIM 16

__global__ void get_SecondDeriv(float *evalresults, //(x,y,z)
                                                    //(dxu,dyu,dzu)(dxv,dyv,dzv)
                                                    //(dxuu,dyuu,duu)(dxuv,dyuv,dzuv)(dxvv, dyvv, dzvv)
                float *second_deriv, int n)//max(dxuu,dyuu,duu)
                                    //max(dxuv,dyuv,dzuv)
                                    //max(dxvv, dyvv, dzvv)
{
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int idy = threadIdx.y + blockDim.y * blockIdx.y;

    if(idx < n && idy < n) {

        int offset = idx + idy * n;

        second_deriv[offset * 3    ] = MAX(fabs(evalresults[offset * 18 + 9]), MAX(fabs(evalresults[offset * 18 + 10]), fabs(evalresults[offset * 18 + 11])));
        second_deriv[offset * 3 + 1] = MAX(fabs(evalresults[offset * 18 + 12]), MAX(fabs(evalresults[offset * 18 + 13]), fabs(evalresults[offset * 18 + 14])));
        second_deriv[offset * 3 + 2] = MAX(fabs(evalresults[offset * 18 + 15]), MAX(fabs(evalresults[offset * 18 + 16]), fabs(evalresults[offset * 18 + 17])));
    }
}

__global__ void
reduce_Max(float *in, 
        float *out,  //max(m1)|max(m2)|max(m3) in each block
        int n,
        int m)
{
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int idy = threadIdx.y + blockDim.y * blockIdx.y;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int offset = idx + idy * m;

    int blocksize = blockDim.x * blockDim.y;

    __shared__ float sdata[BLOCKDIM * BLOCKDIM * 3];

    if(idx < m && idy < n) {
        sdata[tid * 3] = in[offset * 3];
        sdata[tid * 3 + 1] = in[offset * 3 + 1];
        sdata[tid * 3 + 2] = in[offset * 3 + 2];
    }
    else{
        sdata[tid * 3] = FLT_MIN;
        sdata[tid * 3 + 1] = FLT_MIN;
        sdata[tid * 3 + 2] = FLT_MIN;
    }
    __syncthreads();

    //reduce max
    for(int s = blocksize / 2; s > 0; s /= 2){
        if(tid + s < blocksize && tid + s < n){
            sdata[tid * 3    ] = MAX(sdata[tid * 3    ], sdata[(tid + s) * 3    ]);
            sdata[tid * 3 + 1] = MAX(sdata[tid * 3 + 1], sdata[(tid + s) * 3 + 1]);
            sdata[tid * 3 + 2] = MAX(sdata[tid * 3 + 2], sdata[(tid + s) * 3 + 2]);
        }
        __syncthreads();
    }
    
    if(tid == 0){
        int blockid = blockIdx.y * gridDim.x + blockIdx.x;
        out[blockid * 3] = sdata[0];
        out[blockid * 3 + 1] = sdata[1];
        out[blockid * 3 + 2] = sdata[2];
    }
}

__global__ void
reduce_M_K(float *in, 
        float *k,
        int n,
        int m)
{
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int idy = threadIdx.y + blockDim.y * blockIdx.y;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int offset = idx + idy * m;

    int blocksize = blockDim.x * blockDim.y;

    __shared__ float sdata[BLOCKDIM * BLOCKDIM * 3];

    if(idx < m && idy < n) {
        sdata[tid * 3] = in[offset * 3];
        sdata[tid * 3 + 1] = in[offset * 3 + 1];
        sdata[tid * 3 + 2] = in[offset * 3 + 2];
    }
    else{
        sdata[tid * 3] = FLT_MIN;
        sdata[tid * 3 + 1] = FLT_MIN;
        sdata[tid * 3 + 2] = FLT_MIN;
    }
    __syncthreads();

    //reduce max
    for(int s = blocksize / 2; s > 0; s /= 2){
        if(tid + s < blocksize && tid + s < n){
            sdata[tid * 3    ] = MAX(sdata[tid * 3    ], sdata[(tid + s) * 3    ]);
            sdata[tid * 3 + 1] = MAX(sdata[tid * 3 + 1], sdata[(tid + s) * 3 + 1]);
            sdata[tid * 3 + 2] = MAX(sdata[tid * 3 + 2], sdata[(tid + s) * 3 + 2]);
        }
        __syncthreads();
    }
    
    if(tid == 0){
        // int blockid = blockIdx.y * gridDim.x + blockIdx.x;
        // out[blockid * 3] = sdata[0];
        // out[blockid * 3 + 1] = sdata[1];
        // out[blockid * 3 + 2] = sdata[2];
        n -= 1;
        m -= 1;
        if(n > 0 && m > 0){
            *k = (sdata[0] / (n * n) + 2 * sdata[1] / (n * m) + sdata[2] / (m * m)) / 8;
        }
        else{
            *k = 0.0;
        }
    }
}


void compute_K(float *d_evalresults, //evaluation results
                float *d_deriv,    //max(dxuu,dyuu,duu)
                                    //max(dxuv,dyuv,dzuv)
                                    //max(dxvv, dyvv, dzvv)
                float *d_k, int n) 
{
    //get second deriv max
    dim3 dimB(BLOCKDIM, BLOCKDIM);
        dim3 dimG((n + dimB.x - 1) / dimB.x, (n + dimB.y - 1) / dimB.y);
    get_SecondDeriv<<<dimG, dimB>>>(d_evalresults, d_deriv, n);

    //reduce max
    float *d_in = d_deriv;
    // int n = DIM, m = DIM;
    while(n > BLOCKDIM){
        dim3 dimBlock(BLOCKDIM, BLOCKDIM);
        dim3 dimGrid((n + BLOCKDIM - 1) / BLOCKDIM, (n + BLOCKDIM - 1) / BLOCKDIM);
        float *d_tmp;
        checkError(cudaMalloc((void**)&d_tmp, 3 * n * n * sizeof(float)), "d_tmp malloc failed");

        // printf("%d, %d\n", n, m);
        reduce_Max<<<dimGrid, dimBlock>>>(d_in, d_tmp, n, n);
        
        d_in = d_tmp;

        //下一轮的数据大小为这一轮的block数量
        n = (n + BLOCKDIM - 1) / BLOCKDIM;
    }
    dim3 dimBlock(BLOCKDIM, BLOCKDIM);
    dim3 dimGrid((n + BLOCKDIM - 1) / BLOCKDIM, (n + BLOCKDIM - 1) / BLOCKDIM);
    reduce_M_K<<<dimGrid, dimBlock>>>(d_in, d_k, n, n);
}

#undef MIN
#undef MAX
#undef BLOCKDIM
