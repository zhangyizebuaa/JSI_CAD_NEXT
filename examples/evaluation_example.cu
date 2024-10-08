#include <iostream>
#include <chrono>

#include "jsi_cad.hpp"
#include "nurbs_data.hpp"

__global__ void warmup_kernel(int *ptr, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        ptr[idx] += 1;
    }
}

int main() {
    auto& nurbs_obj1 = dist_case1_obj1;

    int nuv = 1024;
    float ustep = (nurbs_obj1.get_uend() - nurbs_obj1.get_ubegin()) / nuv;
    float vstep = (nurbs_obj1.get_vend() - nurbs_obj1.get_vbegin()) / nuv;

    float *pResult;
    cudaHostAlloc(&pResult, ONE_UV_SIZE * nuv * nuv * sizeof(float), cudaHostAllocDefault);
    
    evalWithCuda(nurbs_obj1.ivec, nurbs_obj1.data, nurbs_obj1.ndata, ustep, vstep, nurbs_obj1.get_ubegin(), nurbs_obj1.get_vbegin(), nuv, pResult);

    cudaFree(pResult);

    printf("RUN Done\n");
    return 0;
}