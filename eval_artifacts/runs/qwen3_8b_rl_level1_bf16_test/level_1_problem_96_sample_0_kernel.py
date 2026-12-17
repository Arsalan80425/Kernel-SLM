import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused smooth L1 loss reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void smooth_l1_kernel(const float* predictions, const float* targets, float* output) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int num_elements = predictions->size();
    float sum = 0.0f;
    float sum_abs_diff = 0.0f;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        float diff = predictions[i] - targets[i];
        float loss;
        if (fabsf(diff) < 0.5f) {
            loss = 0.5f * diff * diff;
        } else {
            loss = fabsf(diff) - 0.25f;
        }
        sum += loss;
        sum_abs_diff += fabsf(diff);
    }

    sdata[tid] = sum;
    sdata[tid + blockDim.x] = sum_abs_diff;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *output = block_reduce_sum(sdata[0]) / num_elements;
    }
}

torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets) {
    TORCH_CHECK(predictions.size() == targets.size(), "Input and target tensors must be of the same size");
    auto output = torch::empty({}, predictions.options());
    const int num_elements = predictions.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    smooth_l1_kernel<<<grid_size, block_size, 2*block_size*sizeof(float)>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>()
    );
    return output;
}
"""

cpp_src = """
torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
smooth_l1_ext = load_inline(
    name='smooth_l1_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_ext.smooth_l1_cuda(predictions, targets)