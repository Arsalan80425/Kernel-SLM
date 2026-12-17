import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, sigmoid, and sum operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void linear_sigmoid_sum_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                          int input_size, int hidden_size, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* input_row = input + batch_idx * input_size;
    const float* weight_ptr = weight;
    const float* bias_ptr = bias;

    float sum = 0.0f;

    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        int col = i;
        int row = blockIdx.x;

        float val = input_row[col];
        val = val * weight_ptr[col * input_size + row] + bias_ptr[row];
        val = 1.0f / (1.0f + expf(-val));
        sum += val;
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[batch_idx] = sum;
    }
}

torch::Tensor linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, 1}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    linear_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input_size,
        hidden_size,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
linear_sigmoid_sum = load_inline(
    name='linear_sigmoid_sum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return linear_sigmoid_sum.linear_sigmoid_sum_cuda(x, self.linear.weight, self.linear.bias)