import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Frobenius norm and division
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_norm_divide_kernel(const float* input, float* output, float norm_val, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] / norm_val;
    }
}

__global__ float get_norm_kernel(const float* input, int num_elements) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elements; i += blockDim.x * gridDim.x) {
        sum += input[i] * input[i];
    }
    __shared__ float shared_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shared_sum[lane] = (threadIdx.x < num_elements) ? sum : 0.0f;
    __syncthreads();

    if (wid == 0) {
        sum = (threadIdx.x < num_elements) ? shared_sum[lane] : 0.0f;
        for (int s = blockDim.x/32; s > 0; s >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
        if (lane == 0) {
            shared_sum[0] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            return shared_sum[0];
        }
    }
    return 0.0f;
}

torch::Tensor get_norm_cuda(torch::Tensor input) {
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    float* output = new float();
    get_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), num_elements);
    float norm = *output;
    delete output;
    return torch::Tensor(norm);
}

torch::Tensor fused_norm_divide_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    float norm_val = get_norm_cuda(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_norm_divide_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), norm_val, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_norm_divide_cuda(torch::Tensor input);
float get_norm_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_norm_divide_cuda', 'get_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_norm_divide_cuda(x)