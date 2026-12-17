import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication, division, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_gemm_sum_kernel(const float* input, const float* weight, float scaling_factor, float* output, int batch_size, int input_size) {
    extern __shared__ float sdata[];
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x / 32;
    int elements_per_warp = (input_size + num_warps - 1) / num_warps;

    // Load elements into shared memory
    for (int i = tid; i < elements_per_warp; i += num_warps) {
        int global_idx = batch_idx * input_size + i * batch_size;
        sdata[i * num_warps + tid] = input[global_idx];
    }
    __syncthreads();

    // Warp-level sum
    for (int stride = 16; stride > 0; stride /= 2) {
        if (tid % stride == 0) {
            sdata[tid * num_warps + tid + stride] += sdata[tid * num_warps + tid];
        }
    }
    __syncthreads();

    // Block-wide sum
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < num_warps; i++) {
            total += sdata[i * num_warps + 0];
        }
        output[batch_idx] = total / 2.0f * scaling_factor;
    }
}

torch::Tensor fused_gemm_sum_cuda(torch::Tensor input, torch::Tensor weight, float scaling_factor) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    dim3 grid(batch_size);
    size_t shared_mem = (block_size / 32) * block_size * sizeof(float);
    fused_gemm_sum_kernel<<<grid, block_size, shared_mem>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        batch_size,
        input_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sum_cuda(torch::Tensor input, torch::Tensor weight, float scaling_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sum_cuda(x, self.weight, self.scaling_factor)