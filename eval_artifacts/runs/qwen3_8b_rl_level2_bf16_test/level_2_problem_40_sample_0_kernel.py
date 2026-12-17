import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, scaling, and residual addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(
    const float* weight,
    const float* input,
    float* output,
    float scaling_factor,
    int M,
    int K,
    int batch_size
) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const float* input_row = input + batch_idx * K;
    float* output_row = output + batch_idx * M;

    float sum = 0.0f;

    for (int k = tid; k < K; k += stride) {
        sum += input_row[k] * weight[k * M + tid];
    }

    sum = __shfl_down_sync(0xffffffff, sum, 1, blockDim.x) * scaling_factor;
    sum += input_row[tid];

    output_row[tid] = sum;
}

torch::Tensor fused_matmul_scale_add_cuda(
    torch::Tensor weight,
    torch::Tensor input,
    float scaling_factor
) {
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.size(1) == input.size(1), "Incompatible dimensions");

    int batch_size = input.size(0);
    int M = weight.size(0);
    int K = weight.size(1);

    auto output = torch::empty({batch_size, M}, input.options());

    const int block_size = 256;
    fused_matmul_scale_add_kernel<<<batch_size, block_size>>>(
        weight.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scaling_factor,
        M,
        K,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor weight, torch::Tensor input, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            self.matmul.weight,
            x,
            self.scaling_factor
        )