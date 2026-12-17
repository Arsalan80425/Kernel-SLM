import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_normalize_kernel(const float* input, float* output, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum_sq += input[row * cols + i] * input[row * cols + i];
    }

    __shared__ float shared_sum_sq[256];
    shared_sum_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum_sq[threadIdx.x] += shared_sum_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_sum_sq[0] = sqrtf(shared_sum_sq[0]);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        output[row * cols + i] = input[row * cols + i] / shared_sum_sq[0];
    }
}

torch::Tensor l2_normalize_cuda(torch::Tensor input) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    int rows = input.size(0);
    int cols = input.size(1);
    auto output = torch::empty_like(input);
    const int block_size = 256;
    l2_normalize_kernel<<<rows, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        rows,
        cols
    );
    return output;
}
"""

cpp_src = """
torch::Tensor l2_normalize_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l2_normalize = load_inline(
    name='l2_normalize',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_normalize_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2_normalize.l2_normalize_cuda(x)