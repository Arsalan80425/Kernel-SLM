import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused LogSoftmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void log_softmax_kernel(const float* input, float* output, int dim, int64_t size, int64_t stride_dim, int64_t stride_rest) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float max_val = -INFINITY;
    int64_t offset = idx / stride_dim;
    int64_t remainder = idx % stride_dim;

    // Compute max along the dimension
    for (int i = remainder; i < stride_dim; i += blockDim.x) {
        int64_t pos = offset * stride_dim + i;
        max_val = fmaxf(max_val, input[pos]);
    }

    // Compute sum of exp(x - max)
    float sum_exp = 0.0f;
    for (int i = remainder; i < stride_dim; i += blockDim.x) {
        int64_t pos = offset * stride_dim + i;
        sum_exp += expf(input[pos] - max_val);
    }

    // Apply LogSoftmax
    for (int i = remainder; i < stride_dim; i += blockDim.x) {
        int64_t pos = offset * stride_dim + i;
        output[pos] = input[pos] - max_val - logf(sum_exp);
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int64_t stride_dim = input.strides()[dim];
    int64_t stride_rest = input.strides()[dim] * input.size(dim);

    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;

    log_softmax_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        size,
        stride_dim,
        stride_rest
    );

    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_op = load_inline(
    name='fused_op',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['log_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_op.log_softmax_cuda(x, self.dim)