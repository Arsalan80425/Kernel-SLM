import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused argmin operation
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float* input, float* output, int64_t* index_output, int64_t batch_size, int64_t dim_size, int64_t stride_dim, int64_t stride_rest) {
    int64_t batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int64_t current_min_val = INFINITY;
    int64_t current_min_idx = 0;

    for (int64_t i = threadIdx.x; i < dim_size; i += blockDim.x) {
        int64_t input_idx = batch_idx * stride_dim + i * stride_rest;
        float val = input[input_idx];
        if (val < current_min_val) {
            current_min_val = val;
            current_min_idx = i;
        }
    }

    __shared__ float shared_min_val;
    __shared__ int64_t shared_min_idx;

    if (threadIdx.x == 0) {
        shared_min_val = current_min_val;
        shared_min_idx = current_min_idx;
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        float other_min_val = __shfl_down_sync(0xffffffff, shared_min_val, stride);
        int64_t other_min_idx = __shfl_down_sync(0xffffffff, shared_min_idx, stride);

        if (other_min_val < shared_min_val) {
            shared_min_val = other_min_val;
            shared_min_idx = other_min_idx;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[batch_idx] = shared_min_val;
        index_output[batch_idx] = shared_min_idx;
    }
}

torch::Tensor argmin_cuda(torch::Tensor input, int64_t dim) {
    int64_t batch_size = input.size(dim);
    int64_t dim_size = input.size(dim);
    int64_t stride_dim = input.stride(dim);
    int64_t stride_rest = input.stride(dim) * dim_size;

    auto output = torch::full({batch_size}, INFINITY, input.options());
    auto index_output = torch::empty({batch_size}, input.options().dtype(torch::kInt64));

    int64_t block_size = 256;
    int64_t grid_size = batch_size;

    argmin_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        index_output.data_ptr<int64_t>(),
        batch_size,
        dim_size,
        stride_dim,
        stride_rest
    );

    return index_output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int64_t dim);
"""

# Load the custom CUDA extension
argmin_extension = load_inline(
    name='argmin_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_extension.argmin_cuda(x, self.dim)