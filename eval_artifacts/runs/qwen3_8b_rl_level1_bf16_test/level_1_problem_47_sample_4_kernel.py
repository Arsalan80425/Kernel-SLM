import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for sum reduction
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, int64_t input_stride_dim, int64_t input_stride_rest, int64_t input_size, int64_t output_stride) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_elements = input_size / input_stride_dim;
    
    if (idx >= total_elements) return;

    // Calculate input indices
    int64_t i = idx;
    int64_t input_start = i * input_stride_dim;
    int64_t input_end = input_start + input_stride_dim;

    float sum = 0.0f;
    for (int64_t j = input_start; j < input_end; ++j) {
        sum += input[j * input_stride_rest];
    }

    // Block reduction
    __shared__ float shared[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    sum = (threadIdx.x < 256) ? sum : 0.0f;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, s);
    }

    if (wid == 0) {
        shared[lane] = sum;
    }
    __syncthreads();

    sum = (threadIdx.x < 32) ? shared[lane] : 0.0f;
    __syncthreads();

    if (threadIdx.x == 0) {
        output[idx * output_stride] = sum;
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int64_t dim) {
    auto sizes = input.sizes().vec();
    auto strides = input.strides().vec();
    
    int64_t input_stride_dim = strides[dim];
    int64_t input_stride_rest = strides[0];
    for (int64_t i = 1; i < dim; ++i) input_stride_rest *= sizes[i];
    for (int64_t i = dim + 1; i < input.dim(); ++i) input_stride_rest *= sizes[i];

    auto output = torch::empty({sizes[0], 1, sizes[2]}, input.options());
    int64_t output_stride = output.stride(0) * sizes[0] * sizes[2];
    
    int64_t total_elements = sizes[0] * sizes[2];
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    sum_reduce_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_stride_dim,
        input_stride_rest,
        input.numel() / input_stride_dim,
        output_stride
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int64_t dim);
"""

# Load the CUDA extension
sum_reduce_extension = load_inline(
    name='sum_reduce_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduce_extension.sum_reduce_cuda(x, self.dim)