import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void fused_mean_kernel(const float* input, float* output, int num_elements, int dim_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    float sum = 0.0f;
    for (int i = tid; i < dim_size; i += blockDim.x * gridDim.x) {
        sum += input[tid * dim_size + i];
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[tid] = shared_sum[0] / dim_size;
    }
}

torch::Tensor fused_mean_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes().vec();
    int64_t num_elements = input.numel() / sizes[dim];
    int64_t dim_size = sizes[dim];

    auto output = torch::empty({num_elements}, input.options());
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        dim_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_mean = load_inline(
    name='fused_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_mean.fused_mean_cuda(x, self.dim)