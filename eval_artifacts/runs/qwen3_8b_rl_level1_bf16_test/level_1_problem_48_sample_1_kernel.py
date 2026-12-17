import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float* input, float* output, int D, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float sum = 0.0f;
    for (int i = idx * D; i < idx * D + D; ++i) {
        sum += input[i];
    }

    __shared__ float shared_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shared_sum[lane] = (threadIdx.x < D) ? sum : 0.0f;
    __syncthreads();

    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (lane == 0) {
        shared_sum[wid] = sum;
    }
    __syncthreads();

    if (wid == 0) {
        sum += __shfl_down_sync(0xffffffff, sum, 16);
        sum += __shfl_down_sync(0xffffffff, sum, 8);
        sum += __shfl_down_sync(0xffffffff, sum, 4);
        sum += __shfl_down_sync(0xffffffff, sum, 2);
        sum += __shfl_down_sync(0xffffffff, sum, 1);
    }

    if (threadIdx.x == 0) {
        output[idx] = sum / D;
    }
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes().vec();
    sizes.erase(sizes.begin() + dim);
    auto strides = input.strides().vec();
    strides.erase(strides.begin() + dim);

    int num_elements = input.numel() / input.size(dim);
    torch::Tensor output = torch::empty(sizes, input.options());

    int D = input.size(dim);
    int block_size = 256;
    int grid_size = num_elements;

    mean_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), D, num_elements);

    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
mean_extension = load_inline(
    name='mean_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mean_extension.mean_cuda(x, self.dim)