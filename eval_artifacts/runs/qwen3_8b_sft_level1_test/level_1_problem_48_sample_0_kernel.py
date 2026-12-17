import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_reduction_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < total_elements; i += stride) {
        sum += input[i];
    }

    // Block-level reduction
    __shared__ float shared[256];
    int lane = threadIdx.x % 256;
    int wid = threadIdx.x / 256;

    sum += __shfl_down_sync(0xffffffff, sum, 128);
    sum += __shfl_down_sync(0xffffffff, sum, 64);
    sum += __shfl_down_sync(0xffffffff, sum, 32);
    sum += __shfl_down_sync(0xffffffff, sum, 16);
    sum += __shfl_down_sync(0xffffffff, sum, 8);
    sum += __shfl_down_sync(0xffffffff, sum, 4);
    sum += __shfl_down_sync(0xffffffff, sum, 2);
    sum += __shfl_down_sync(0xffffffff, sum, 1);

    if (wid == 0) {
        shared[lane] = sum;
        __syncthreads();

        if (lane == 0) {
            sum = (threadIdx.x < blockDim.x / 256) ? shared[lane] : 0.0f;
            sum += __shfl_down_sync(0xffffffff, sum, 128);
            sum += __shfl_down_sync(0xffffffff, sum, 64);
            sum += __shfl_down_sync(0xffffffff, sum, 32);
            sum += __shfl_down_sync(0xffffffff, sum, 16);
            sum += __shfl_down_sync(0xffffffff, sum, 8);
            sum += __shfl_down_sync(0xffffffff, sum, 4);
            sum += __shfl_down_sync(0xffffffff, sum, 2);
            sum += __shfl_down_sync(0xffffffff, sum, 1);

            if (threadIdx.x == 0) {
                output[blockIdx.x] = sum / dim_size;
            }
        }
    }
}

torch::Tensor mean_reduction_cuda(torch::Tensor input, int dim) {
    int dim_size = input.size(dim);
    int total_elements = input.numel() / dim_size;
    int num_blocks = (total_elements + 255) / 256;

    torch::Tensor output = torch::empty(num_blocks, input.options());
    int block_size = 256;
    mean_reduction_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size, total_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor mean_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_mean = load_inline(
    name='fused_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_mean.mean_reduction_cuda(x, self.dim)