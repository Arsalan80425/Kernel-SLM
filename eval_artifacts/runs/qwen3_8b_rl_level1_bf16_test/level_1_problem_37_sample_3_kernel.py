import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Frobenius norm normalization
source = """
#include <torch/extension.h>

__global__ void frobenius_norm_kernel(const float* input, float* output, int num_elements) {
    extern __shared__ float sdata[];
    float sum = 0.0f;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        sum += val * val;
    }

    sdata[threadIdx.x] = sum;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        sdata[0] /= blockDim.x;
    }
    __syncthreads();

    float block_sum = sdata[0];

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&block_sum, block_sum);
    }

    __syncthreads();

    if (idx < num_elements) {
        output[idx] = input[idx] / block_sum;
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    frobenius_norm_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm = load_inline(
    name='frobenius_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm.frobenius_norm_cuda(x)