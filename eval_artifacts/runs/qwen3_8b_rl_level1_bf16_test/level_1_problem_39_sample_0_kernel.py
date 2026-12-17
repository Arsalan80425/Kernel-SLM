import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_norm_kernel(const float* input, float* output, int dim, int batch_size) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    float sum = 0.0f;
    int tid = threadIdx.x;

    // Load first 256 elements
    for (int i = tid; i < 256; i += blockDim.x) {
        int idx = row * dim + i;
        float val = input[idx];
        sum += val * val;
    }

    __syncthreads();

    // Warp reduction for sum
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (tid == 0) {
        float norm = sqrtf(sum);
        output[row * dim] = norm;
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = batch_size;
    l2_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, batch_size);
    return output;
}
"""

cpp_src = """
torch::Tensor l2_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l2_norm_extension = load_inline(
    name='l2_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / l2_norm_extension.l2_norm_cuda(x)