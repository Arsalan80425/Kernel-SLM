import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused cumsum CUDA kernel
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Compute inclusive prefix sum using warp shuffle and block reduction
    float val = input[idx];
    int warp_id = idx / 32;
    int lane_id = idx % 32;

    // Warp-level inclusive scan
    for (int offset = 16; offset > 0; offset /= 2) {
        float temp = __shfl_down_sync(0xffffffff, val, offset);
        val += temp;
    }

    // Block-level inclusive scan
    __shared__ float shm[32];
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane_id < blockDim.x/32) ? shm[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            float temp = __shfl_down_sync(0xffffffff, val, offset);
            val += temp;
        }
    }

    output[idx] = val;
}

torch::Tensor cumsum_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    cumsum_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), total_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input);
"""

# Load the CUDA extension
cumsum_extension = load_inline(
    name='cumsum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumsum_extension.cumsum_cuda(x)