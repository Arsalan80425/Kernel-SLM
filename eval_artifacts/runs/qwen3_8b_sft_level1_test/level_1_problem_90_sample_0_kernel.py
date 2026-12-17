import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused cumulative product
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int64_t stride_dim, int64_t size_dim, int64_t total_elements) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int num_warps = blockDim.x / WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    // Calculate the base index for the row
    int64_t row_idx = blockIdx.x;
    int64_t base_idx = row_idx * stride_dim;

    // Load elements into shared memory
    for (int i = 0; i < WARP_SIZE; ++i) {
        int64_t idx = base_idx + (tid + i * num_warps) * size_dim;
        if (idx < total_elements) {
            shared[i] = input[idx];
        } else {
            shared[i] = 1.0f;
        }
    }
    __syncthreads();

    // Warp-level cumulative product
    for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
        float val = __shfl_down_sync(0xffffffff, shared[lane_id + offset], offset);
        if (lane_id + offset < WARP_SIZE) {
            shared[lane_id] *= val;
        }
    }
    __syncthreads();

    // Write results to output
    for (int i = 0; i < WARP_SIZE; ++i) {
        int64_t idx = base_idx + (warp_id + i) * size_dim;
        if (idx < total_elements) {
            output[idx] = shared[i];
        }
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int64_t dim) {
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Invalid dim");
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");

    auto output = torch::empty_like(input);
    int64_t size_dim = input.size(dim);
    int64_t total_elements = input.numel();

    dim3 grid(input.numel() / size_dim);
    dim3 block(WARP_SIZE);

    cumprod_kernel<<<grid, block, WARP_SIZE * sizeof(float)>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.stride(dim),
        size_dim,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int64_t dim);
"""

# Load the CUDA extension
cumprod_extension = load_inline(
    name='cumprod_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumprod_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumprod_extension.cumprod_cuda(x, self.dim)