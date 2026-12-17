import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused max reduction
source = """
#include <torch/extension.h>

__global__ void max_reduce_kernel(const float* input, float* output, int dim, int input_size, int output_size) {
    int batch = blockIdx.x;
    int tid = threadIdx.x;

    int64_t start_idx = batch * input_size;
    int64_t end_idx = start_idx + input_size;

    float max_val = -INFINITY;

    for (int64_t i = tid; i < end_idx; i += blockDim.x) {
        int64_t idx = i - start_idx;
        int64_t batch_idx = idx / input_size;
        int64_t remaining = idx % input_size;
        int64_t d1_idx = remaining / dim2;
        int64_t d2_idx = remaining % dim2;

        if (d1_idx == dim1) {
            max_val = fmaxf(max_val, input[i]);
        }
    }

    max_val = warp_reduce_max(max_val);
    if (tid == 0) {
        output[batch * output_size + d2_idx] = max_val;
    }
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

torch::Tensor max_reduce_cuda(torch::Tensor input, int dim) {
    int64_t input_size = input.numel();
    int64_t batch_size = input.size(dim);
    int64_t output_size = input_size / batch_size;

    torch::Tensor output = torch::empty({batch_size, output_size}, input.options());

    int dim1 = input.size(dim);
    int dim2 = input.size(dim + 1);

    const int block_size = 256;
    const int grid_size = batch_size;

    max_reduce_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        input_size,
        output_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduce_extension = load_inline(
    name='max_reduce_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduce_extension.max_reduce_cuda(x, self.dim)