import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused softmax
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_softmax_kernel(const float* input, float* output, int num_rows, int num_cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    const float* row_input = input + row * num_cols;
    float* row_output = output + row * num_cols;

    // First pass: compute max and sum
    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int i = threadIdx.x; i < num_cols; i += blockDim.x) {
        float val = row_input[i];
        max_val = fmaxf(max_val, val);
        sum += expf(val - max_val);
    }

    __shared__ float shared_max;
    __shared__ float shared_sum;

    // Block-wide reduction for max
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
        }
    }
    if (threadIdx.x == 0) {
        shared_max = max_val;
    }
    __syncthreads();

    // Block-wide reduction for sum
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
    }
    if (threadIdx.x == 0) {
        shared_sum = sum;
    }
    __syncthreads();

    float total_sum = shared_sum;
    float max_val_block = shared_max;

    // Second pass: compute softmax
    for (int i = threadIdx.x; i < num_cols; i += blockDim.x) {
        float val = row_input[i];
        float exp_val = expf(val - max_val_block);
        row_output[i] = exp_val / total_sum;
    }
}

torch::Tensor fused_softmax_cuda(torch::Tensor input) {
    int num_rows = input.size(0);
    int num_cols = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    int grid_size = (num_rows + block_size - 1) / block_size;

    fused_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_rows,
        num_cols
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_softmax = load_inline(
    name='fused_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_softmax.fused_softmax_cuda(x)