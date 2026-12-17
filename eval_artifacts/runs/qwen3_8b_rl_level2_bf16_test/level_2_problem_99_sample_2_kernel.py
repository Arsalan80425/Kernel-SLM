import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused GELU and Softmax
source = """
#include <torch/extension.h>

__global__ void gelu_kernel(float *input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        input[idx] = x * cdf;
    }
}

__global__ void softmax_kernel(float *input, int num_rows, int num_cols) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int col = threadIdx.x;
    if (row >= num_rows) return;

    // Load input values into shared memory
    for (int i = 0; i < num_cols; ++i) {
        smem[i] = input[row * num_cols + i];
    }
    __syncthreads();

    // Compute max and sum
    float max_val = -INFINITY;
    for (int i = 0; i < num_cols; ++i) {
        max_val = fmaxf(max_val, smem[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < num_cols; ++i) {
        sum += expf(smem[i] - max_val);
    }

    // Write back softmax values
    for (int i = 0; i < num_cols; ++i) {
        input[row * num_cols + i] = expf(smem[i] - max_val) / sum;
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), size);
    return input;
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int num_rows = input.size(0);
    int num_cols = input.size(1);
    int block_size = num_cols;
    int grid_size = num_rows;
    softmax_kernel<<<grid_size, block_size, num_cols * sizeof(float)>>>(input.data_ptr<float>(), num_rows, num_cols);
    return input;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda', 'softmax_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        x = fused_ops.gelu_cuda(x)
        x = fused_ops.softmax_cuda(x)
        return x