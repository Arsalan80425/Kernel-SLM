import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GEMM, max, mean subtraction, and GELU
source = """
#include <torch/extension.h>

__global__ void fused_max_mean_sub_gelu_kernel(const float* input, float* output, int batch_size, int in_features, int max_dim, int out_features) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    // Compute max along max_dim
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        max_val = fmaxf(max_val, input[row * in_features + i]);
    }
    __shared__ float s_max;
    s_max = max_val;
    __syncthreads();

    // Compute sum for mean
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        sum += input[row * in_features + i];
    }
    __shared__ float s_sum;
    s_sum = sum;
    __syncthreads();

    // Compute mean
    float mean = s_sum / in_features;

    // Apply max, subtract mean, and GELU
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        float val = input[row * in_features + i];
        val = fmaxf(val, s_max);
        val -= mean;
        float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        output[row * out_features + i] = gelu;
    }
}

torch::Tensor fused_max_mean_sub_gelu_cuda(torch::Tensor input, int max_dim) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = input.size(1); // Assuming output is same as input after GEMM

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = batch_size;

    fused_max_mean_sub_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        max_dim,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_max_mean_sub_gelu_cuda(torch::Tensor input, int max_dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_max_mean_sub_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.max_dim = max_dim

    def forward(self, x):
        x = self.gemm(x)
        return fused_ops.fused_max_mean_sub_gelu_cuda(x, self.max_dim)