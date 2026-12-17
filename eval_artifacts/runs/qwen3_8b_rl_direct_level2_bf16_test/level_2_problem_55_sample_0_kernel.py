import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for matmul, max pooling, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_matmul_maxpool_sum_scale_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* input, float* output,
    int batch_size, int in_features, int out_features,
    int kernel_size, float scale_factor
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_elements = out_features / blockDim.x;

    float max_val = -INFINITY;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        int out_idx = i * in_features;
        float val = input[batch_idx * in_features + out_idx];
        max_val = fmaxf(max_val, val);
    }

    __shared__ float shared_max;
    shared_max = max_val;
    __syncthreads();

    max_val = shared_max;

    float sum_val = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        int out_idx = i * in_features;
        sum_val += input[batch_idx * in_features + out_idx];
    }

    __shared__ float shared_sum;
    shared_sum = sum_val;
    __syncthreads();

    sum_val = shared_sum;

    float result = sum_val * scale_factor;

    int output_idx = batch_idx * out_features + tid;
    output[output_idx] = result;
}

torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    int kernel_size,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = matmul_weights.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_matmul_maxpool_sum_scale_kernel<<<grid_size, block_size>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        kernel_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    int kernel_size,
    float scale_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_maxpool_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_maxpool_sum_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.max_pool.kernel_size[0],
            self.scale_factor
        )