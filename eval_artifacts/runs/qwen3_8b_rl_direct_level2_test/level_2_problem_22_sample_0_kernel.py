import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* matmul_weights, const float* matmul_bias,
    float* output, int batch_size, int input_size, int hidden_size,
    float scale_factor, float clamp_min, float clamp_max
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    // Load weights and bias
    const float* weight = matmul_weights + batch_idx * input_size * hidden_size;
    const float* bias = matmul_bias + batch_idx * hidden_size;

    // Compute matmul
    float* row = output + batch_idx * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < input_size; ++j) {
            sum += weight[i * input_size + j] * input[j];
        }
        row[i] = sum + bias[i];
    }

    // Apply scale, add residual, clamp, logsumexp, and Mish
    float* row_ptr = output + batch_idx * hidden_size;
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        row_ptr[i] *= scale_factor;
        row_ptr[i] += row_ptr[i];  // x + x
        row_ptr[i] = fmaxf(clamp_min, fminf(row_ptr[i], clamp_max));
        max_val = fmaxf(max_val, row_ptr[i]);
    }
    __shared__ float s_max;
    if (threadIdx.x == 0) {
        s_max = max_val;
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        sum_exp += expf(row_ptr[i] - s_max);
    }
    __shared__ float s_sum_exp;
    if (threadIdx.x == 0) {
        s_sum_exp = sum_exp;
    }
    __syncthreads();

    float log_sum = s_max + logf(s_sum_exp);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        row_ptr[i] = log_sum;
    }

    // Compute Mish
    float* row_ptr2 = output + batch_idx * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float x = row_ptr2[i];
        float tanh_x = tanhf(x);
        row_ptr2[i] = x * tanhf(x) * (tanhf(2.0f * x) + 1.0f) / 2.0f;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias,
    float scale_factor, float clamp_min, float clamp_max
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = matmul_weights.size(1);

    auto output = torch::empty({batch_size, hidden_size}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, input_size, hidden_size,
        scale_factor, clamp_min, clamp_max
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias,
    float scale_factor, float clamp_min, float clamp_max
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.matmul.weight, self.matmul.bias,
            self.scale_factor, self.clamp_min, self.clamp_max
        )