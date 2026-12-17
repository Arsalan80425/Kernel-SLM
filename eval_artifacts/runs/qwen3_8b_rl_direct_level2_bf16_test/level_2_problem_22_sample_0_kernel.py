import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_ops_kernel(
    const float* matmul_weights, const float* matmul_bias,
    const float* x, float* output,
    int batch_size, int input_size, int hidden_size,
    float scale_factor, float clamp_min, float clamp_max
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_elements = hidden_size;

    // Load weights and bias
    float* weights = matmul_weights + batch_idx * input_size * hidden_size;
    float* bias = matmul_bias + batch_idx * hidden_size;

    // Compute matmul
    float val = 0.0f;
    for (int i = tid; i < input_size; i += blockDim.x) {
        val += x[batch_idx * input_size + i] * weights[i * hidden_size + tid];
    }
    val += bias[tid];

    // Apply scale, residual, clamp, logsumexp, and Mish
    val *= scale_factor;
    val += val;
    val = fmaxf(clamp_min, fminf(val, clamp_max));
    float log_sum = logf(sum_exp(val, num_elements));
    float mish = val * tanhf(log_sum + 0.5f * (log_sum - logf(1.0f + expf(log_sum))));
    output[batch_idx * hidden_size + tid] = log_sum * mish;
}

__global__ void sum_exp_kernel(float* output, const float* input, int num_elements) {
    int tid = threadIdx.x;
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float max_val = -INFINITY;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        max_val = fmaxf(max_val, input[batch_idx * num_elements + i]);
    }
    __shared__ float shared_max;
    shared_max = max_val;
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        sum += expf(input[batch_idx * num_elements + i] - shared_max);
    }
    __shared__ float shared_sum;
    shared_sum = sum;
    __syncthreads();

    output[batch_idx] = logf(shared_sum) + shared_max;
}

torch::Tensor matmul_cuda(torch::Tensor x, torch::Tensor weights, torch::Tensor bias) {
    int batch_size = x.size(0);
    int input_size = x.size(1);
    int hidden_size = weights.size(0);

    auto output = torch::empty({batch_size, hidden_size}, x.options());
    const float* matmul_weights = weights.data_ptr<float>();
    const float* matmul_bias = bias.data_ptr<float>();

    int block_size = 256;
    int grid_size = batch_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        matmul_weights, matmul_bias,
        x.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, input_size, hidden_size,
        scale_factor, clamp_min, clamp_max
    );

    return output;
}

torch::Tensor sum_exp_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int num_elements = input.size(1);

    auto output = torch::empty({batch_size}, input.options());
    const float* input_ptr = input.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    int block_size = 256;
    int grid_size = batch_size;

    sum_exp_kernel<<<grid_size, block_size>>>(output_ptr, input_ptr, num_elements);

    return output;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor x, torch::Tensor weights, torch::Tensor bias);
torch::Tensor sum_exp_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda', 'sum_exp_cuda'],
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
        x = fused_ops.matmul_cuda(x, self.matmul.weight, self.matmul.bias)
        x = fused_ops.sum_exp_cuda(x)
        return x