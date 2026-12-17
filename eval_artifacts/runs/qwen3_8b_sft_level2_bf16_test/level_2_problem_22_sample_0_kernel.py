import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* matmul_weights, const float* matmul_bias, float scale, float clamp_min, float clamp_max, float* output, int batch_size, int input_size, int hidden_size) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Calculate linear layer result
    float sum = 0.0f;
    for (int i = tid; i < input_size; i += blockDim.x) {
        sum += matmul_weights[i * hidden_size + batch_idx] * matmul_bias[i];
    }
    float x = sum * scale;

    // Apply operations
    x = fmaxf(fminf(x + x, clamp_max), clamp_min);
    float logsumexp = logf(sum_exp);

    // Apply Mish activation
    float mish_input = logsumexp;
    float softplus = log1pf(expf(mish_input));
    float mish = mish_input * tanhf(softplus);

    // Write output
    if (tid < hidden_size) {
        output[batch_idx * hidden_size + tid] = logsumexp * mish;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_weights, torch::Tensor matmul_bias, float scale, float clamp_min, float clamp_max) {
    int batch_size = matmul_weights.size(0);
    int hidden_size = matmul_weights.size(1);
    int input_size = matmul_weights.size(2);

    auto output = torch::empty({batch_size, hidden_size}, matmul_weights.options());

    dim3 grid(batch_size);
    dim3 block(hidden_size);
    fused_kernel<<<grid, block>>>(
        matmul_weights.const_data_ptr<float>(),
        matmul_bias.const_data_ptr<float>(),
        scale,
        clamp_min,
        clamp_max,
        output.mutable_data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_weights, torch::Tensor matmul_bias, float scale, float clamp_min, float clamp_max);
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
            self.matmul.weight,
            self.matmul.bias,
            self.scale_factor,
            self.clamp_min,
            self.clamp_max
        )