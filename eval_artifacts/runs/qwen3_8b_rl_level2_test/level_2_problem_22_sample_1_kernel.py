import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for the model's forward operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float *input, const float *weight, const float *bias, float scale, float clamp_min, float clamp_max, float *output, int batch_size, int input_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * hidden_size) return;

    int b = idx / hidden_size;
    int h = idx % hidden_size;

    float sum = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        sum += input[b * input_size + i] * weight[h * input_size + i];
    }
    sum += bias[h];

    sum *= scale;
    sum = fmaxf(clamp_min, fminf(sum, clamp_max));
    sum = logf(sum) + scale * fminf(fmaxf(scale * tanhf(scale * sum), -1.0f), 1.0f);

    output[idx] = sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale, float clamp_min, float clamp_max) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, input.options());
    int total_elements = batch_size * hidden_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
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
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale, float clamp_min, float clamp_max);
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
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scale_factor,
            self.clamp_min,
            self.clamp_max
        )