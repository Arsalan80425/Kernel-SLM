import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused linear + sigmoid + sum CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_linear_sigmoid_sum_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int input_size,
    int hidden_size
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum = 0.0f;

    // Compute linear output
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        float val = input[batch_idx * input_size + i];
        sum += val * weight[i * hidden_size];
    }
    sum += bias[0];

    // Apply sigmoid and accumulate sum
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float val = sum * weight[i * hidden_size] + bias[i];
        sum = (1.0f / (1.0f + expf(-val)));
    }

    output[batch_idx] = sum;
}

torch::Tensor fused_linear_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    const int grid_size = batch_size;

    fused_linear_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return fused_ops.fused_linear_sigmoid_sum_cuda(x, self.linear.weight, self.linear.bias)