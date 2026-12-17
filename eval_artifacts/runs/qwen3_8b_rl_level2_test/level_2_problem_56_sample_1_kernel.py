import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, sigmoid, and sum operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_sigmoid_sum_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                                int batch_size, int input_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * hidden_size) return;

    int batch = idx / hidden_size;
    int h = idx % hidden_size;

    float sum = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        int input_idx = batch * input_size + i;
        float val = input[input_idx];
        sum += val * weight[h * input_size + i] + bias[h];
    }

    output[idx] = 1.0f / (1.0f + expf(-sum));
}

torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, 1}, input.options());
    int total_elements = batch_size * hidden_size;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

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