import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, sigmoid, and sum operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_sigmoid_sum_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    int input_size, int hidden_size, int batch_size
) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    // Compute linear layer output
    float val = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        val += input[row * input_size + i] * weight[i * hidden_size];
    }
    val += bias[row];

    // Apply sigmoid and accumulate sum
    atomicAdd(&output[row], 1.0f / (1.0f + expf(-val)));
}

torch::Tensor fused_linear_sigmoid_sum_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::zeros({batch_size, 1}, input.options());
    
    const int block_size = 256;
    int grid_size = batch_size;
    
    fused_linear_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        input_size, hidden_size, batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sigmoid_sum_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias
);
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
        return fused_ops.fused_linear_sigmoid_sum_cuda(
            x, self.linear.weight, self.linear.bias
        )