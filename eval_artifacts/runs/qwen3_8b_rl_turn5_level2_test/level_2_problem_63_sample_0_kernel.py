import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, ReLU, and division
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(const float* input, const float* weight, const float* bias, float divisor, float* output, int in_features, int out_features, int batch_size) {
    int row = blockIdx.x;
    int col = blockIdx.y;
    int tid = threadIdx.x;

    if (row >= batch_size || col >= out_features || tid >= in_features) return;

    float val = input[row * in_features + tid] * weight[tid * out_features + col] + bias[col];
    val = fmaxf(val, 0.0f);
    output[row * out_features + col] = val / divisor;
}

torch::Tensor fused_linear_relu_div_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());
    dim3 grid(batch_size, out_features);
    dim3 block(256);

    fused_linear_relu_div_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        in_features,
        out_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_relu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_linear_relu_div_cuda(x, self.linear.weight, self.linear.bias, self.divisor)