import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for the model's forward pass
source = """
#include <torch/extension.h>

__global__ void fused_gemm_div_sum_scale_kernel(
    const float* input,
    const float* weight,
    float scaling_factor,
    float* output,
    int batch_size,
    int input_size,
    int hidden_size
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum = 0.0f;

    // Perform GEMM (matmul) and accumulate sum
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        float val = input[batch_idx * input_size + i] * weight[i * hidden_size];
        sum += val;
    }

    // Apply division, sum, and scaling
    sum /= 2.0f;
    sum = sum * scaling_factor;

    // Write result
    output[batch_idx] = sum;
}

torch::Tensor fused_gemm_div_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    float scaling_factor
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    int grid_size = batch_size;

    fused_gemm_div_sum_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_div_sum_scale_cuda(torch::Tensor input, torch::Tensor weight, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_div_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_div_sum_scale_cuda(x, self.weight, self.scaling_factor)