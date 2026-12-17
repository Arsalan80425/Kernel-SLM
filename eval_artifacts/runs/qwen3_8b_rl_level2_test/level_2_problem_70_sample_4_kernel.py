import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused GEMM, sigmoid, scaling, and addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* weight,
    const float* bias,
    const float* input,
    float* output,
    float scaling_factor,
    int input_size,
    int hidden_size,
    int batch_size
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch_size) return;

    const float* row_input = input + row * input_size;
    float* row_output = output + row * hidden_size;

    // GEMM computation
    float dot = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        dot += row_input[i] * weight[i];
    }
    dot += bias[0];

    // Sigmoid, scaling, and addition
    float sigmoid_val = 1.0f / (1.0f + expf(-dot));
    for (int i = 0; i < hidden_size; ++i) {
        row_output[i] = sigmoid_val * scaling_factor + dot;
    }
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, input.options());

    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;

    fused_gemm_sigmoid_scale_add_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scaling_factor,
        input_size,
        hidden_size,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sigmoid_scale_add_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor
        )