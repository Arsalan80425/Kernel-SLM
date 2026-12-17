import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear, swish, divide, clamp, tanh, and clamp
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx >= total_elements) return;

    int b = idx / out_features;
    int f = idx % out_features;

    // Linear layer computation
    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += input[b * in_features + i] * weight[f * in_features + i];
    }
    if (bias) sum += bias[f];

    // Swish + divide + clamp1
    float swish = sum * (1.0f / (1.0f + expf(-sum)));
    swish = swish / 2.0f;
    swish = fmaxf(-1.0f, fminf(1.0f, swish));

    // Tanh + clamp2
    swish = tanhf(swish);
    swish = fmaxf(-1.0f, fminf(1.0f, swish));

    output[idx] = swish;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {

    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int total_elements = batch_size * out_features;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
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
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias if self.gemm.bias is not None else torch.tensor([], device=x.device)
        )