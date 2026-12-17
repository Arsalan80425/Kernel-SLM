import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused linear + ReLU + division CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(
    const float* weight, const float* bias,
    float* output, float divisor,
    int M, int K, int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load weight and bias
    float* weight_ptr = weight + row * K;
    float* bias_ptr = bias + row;

    // Load weight into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = weight_ptr[i];
    }
    __syncthreads();

    // Apply bias and compute sum
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += sdata[i] * input[row * K + i];
    }
    sum += bias_ptr[row];

    // Apply ReLU and division
    output[row * N] = fmaxf(sum, 0.0f) / divisor;
}

torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * sizeof(float);

    fused_linear_relu_div_kernel<<<grid_size, block_size, shared_mem_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        divisor,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Load the CUDA extension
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
        return fused_ops.fused_linear_relu_div_cuda(
            x, self.linear.weight, self.linear.bias, self.divisor
        )