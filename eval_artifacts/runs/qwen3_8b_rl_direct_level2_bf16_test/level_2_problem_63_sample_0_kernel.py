import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused linear + ReLU + division CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    int M, int K, int N, float divisor
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load weight and bias into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = weight[i * N + row];
    }
    sdata[K + threadIdx.x] = bias[row];
    __syncthreads();

    // Compute matrix multiplication
    float val = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        val += sdata[i * N + row] * input[i];
    }
    val += sdata[K + threadIdx.x];

    // Apply ReLU and division
    val = fmaxf(val, 0.0f) / divisor;

    // Write output
    output[row] = val;
}

torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = (K + 1) * sizeof(float);

    fused_linear_relu_div_kernel<<<grid_size, block_size, shared_mem_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, divisor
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