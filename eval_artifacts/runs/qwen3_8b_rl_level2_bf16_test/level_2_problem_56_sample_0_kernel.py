import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear, sigmoid, and sum operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_sigmoid_sum_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int M, int K
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Compute linear output
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += input[row * K + i] * weight[i] + bias[i];
    }

    // Warp-level reduction for sum
    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sum += sdata[tid + offset];
        }
        sdata[tid] = sum;
        __syncthreads();
    }

    if (tid == 0) {
        sdata[0] = sum;
    }
    __syncthreads();

    // Apply sigmoid and sum
    if (tid == 0) {
        float sig_sum = 1.0f / (1.0f + expf(-sdata[0]));
        output[row] = sig_sum;
    }
}

torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty({M, 1}, input.options());

    const int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);

    fused_linear_sigmoid_sum_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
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