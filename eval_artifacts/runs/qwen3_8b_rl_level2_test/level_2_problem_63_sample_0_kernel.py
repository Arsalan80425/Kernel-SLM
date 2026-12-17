import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + ReLU + division
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(
    const float* weight, const float* bias,
    const float* x, float* output,
    int M, int K, int N, float divisor
) {
    extern __shared__ float smem[];
    float* shared_A = smem;
    float* shared_B = smem + K;

    int i = blockIdx.x;
    int j = blockIdx.y;

    if (i >= M || j >= K) return;

    // Load weight and bias
    float w = weight[j * N + i];
    float b = bias[i];

    // Compute sum of x[k] * w
    float sum = 0.0f;
    for (int k = threadIdx.x; k < N; k += blockDim.x) {
        sum += x[k * K + j] * w;
    }
    __syncthreads();

    // Block-wide reduction for sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, s);
    }

    if (threadIdx.x == 0) {
        shared_A[threadIdx.x] = sum;
        shared_B[threadIdx.x] = b;
    }
    __syncthreads();

    float total_sum = shared_A[0];
    float total_bias = shared_B[0];

    // Compute output
    float val = (total_sum + total_bias) / divisor;
    if (val < 0) val = 0;
    output[i * K + j] = val;
}

torch::Tensor fused_linear_relu_div_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float divisor
) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, K}, x.options());
    dim3 grid(M, K);
    dim3 block(256);
    size_t shared_mem = 256 * sizeof(float);
    
    fused_linear_relu_div_kernel<<<grid, block, shared_mem>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        x.data_ptr<float>(), output.data_ptr<float>(),
        M, K, N, divisor
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float divisor);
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