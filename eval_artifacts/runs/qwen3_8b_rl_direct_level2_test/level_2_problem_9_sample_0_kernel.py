import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear + subtract + multiply + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_linear_sub_mul_relu_kernel(
    const float* weight, const float* bias,
    float* output, float subtract_value, float multiply_value,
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

    // Apply bias and load into registers
    float val = sdata[threadIdx.x] + bias_ptr[threadIdx.x];
    val = val * multiply_value - subtract_value;
    val = fmaxf(val, 0.0f);

    // Write output
    output[row * N + threadIdx.x] = val;
}

torch::Tensor fused_linear_sub_mul_relu_cuda(
    torch::Tensor weight, torch::Tensor bias,
    float subtract_value, float multiply_value,
    torch::Tensor input
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * sizeof(float);

    fused_linear_sub_mul_relu_kernel<<<grid_size, block_size, shared_mem_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        subtract_value,
        multiply_value,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sub_mul_relu_cuda(
    torch::Tensor weight, torch::Tensor bias,
    float subtract_value, float multiply_value,
    torch::Tensor input
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_sub_mul_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_sub_mul_relu_cuda(
            self.linear.weight, self.linear.bias,
            self.subtract_value, self.multiply_value,
            x
        )