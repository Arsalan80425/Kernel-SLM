import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + GELU + division
source = """
#include <torch/extension.h>

__global__ void fused_linear_gelu_div_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, float divisor,
    int M, int K, int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load input row to shared memory
    const float* input_row = input + row * K;
    float* smem = sdata;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        smem[i] = input_row[i];
    }
    __syncthreads();

    // Compute linear output
    float val = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        val += smem[i] * weight[i * N];
    }
    val += bias[row];

    // Apply GELU and division
    float x = val;
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[row] = gelu / divisor;
}

torch::Tensor fused_linear_gelu_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float divisor
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weight.size(0) == input.size(1), "Input and weight dimensions mismatch");
    TORCH_CHECK(weight.size(1) == bias.size(0), "Weight and bias dimensions mismatch");

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(1);

    auto output = torch::empty({M, N}, input.options());

    dim3 block(256);
    dim3 grid(M);
    size_t shared_mem_size = K * sizeof(float);

    fused_linear_gelu_div_kernel<<<grid, block, shared_mem_size>>>(
        input.data_ptr<float>(),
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
torch::Tensor fused_linear_gelu_div_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_gelu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_linear_gelu_div_cuda(
            x, self.linear.weight, self.linear.bias, self.divisor
        )