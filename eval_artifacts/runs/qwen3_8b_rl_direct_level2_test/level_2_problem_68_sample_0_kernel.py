import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear, min, and subtraction
source = """
#include <torch/extension.h>

__global__ void fused_linear_min_sub_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    int M, int K, int N, float constant
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Load weight and bias into shared memory
    float w_val = (tid < K) ? weight[tid] : 0.0f;
    float b_val = (tid < K) ? bias[tid] : 0.0f;
    sdata[tid] = w_val * b_val;
    __syncthreads();

    // Compute linear output
    float sum = 0.0f;
    for (int i = tid; i < M; i += blockDim.x) {
        sum += input[i * K + tid];
    }
    float linear_out = sum * sdata[tid] + sdata[tid];

    // Apply min and subtraction
    float min_val = fminf(linear_out, constant);
    output[tid] = min_val - constant;
}

torch::Tensor fused_linear_min_sub_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = K;

    fused_linear_min_sub_kernel<<<grid_size, block_size, K * sizeof(float)>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N, constant
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_min_sub_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_min_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))

    def forward(self, x):
        return fused_ops.fused_linear_min_sub_cuda(
            x, self.linear.weight, self.linear.bias, self.constant.item()
        )