import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, add, and activation operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_add_kernel(
    const float* input, const float* weight, const float* bias, const float* add_value,
    float* output, int N, int D, int M
) {
    extern __shared__ float sdata[];
    
    int row = blockIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += input[row * D + i] * weight[i * M + blockIdx.x] + bias[blockIdx.x];
    }

    // Block-wide reduction for sum
    sdata[threadIdx.x] = sum;
    __syncthreads();
    
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        sum = sdata[0];
        // Apply add_value and activation
        for (int i = threadIdx.x; i < M; i += blockDim.x) {
            float val = sum + add_value[i];
            val = val * (1.0f / (1.0f + expf(-val)));  // Swish
            val = tanhf(val);
            val = val * (val > 0 ? 1.0f : 0.0f) + val * 0.044715f * erf(val * 1.5f);  // GELU
            val = fminf(fmaxf(val, -1.0f), 1.0f);  // Hardtanh
            output[row * M + i] = val;
        }
    }
}

torch::Tensor fused_linear_add_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor add_value
) {
    int N = input.size(0);
    int D = input.size(1);
    int M = weight.size(0);
    
    auto output = torch::empty({N, M}, input.options());
    
    dim3 grid(N);
    dim3 block(256);
    size_t shared_mem = 256 * sizeof(float);
    
    fused_linear_add_kernel<<<grid, block, shared_mem>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, D, M
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_add_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor add_value
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x):
        return fused_ops.fused_linear_add_cuda(
            x, self.matmul.weight, self.matmul.bias, self.add_value
        )