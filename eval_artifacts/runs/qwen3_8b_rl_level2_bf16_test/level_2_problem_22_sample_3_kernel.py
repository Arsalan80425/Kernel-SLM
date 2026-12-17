import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_ops_kernel(const float* matmul_weights, const float* matmul_bias, const float* x, float scale_factor, float clamp_min, float clamp_max, float* output, int batch_size, int input_size, int hidden_size) {
    extern __shared__ float sdata[];
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Load x slice
    float x_val = (tid < input_size) ? x[batch_idx * input_size + tid] : 0.0f;

    // Compute matmul
    float sum = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        sum += matmul_weights[tid * input_size + i] * x[batch_idx * input_size + i];
    }
    sum += matmul_bias[tid];

    // Apply scale and residual
    sum = sum * scale_factor * 2.0f;

    // Clamp and accumulate
    sum = fmaxf(fminf(sum, clamp_max), clamp_min);
    sdata[tid] = sum;
    __syncthreads();

    // Block reduction for sum
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Final sum and logsumexp
    if (tid == 0) {
        float total = sdata[0];
        float log_total = logf(total);
        output[batch_idx] = log_total * tanhf(log_total * 0.5f + 0.3f);
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_weights, torch::Tensor matmul_bias, torch::Tensor x, float scale_factor, float clamp_min, float clamp_max) {
    int batch_size = x.size(0);
    int input_size = x.size(1);
    int hidden_size = matmul_weights.size(0);

    auto output = torch::empty({batch_size, 1}, x.options());
    dim3 grid(batch_size);
    dim3 block(hidden_size);
    size_t shared_mem = hidden_size * sizeof(float);

    fused_ops_kernel<<<grid, block, shared_mem>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        x.data_ptr<float>(),
        scale_factor,
        clamp_min,
        clamp_max,
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_weights, torch::Tensor matmul_bias, torch::Tensor x, float scale_factor, float clamp_min, float clamp_max);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            self.matmul.weight,
            self.matmul.bias,
            x,
            self.scale_factor,
            self.clamp_min,
            self.clamp_max
        )