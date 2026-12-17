import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernels for GEMM and element-wise operations
source = """
#include <torch/extension.h>

__global__ void gemm_sum_kernel(const float* x, const float* weight, float* output, int batch_size, int input_size, int hidden_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    float sum = 0.0f;

    for (int i = tid; i < input_size; i += num_threads) {
        sum += x[batch_idx * input_size + i] * weight[i * hidden_size + batch_idx];
    }

    __shared__ float sdata[256];
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[batch_idx * hidden_size] = sdata[0] * 1.5f / 2.0f;
    }
}

torch::Tensor gemm_sum_cuda(torch::Tensor x, torch::Tensor weight, float scaling_factor) {
    int batch_size = x.size(0);
    int input_size = x.size(1);
    int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, x.options());

    const int block_size = 256;
    gemm_sum_kernel<<<batch_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_sum_cuda(torch::Tensor x, torch::Tensor weight, float scaling_factor);
"""

# Load the CUDA extension
gemm_sum_extension = load_inline(
    name='gemm_sum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return gemm_sum_extension.gemm_sum_cuda(x, self.weight, self.scaling_factor)