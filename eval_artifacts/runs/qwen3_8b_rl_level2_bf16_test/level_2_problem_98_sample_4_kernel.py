import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, avgpool, GELU, scale, and max operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_matmul_avg_pool_gelu_scale_max_kernel(
    const float* mat,
    const float* bias,
    const float* input,
    float* output,
    int in_features,
    int out_features,
    int kernel_size,
    float scale_factor,
    int batch_size
) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* mat_row = mat + row * in_features;
    const float* bias_row = bias + row * out_features;
    const float* input_row = input + row * in_features;

    // Matmul + bias
    float* out_matmul = output + row * out_features;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < in_features; ++j) {
            sum += input_row[j] * mat_row[i * in_features + j];
        }
        out_matmul[i] = sum + bias_row[i];
    }
    __syncthreads();

    // Avgpool
    float* out_avgpool = output + row * out_features;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            int idx = i * kernel_size + j;
            if (idx < out_features) {
                sum += out_matmul[idx];
            }
        }
        out_avgpool[i] = sum / kernel_size;
    }
    __syncthreads();

    // GELU + scale
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float x = out_avgpool[i];
        float gelu = x * 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        out_avgpool[i] = gelu * scale_factor;
    }
    __syncthreads();

    // Max
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        max_val = fmaxf(max_val, out_avgpool[i]);
    }
    __shared__ float s_max;
    if (threadIdx.x == 0) {
        s_max = max_val;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        output[row] = s_max;
    }
}

torch::Tensor fused_matmul_avg_pool_gelu_scale_max_cuda(
    torch::Tensor mat,
    torch::Tensor bias,
    torch::Tensor input,
    int kernel_size,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = mat.size(1);

    auto output = torch::empty({batch_size}, input.options());
    int block_size = 256;
    int grid_size = batch_size;

    fused_matmul_avg_pool_gelu_scale_max_kernel<<<grid_size, block_size>>>(
        mat.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features,
        kernel_size,
        scale_factor,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_avg_pool_gelu_scale_max_cuda(
    torch::Tensor mat,
    torch::Tensor bias,
    torch::Tensor input,
    int kernel_size,
    float scale_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_avg_pool_gelu_scale_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_avg_pool_gelu_scale_max_cuda(
            self.matmul.weight,
            self.matmul.bias,
            x,
            self.avg_pool.kernel_size[0],
            self.scale_factor
        )