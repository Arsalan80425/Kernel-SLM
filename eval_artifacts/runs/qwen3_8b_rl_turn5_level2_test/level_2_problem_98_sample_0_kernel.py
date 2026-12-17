import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel code for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_matmul_avgpool_gelu_scale_max_kernel(
    const float* matmul_input, float* output,
    int batch_size, int in_features, int out_features,
    int kernel_size, int stride, float scale_factor,
    int num_blocks, int block_size
) {
    const int batch = blockIdx.x;
    const int tid = threadIdx.x;

    // Perform matrix multiplication
    float val = 0.0f;
    for (int k = tid; k < in_features; k += blockDim.x) {
        val += matmul_input[batch * in_features + k] * matmul_input[k * out_features + tid];
    }

    // Apply GELU and scaling
    val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    // Apply scaling
    val *= scale_factor;

    // Apply average pooling (kernel_size=16, stride=16)
    val /= kernel_size;

    // Find max in 16x1 window
    for (int i = 1; i < kernel_size; ++i) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 1));
    }

    output[batch] = val;
}

torch::Tensor fused_matmul_avgpool_gelu_scale_max_cuda(
    torch::Tensor matmul_input, int kernel_size, float scale_factor
) {
    TORCH_CHECK(matmul_input.dim() == 2, "Input must be 2D");
    const int batch_size = matmul_input.size(0);
    const int in_features = matmul_input.size(1);
    const int out_features = matmul_input.numel() / in_features;

    auto output = torch::empty(batch_size, matmul_input.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    fused_matmul_avgpool_gelu_scale_max_kernel<<<num_blocks, block_size>>>(
        matmul_input.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, in_features, out_features,
        kernel_size, kernel_size, scale_factor,
        num_blocks, block_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_avgpool_gelu_scale_max_cuda(torch::Tensor matmul_input, int kernel_size, float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_avgpool_gelu_scale_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_avgpool_gelu_scale_max_cuda(
            x, self.avg_pool.kernel_size[0], self.scale_factor
        )