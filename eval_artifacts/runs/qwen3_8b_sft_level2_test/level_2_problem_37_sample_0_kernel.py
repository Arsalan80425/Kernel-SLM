import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Swish + GroupNorm
source = """
#include <torch/extension.h>

__global__ void fused_swish_group_norm_kernel(
    const float* x, const float* bias, const float* gamma, const float* beta,
    float* output, int num_groups, int group_size, int batch_size
) {
    int group_idx = blockIdx.x;
    int group_offset = group_idx * group_size;
    int tid = threadIdx.x;

    if (tid >= group_size) return;

    int element_idx = group_offset + tid;
    float val = x[element_idx] + bias[tid];

    // Swish activation
    val = val * (1.0f / (1.0f + expf(-val)));

    // GroupNorm
    float mean = 0.0f;
    float var = 0.0f;

    // Compute mean
    for (int i = tid; i < group_size; i += blockDim.x) {
        mean += val + i * batch_size + group_offset;
    }
    mean /= batch_size;

    // Compute variance
    for (int i = tid; i < group_size; i += blockDim.x) {
        float diff = val + i * batch_size + group_offset - mean;
        var += diff * diff;
    }
    var /= batch_size;

    // Normalize and apply affine
    val = (val - mean) / sqrtf(var + 1e-5);
    val = val * gamma[tid] + beta[tid];

    output[element_idx] = val;
}

torch::Tensor fused_swish_group_norm_cuda(
    torch::Tensor x, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta,
    int num_groups, int group_size, int batch_size
) {
    TORCH_CHECK(x.dim() == 2, "Input must be 2D");
    TORCH_CHECK(x.size(1) == group_size * num_groups, "Invalid dimensions");

    auto output = torch::empty_like(x);
    int64_t grid_size = num_groups;
    int block_size = group_size;

    fused_swish_group_norm_kernel<<<grid_size, block_size>>>(
        x.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.data_ptr<float>(),
        num_groups,
        group_size,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_swish_group_norm_cuda(
    torch::Tensor x, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta,
    int num_groups, int group_size, int batch_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_swish_group_norm_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        return fused_ops.fused_swish_group_norm_cuda(
            self.matmul(x),
            self.bias,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.num_channels,
            x.size(0)
        )