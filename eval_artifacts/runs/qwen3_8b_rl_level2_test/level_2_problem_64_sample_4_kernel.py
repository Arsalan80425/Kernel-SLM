import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_leaky_gelu_kernel(const float* input, float* output, int num_rows, float negative_slope) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float x = input[row];
        // Apply leaky ReLU
        float leaky_relu = fmaxf(x * negative_slope, x);
        // Apply GELU
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        // Apply leaky ReLU again
        output[row] = fmaxf(leaky_relu * gelu, 0.0f);
    }
}

torch::Tensor fused_leaky_gelu_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_rows = input.numel();
    int block_size = 256;
    int grid_size = (num_rows + block_size - 1) / block_size;
    fused_leaky_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_rows, negative_slope);
    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor input, int dim, bool keepdim) {
    input = input.contiguous();
    int64_t size = input.size(dim);
    int64_t total_elements = input.numel() / size;
    int64_t block_size = 256;
    int64_t grid_size = (total_elements + block_size - 1) / block_size;
    
    dim3 block(block_size);
    dim3 grid(grid_size);
    
    int64_t stride = input.stride(dim);
    int64_t input_offset = input.size(dim);
    int64_t output_offset = 1;
    
    if (!keepdim) {
        input_offset *= size;
        output_offset *= size;
    }
    
    logsumexp_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        input_offset,
        input_stride,
        output.data_ptr<float>(),
        output_offset,
        output_stride,
        size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_leaky_gelu_cuda(torch::Tensor input, float negative_slope);
torch::Tensor logsumexp_cuda(torch::Tensor input, int dim, bool keepdim);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_leaky_gelu_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        x = custom_ops.logsumexp_cuda(x, 1, True)
        x = custom_ops.fused_leaky_gelu_cuda(x, 0.01)
        return x