import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void max_pool1d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int features,
    int input_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * features * output_length) return;

    // Calculate output indices
    int n = idx / (features * output_length);
    int remainder = idx % (features * output_length);
    int f = remainder / output_length;
    int l = remainder % output_length;

    int start = l * stride - padding;
    int end = start + kernel_size * dilation;

    float max_val = -INFINITY;
    for (int i = start; i < end; i += dilation) {
        if (i >= 0 && i < input_length) {
            int input_idx = n * features * input_length + f * input_length + i;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    output[idx] = max_val;
}

torch::Tensor max_pool1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D tensor");
    int batch_size = input.size(0);
    int features = input.size(1);
    int input_length = input.size(2);

    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    torch::Tensor output = torch::empty({batch_size, features, output_length}, input.options());

    int total_elements = batch_size * features * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        features,
        input_length,
        kernel_size,
        stride,
        padding,
        dilation,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
max_pool1d_cuda = load_inline(
    name='max_pool1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool1d_cuda.max_pool1d_cuda(
            x,
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.maxpool.padding[0],
            self.maxpool.dilation[0]
        )