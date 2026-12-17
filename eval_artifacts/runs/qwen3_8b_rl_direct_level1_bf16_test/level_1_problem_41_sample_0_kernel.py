import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, 
                                 int kernel_size, int stride, int padding, int dilation,
                                 int batch_size, int channels, int input_length,
                                 int output_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_length) return;

    int b = idx / (channels * output_length);
    int c = (idx / output_length) % channels;
    int ol = idx % output_length;

    int start = ol * stride - padding;
    int end = start + kernel_size * dilation;
    int step = dilation;

    float max_val = -INFINITY;
    for (int i = start; i < end; i += step) {
        if (i >= 0 && i < input_length) {
            int input_idx = b * channels * input_length + c * input_length + i;
            max_val = fmaxf(max_val, input[idx]);
        }
    }

    int output_idx = b * channels * output_length + c * output_length + ol;
    output[output_idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D (batch, channels, sequence)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);

    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    torch::Tensor output = torch::empty({batch_size, channels, output_length}, input.options());

    int total_elements = batch_size * channels * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        dilation,
        batch_size,
        channels,
        input_length,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool1d_cuda = load_inline(
    name='maxpool1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool1d_cuda.maxpool1d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)