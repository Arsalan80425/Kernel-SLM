import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPooling2d
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, 
                                int B, int C, int H, int W,
                                int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * ((H + 2*padding - dilation*kernel_size)/stride) * ((W + 2*padding - dilation*kernel_size)/stride);
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / ((C * ((H + 2*padding - dilation*kernel_size)/stride) * ((W + 2*padding - dilation*kernel_size)/stride)));
    int remaining = idx % ((C * ((H + 2*padding - dilation*kernel_size)/stride) * ((W + 2*padding - dilation*kernel_size)/stride)));
    int c = remaining / (((H + 2*padding - dilation*kernel_size)/stride) * ((W + 2*padding - dilation*kernel_size)/stride));
    remaining = remaining % (((H + 2*padding - dilation*kernel_size)/stride) * ((W + 2*padding - dilation*kernel_size)/stride));
    int i = remaining / ((W + 2*padding - dilation*kernel_size)/stride);
    int j = remaining % ((W + 2*padding - dilation*kernel_size)/stride);

    // Calculate window start positions
    int h_start = i * stride - padding;
    int w_start = j * stride - padding;

    // Initialize max value
    float max_val = -INFINITY;

    // Iterate over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh * dilation;
        if (h_in < 0 || h_in >= H) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw * dilation;
            if (w_in < 0 || w_in >= W) continue;

            // Calculate input index
            int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    output[idx] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_H = (H + 2*padding - dilation*kernel_size)/stride + 1;
    int output_W = (W + 2*padding - dilation*kernel_size)/stride + 1;

    torch::Tensor output = torch::empty({B, C, output_H, output_W}, input.options());

    int total_elements = B * C * output_H * output_W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel_size, stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load CUDA extension
maxpool2d_ext = load_inline(
    name='maxpool2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool2d_ext.maxpool2d_cuda(x, self.maxpool.kernel_size[0], self.maxpool.stride[0], 
                                            self.maxpool.padding[0], self.maxpool.dilation[0])