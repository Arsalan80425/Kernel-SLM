import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void convtranspose2d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w,
    int input_h,
    int input_w,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * output_channels * output_h * output_w;
    if (idx >= total_elements) return;

    int i = idx / (output_channels * output_h * output_w);
    int remainder = idx % (output_channels * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int h = remainder / output_w;
    int w = remainder % output_w;

    int start_h = h * stride_h - padding_h;
    int start_w = w * stride_w - padding_w;

    float sum = 0.0f;

    for (int k = 0; k < input_channels; ++k) {
        int input_start_h = start_h + k * kernel_h;
        int input_start_w = start_w + k * kernel_w;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_idx = input_start_h + kh;
            if (input_h_idx < 0 || input_h_idx >= input_h) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_idx = input_start_w + kw;
                if (input_w_idx < 0 || input_w_idx >= input_w) continue;

                int input_offset = i * input_channels * input_h * input_w + 
                                   k * input_h * input_w + 
                                   input_h_idx * input_w + 
                                   input_w_idx;
                sum += input[input_offset];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor convtranspose2d_cuda(
    torch::Tensor input,
    int output_channels,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int kernel_h = kernel_size[0];
    int kernel_w = kernel_size[1];
    int stride_h = stride[0];
    int stride_w = stride[1];
    int padding_h = padding[0];
    int padding_w = padding[1];

    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, output_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * output_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    convtranspose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w,
        input_h,
        input_w,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convtranspose2d_cuda(
    torch::Tensor input,
    int output_channels,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding
);
"""

# Load the CUDA extension
convtranspose2d = load_inline(
    name='convtranspose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convtranspose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0)):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return convtranspose2d.convtranspose2d_cuda(
            x,
            self.conv2d.out_channels,
            self.conv2d.kernel_size,
            self.conv2d.stride,
            self.conv2d.padding
        )