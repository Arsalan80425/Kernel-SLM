import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int channels_in,
    int channels_out,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels_out * H_out * W_out) return;

    int n = idx / (channels_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % channels_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    for (int c_in = 0; c_in < channels_in; ++c_in) {
        int h_start = h_out * stride_h - pad_h;
        int w_start = w_out * stride_w - pad_w;

        for (int i = 0; i < kernel_h; ++i) {
            int h_in = h_start + i;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int j = 0; j < kernel_w; ++j) {
                int w_in = w_start + j;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * channels_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                int weight_idx = c_out * channels_in * kernel_h * kernel_w + c_in * kernel_h * kernel_w + i * kernel_w + j;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int pad_h, int pad_w) {
    int batch_size = input.size(0);
    int channels_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int channels_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int H_out = (H_in + 2 * pad_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, channels_out, H_out, W_out}, input.options());

    int total_elements = batch_size * channels_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels_in,
        channels_out,
        H_in,
        W_in,
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int pad_h, int pad_w);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        return conv2d_extension.conv2d_cuda(
            x,
            self.conv1.weight,
            self.conv1.stride[0],
            self.conv1.stride[1],
            self.conv1.padding[0],
            self.conv1.padding[1]
        )