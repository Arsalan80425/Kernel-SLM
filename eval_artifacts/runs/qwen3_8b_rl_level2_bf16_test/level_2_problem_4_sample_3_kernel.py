import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernels for Mish and Conv2d
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void mish_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float softplus = log1pf(expf(x));
        output[idx] = x * tanhf(softplus);
    }
}

torch::Tensor mish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    auto output = torch::empty({N, C_out, H - kernel_h + 1, W - kernel_w + 1}, input.options());

    const float* weight_ptr = weight.contiguous().data_ptr<float>();
    const float* bias_ptr = bias.contiguous().data_ptr<float>();
    const float* input_ptr = input.contiguous().data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    int num_elements = output.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    conv2d_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, bias_ptr,
        output_ptr,
        N, C, H, W,
        C_out, kernel_h, kernel_w
    );

    return output;
}

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int H, int W,
    int C_out, int kernel_h, int kernel_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output.numel()) return;

    int n = idx / (C_out * (H - kernel_h + 1) * (W - kernel_w + 1));
    int remainder = idx % (C_out * (H - kernel_h + 1) * (W - kernel_w + 1));
    int c_out = remainder / ((H - kernel_h + 1) * (W - kernel_w + 1));
    remainder = remainder % ((H - kernel_h + 1) * (W - kernel_w + 1));
    int h_out = remainder / (W - kernel_w + 1);
    int w_out = remainder % (W - kernel_w + 1);

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int h_in = h_out + kh;
                int w_in = w_out + kw;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int input_idx = n * C * H * W + c_in * H * W + h_in * W + w_in;
                    sum += input[input_idx] * weight[c_in * C_out + c_out];
                }
            }
        }
    }
    sum += bias[c_out];
    output[idx] = sum;
}
"""

cpp_src = """
torch::Tensor mish_cuda(torch::Tensor input);
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_cuda', 'conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = custom_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])
        x = custom_ops.mish_cuda(x)
        x = custom_ops.mish_cuda(x)
        return x