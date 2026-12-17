import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <c10/cuda/CUDAMathCompat.h>
#include <torch/extension.h>

__global__ void fused_hardtanh_mean_tanh_kernel(const float* input, float* output, int N, int C, int H, int W, int H_out, int W_out, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (C * H_out * W_out);
    int c = (idx / (H_out * W_out)) % C;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float val = input[n * C * H * W + c * H * W + h_out * W + w_out];
    val = fminf(fmaxf(val, min_val), max_val);
    val = c10::cuda::compat::fdivide(val, static_cast<float>(H * W));
    output[idx] = tanhf(val);
}

torch::Tensor fused_hardtanh_mean_tanh_cuda(torch::Tensor input, float min_val, float max_val) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int H_out = input.size(2);
    int W_out = input.size(3);

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    fused_hardtanh_mean_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, H_out, W_out, min_val, max_val
    );
    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    const float* input_ptr = input.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    conv_transpose_kernel<<<grid_size, block_size>>>(
        input_ptr, weight_ptr, bias_ptr, output_ptr,
        input.size(0), input.size(1), input.size(2), input.size(3),
        weight.size(0), weight.size(1), weight.size(2), weight.size(3),
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardtanh_mean_tanh_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardtanh_mean_tanh_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        x = custom_ops.conv_transpose_cuda(x, self.conv_transpose.weight, self.conv_transpose.bias, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0])
        x = torch.nn.functional.max_pool2d(x, kernel_size=self.maxpool.kernel_size, stride=self.maxpool.stride)
        x = custom_ops.fused_hardtanh_mean_tanh_cuda(x, self.hardtanh.min_val, self.hardtanh.max_val)
        return x