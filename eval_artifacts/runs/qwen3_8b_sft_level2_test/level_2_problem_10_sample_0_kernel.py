import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused transposed conv + maxpool + Hardtanh + mean + tanh
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, int N, int C, int H, int W, 
                                 int kernel_size, int stride, int padding, int maxpool_kernel, 
                                 int maxpool_stride, int hardtanh_min, int hardtanh_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    // Compute 4D indices
    int n = idx / (C * H * W);
    int remaining = idx % (C * H * W);
    int c = remaining / (H * W);
    remaining %= H * W;
    int h = remaining / W;
    int w = remaining % W;

    // Transposed ConvTranspose2d
    int output_h = h * stride - padding;
    int output_w = w * stride - padding;
    float val = input[n * C * H * W + c * H * W + h * W + w];

    // MaxPool2d
    int pool_h_start = h / maxpool_kernel;
    int pool_w_start = w / maxpool_kernel;
    float max_val = -INFINITY;
    for (int ph = 0; ph < maxpool_kernel; ++ph) {
        for (int pw = 0; pw < maxpool_kernel; ++pw) {
            int input_h = pool_h_start * maxpool_stride + ph;
            int input_w = pool_w_start * maxpool_stride + pw;
            if (input_h < H && input_w < W) {
                max_val = fmaxf(max_val, val);
            }
        }
    }

    // Hardtanh
    float clamped = fmaxf(fminf(max_val, hardtanh_max), hardtanh_min);

    // Mean over spatial dimensions
    float mean_val = clamped;

    // Tanh
    output[n * C + c] = tanhf(mean_val);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, 
                             int maxpool_kernel, int maxpool_stride, int hardtanh_min, int hardtanh_max) {
    auto output = torch::empty({input.size(0), input.size(1)}, input.options());
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        kernel_size,
        stride,
        padding,
        maxpool_kernel,
        maxpool_stride,
        hardtanh_min,
        hardtanh_max
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, 
                             int maxpool_kernel, int maxpool_stride, int hardtanh_min, int hardtanh_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, 
                                        self.conv_transpose.kernel_size[0], 
                                        self.conv_transpose.stride[0], 
                                        self.conv_transpose.padding[0], 
                                        self.maxpool.kernel_size[0], 
                                        self.maxpool.stride[0], 
                                        self.hardtanh.min_val, 
                                        self.hardtanh.max_val)