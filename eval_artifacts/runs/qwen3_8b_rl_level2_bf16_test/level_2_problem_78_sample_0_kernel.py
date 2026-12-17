import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for 3D operations
source = """
#include <torch/extension.h>

__global__ void fused_max_pool_sum_kernel(const float* input, float* output, 
                                         int N, int C, int D, int H, int W,
                                         int kernel_d, int kernel_h, int kernel_w,
                                         int stride_d, int stride_h, int stride_w,
                                         int padding_d, int padding_h, int padding_w,
                                         int output_d, int output_h, int output_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * output_d * output_h * output_w) return;

    int n = idx / (output_d * output_h * output_w);
    int remainder = idx % (output_d * output_h * output_w);
    int d = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int h = remainder / output_w;
    int w = remainder % output_w;

    int d_start = d * stride_d - padding_d;
    int h_start = h * stride_h - padding_h;
    int w_start = w * stride_w - padding_w;

    int sum = 0;
    for (int c = 0; c < C; ++c) {
        int input_d = d_start + c;
        int input_h = h_start + c;
        int input_w = w_start + c;
        
        if (input_d >= 0 && input_d < D && 
            input_h >= 0 && input_h < H && 
            input_w >= 0 && input_w < W) {
            sum += input[((n * C + c) * D + input_d) * H * W + input_h * W + input_w];
        }
    }
    output[idx] = sum;
}

torch::Tensor fused_max_pool_sum_cuda(torch::Tensor input, 
                                      int kernel_d, int kernel_h, int kernel_w,
                                      int stride_d, int stride_h, int stride_w,
                                      int padding_d, int padding_h, int padding_w) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_d = (D + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, 1, output_d, output_h, output_w}, input.options());

    int total_elements = N * output_d * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_max_pool_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_max_pool_sum_cuda(torch::Tensor input, 
                                      int kernel_d, int kernel_h, int kernel_w,
                                      int stride_d, int stride_h, int stride_w,
                                      int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_max_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_max_pool_sum_cuda(x, 
                                              self.max_pool1.kernel_size[0], 
                                              self.max_pool1.kernel_size[1], 
                                              self.max_pool1.kernel_size[2],
                                              self.max_pool1.stride[0], 
                                              self.max_pool1.stride[1], 
                                              self.max_pool1.stride[2],
                                              self.max_pool1.padding[0], 
                                              self.max_pool1.padding[1], 
                                              self.max_pool1.padding[2])
        return x