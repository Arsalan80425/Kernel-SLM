import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <c10/macros/Macros.h>

__global__ void fused_gap_add_bias_logsumexp_sum_kernel(
    const float* input,
    const float* bias,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int kernel_size_h,
    int kernel_size_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int hw = blockIdx.z;
    int tid = threadIdx.x;

    // Compute the start and end indices for the output spatial dimensions
    int start_h = output_padding_h;
    int end_h = H + output_padding_h;
    int start_w = output_padding_w;
    int end_w = W + output_padding_w;

    // Compute the average over the output spatial dimensions
    float sum = 0.0f;
    for (int oh = start_h; oh < end_h; oh++) {
        for (int ow = start_w; ow < end_w; ow++) {
            int ih = oh * stride_h - padding_h;
            int iw = ow * stride_w - padding_w;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                sum += input[n * C * H * W + c * H * W + ih * W + iw];
            }
        }
    }
    float avg = sum / ((end_h - start_h) * (end_w - start_w));

    // Add the bias and compute log-sum-exp
    float sum_exp = 0.0f;
    for (int oh = start_h; oh < end_h; oh++) {
        for (int ow = start_w; ow < end_w; ow++) {
            int ih = oh * stride_h - padding_h;
            int iw = ow * stride_w - padding_w;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                float val = avg + bias[c];
                sum_exp += expf(val);
            }
        }
    }
    float log_sum_exp = logf(sum_exp);

    // Write the result
    output[n * C + c] = log_sum_exp;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding,
    int kernel_size_h, int kernel_size_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int output_padding_h, int output_padding_w) {
    
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(bias.dim() == 2, "Bias must be 2D (C, 1, 1)");
    TORCH_CHECK(bias.size(0) == input.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias.size(1) == 1, "Bias must be 2D (C, 1, 1)");
    TORCH_CHECK(bias.size(2) == 1, "Bias must be 2D (C, 1, 1)");

    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, C}, input.options());

    int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;

    fused_gap_add_bias_logsumexp_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, output_padding,
        kernel_size_h, kernel_size_w, stride_h, stride_w,
        padding_h, padding_w, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding,
    int kernel_size_h, int kernel_size_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int output_padding_h, int output_padding_w);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_padding = self.conv_transpose.output_padding[0]
        kernel_size_h = kernel_size
        kernel_size_w = kernel_size
        stride_h = stride
        stride_w = stride
        padding_h = padding
        padding_w = padding
        output_padding_h = output_padding
        output_padding_w = output_padding

        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(
            x,
            self.bias,
            kernel_size,
            stride,
            padding,
            output_padding,
            kernel_size_h,
            kernel_size_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w
        )
        return x