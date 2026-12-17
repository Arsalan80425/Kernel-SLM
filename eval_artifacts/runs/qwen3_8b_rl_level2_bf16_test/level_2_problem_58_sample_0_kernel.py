import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + logsumexp + HardSwish + subtract + clamp
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input,
    const float* bias,
    float* output,
    int N,
    int D,
    int H,
    int W,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int output_d,
    int output_h,
    int output_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * output_d * output_h * output_w) return;

    int n = index / (output_d * output_h * output_w);
    int remaining = index % (output_d * output_h * output_w);
    int od = remaining / (output_h * output_w);
    remaining = remaining % (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = od * stride_d - kd;
        if (id < 0 || id >= D) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = oh * stride_h - kh;
            if (ih < 0 || ih >= H) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = ow * stride_w - kw;
                if (iw < 0 || iw >= W) continue;

                int input_idx = n * D * H * W + id * H * W + ih * W + iw;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
                sum += expf(val - max_val);
            }
        }
    }

    float log_sum = max_val + logf(sum);
    float hardswish = log_sum * (fminf(fmaxf(log_sum + 3.0f, 0.0f), 6.0f)) / 6.0f;
    hardswish -= bias[0];
    hardswish = fmaxf(fminf(hardswish, 1.0f), -1.0f);

    int output_idx = n * output_d * output_h * output_w + od * output_h * output_w + oh * output_w + ow;
    output[output_idx] = hardswish;
}

torch::Tensor fused_conv_transpose_logsumexp_hardswish_subtract_clamp_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_size
) {
    int N = input.size(0);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    int output_d = output_size;
    int output_h = output_size;
    int output_w = output_size;

    auto output = torch::empty({N, 1, output_d, output_h, output_w}, input.options());

    int total_elements = N * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_logsumexp_hardswish_subtract_clamp_cuda(
    torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_logsumexp_hardswish_subtract_clamp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_size = self.conv_transpose.output_size[0]
        return fused_ops.fused_conv_transpose_logsumexp_hardswish_subtract_clamp_cuda(
            x, self.bias, kernel_size, stride, padding, output_size
        )