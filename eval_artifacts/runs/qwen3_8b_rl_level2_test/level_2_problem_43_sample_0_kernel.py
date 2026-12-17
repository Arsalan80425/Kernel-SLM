import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused kernel for Conv3d + MaxPool3d + LogSumExp + ReLU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void fused_conv_maxpool_logsumexp_relu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int D_out, int H_out, int W_out,
    int C_out
) {
    int idx = blockIdx.x;
    int n = idx / C_out;
    int c_out = idx % C_out;
    int spatial_x = threadIdx.x;
    int spatial_y = threadIdx.y;
    int spatial_z = threadIdx.z;

    if (n >= N || c_out >= C_out || spatial_x >= W_out || spatial_y >= H_out || spatial_z >= D_out) return;

    int input_d = spatial_z * dilation_d + kernel_d / 2;
    int input_h = spatial_y * dilation_h + kernel_h / 2;
    int input_w = spatial_x * dilation_w + kernel_w / 2;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d = input_d + kd * dilation_d;
        if (d < padding_d && d + kernel_d > D_in - padding_d) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h = input_h + kh * dilation_h;
            if (h < padding_h && h + kernel_h > H_in - padding_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w = input_w + kw * dilation_w;
                if (w < padding_w && w + kernel_w > W_in - padding_w) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d = input_d + kd * dilation_d;
        if (d < padding_d && d + kernel_d > D_in - padding_d) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h = input_h + kh * dilation_h;
            if (h < padding_h && h + kernel_h > H_in - padding_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w = input_w + kw * dilation_w;
                if (w < padding_w && w + kernel_w > W_in - padding_w) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                sum += expf(input[input_idx] - max_val);
            }
        }
    }

    float log_sum = max_val + logf(sum);
    output[n * C_out * D_out * H_out * W_out + c_out * D_out * H_out * W_out + spatial_z * H_out * W_out + spatial_y * W_out + spatial_x] = fmaxf(log_sum, 0.0f);
}

torch::Tensor fused_conv_maxpool_logsumexp_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
) {
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (out_channels, in_channels, kernel_d, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C_in, D_in, H_in, W_in)");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_d - 1) - kernel_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_blocks = N * C_out;
    dim3 block(16, 16, 1); // 16x16x1 threads per block
    dim3 grid(total_blocks);

    fused_conv_maxpool_logsumexp_relu_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        D_out, H_out, W_out,
        C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_maxpool_logsumexp_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_maxpool_logsumexp_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation

        return fused_ops.fused_conv_maxpool_logsumexp_relu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2]
        )