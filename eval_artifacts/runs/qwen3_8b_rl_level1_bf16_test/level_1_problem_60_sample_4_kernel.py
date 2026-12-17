import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv3d + Pooling
source = """
#include <torch/extension.h>

__global__ void conv3d_pool3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W,
    int dilation_D, int dilation_H, int dilation_W,
    bool pooling
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * D_out * H_out * W_out) return;

    int n = index / (C_out * D_out * H_out * W_out);
    int c_out = (index / (D_out * H_out * W_out)) % C_out;
    int d_out = (index / (H_out * W_out)) % D_out;
    int h_out = (index / W_out) % H_out;
    int w_out = index % W_out;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int start_d = d_out * stride_D - pad_D;
        int start_h = h_out * stride_H - pad_H;
        int start_w = w_out * stride_W - pad_W;

        for (int kd = 0; kd < kernel_D; ++kd) {
            int d_in = start_d + kd * dilation_D;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_H; ++kh) {
                int h_in = start_h + kh * dilation_H;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_W; ++kw) {
                    int w_in = start_w + kw * dilation_W;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;

                    float val = input[input_idx];

                    if (pooling) {
                        val = (val > 0.0f) ? val : 0.0f;
                    }

                    sum += val * weight[c_out * C_in * kernel_D * kernel_H * kernel_W +
                                        c_in * kernel_D * kernel_H * kernel_W +
                                        kd * kernel_H * kernel_W +
                                        kh * kernel_W +
                                        kw];
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[index] = sum;
}

torch::Tensor conv3d_pool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W,
    int dilation_D, int dilation_H, int dilation_W,
    bool pooling
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D_ = weight.size(2);
    int kernel_H_ = weight.size(3);
    int kernel_W_ = weight.size(4);

    int D_out = (D_in + 2 * pad_D - dilation_D * (kernel_D_ - 1) - 1) / stride_D + 1;
    int H_out = (H_in + 2 * pad_H - dilation_H * (kernel_H_ - 1) - 1) / stride_H + 1;
    int W_out = (W_in + 2 * pad_W - dilation_W * (kernel_W_ - 1) - 1) / stride_W + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        pad_D, pad_H, pad_W,
        dilation_D, dilation_H, dilation_W,
        pooling
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_pool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W,
    int dilation_D, int dilation_H, int dilation_W,
    bool pooling
);
"""

# Load the CUDA extension
conv3d_pool3d = load_inline(
    name='conv3d_pool3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv3d.kernel_size
        stride = self.conv3d.stride
        padding = self.conv3d.padding
        dilation = self.conv3d.dilation
        pooling = self.conv3d.pooling if hasattr(self.conv3d, 'pooling') else False

        return conv3d_pool3d.conv3d_pool3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([]),
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2],
            pooling
        )