import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise + pointwise separable convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weight,
    const float* depthwise_bias,
    const float* pointwise_weight,
    const float* pointwise_bias,
    float* output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int batch_size,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int out_channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    // Decompose index into n, c, i, j
    int n = idx / (out_channels * H_out * W_out);
    int remainder = idx % (out_channels * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    float sum = 0.0f;

    // Apply depthwise convolution with bias
    for (int k = 0; k < in_channels; ++k) {
        int start_h = i * stride - padding;
        int start_w = j * stride - padding;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h = start_h + kh * dilation;
            if (h < 0 || h >= H_in) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w = start_w + kw * dilation;
                if (w < 0 || w >= W_in) continue;

                int input_idx = n * in_channels * H_in * W_in +
                               k * H_in * W_in +
                               h * W_in +
                               w;
                float val = input[input_idx];

                // Apply depthwise weight and bias
                val *= depthwise_weight[k * in_channels + k];
                val += depthwise_bias[k];
                sum += val;
            }
        }
    }

    // Apply pointwise convolution
    int weight_idx = c * out_channels;
    for (int oc = 0; oc < out_channels; ++oc) {
        float w = pointwise_weight[weight_idx + oc];
        sum += w * sum;
    }

    sum += pointwise_bias[c];
    output[idx] = sum;
}

torch::Tensor fused_conv_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weight,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_weight,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    auto output = torch::empty({input.size(0), pointwise_weight.size(0), H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        depthwise_weight.data_ptr<float>(),
        depthwise_bias.data_ptr<float>(),
        pointwise_weight.data_ptr<float>(),
        pointwise_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        input.size(0),
        H_in,
        W_in,
        H_out,
        W_out,
        pointwise_weight.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weight,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_weight,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv_cuda(
            x,
            self.depthwise.weight,
            self.depthwise.bias,
            self.pointwise.weight,
            self.pointwise.bias,
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0],
            self.depthwise.dilation[0],
        )