import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused kernel for Conv + activation + BatchNorm
source = """
#include <torch/extension.h>

__global__ void fused_conv_activation_bn_kernel(
    const float* input,
    const float* conv_weights,
    const float* conv_bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float eps,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_h * output_w * out_channels * batch_size) return;

    int n = index / (output_h * output_w * out_channels);
    int c_out = (index / (output_h * output_w)) % out_channels;
    int h_out = (index / output_w) % output_h;
    int w_out = index % output_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_out * stride_h - kh;
            int w_in = w_out * stride_w - kw;
            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int c_in = c_out;
                sum += input[(n * in_channels + c_in) * input_h * input_w + h_in * input_w + w_in];
            }
        }
    }

    sum += conv_bias[c_out];
    float conv_out = sum * conv_weights[c_out * in_channels] + conv_bias[c_out];

    float softplus = logf(1.0f + expf(conv_out));
    float tanh_val = tanhf(softplus);
    float activation = tanh_val * conv_out;

    float inv_std = rsqrtf(bn_running_var[c_out] + eps);
    float bn_out = (activation - bn_running_mean[c_out]) * inv_std * bn_weight[c_out] + bn_bias[c_out];
    output[index] = bn_out;
}

torch::Tensor fused_conv_activation_bn_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = conv_weights.size(0);
    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());
    int total_elements = output.numel();

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_activation_bn_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        conv_weights.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_activation_bn_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_activation_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        return fused_ops.fused_conv_activation_bn_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w
        )