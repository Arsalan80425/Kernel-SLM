import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + activation + BatchNorm
source = """
#include <torch/extension.h>

__global__ void conv_bn_activation_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    float* output, int C_in, int C_out, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int H_in, int W_in, int H_out, int W_out,
    float eps, float momentum, float training
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * H_out * W_out) return;

    const int c_out = idx / (H_out * W_out);
    const int hw_idx = idx % (H_out * W_out);
    const int h_out = hw_idx / W_out;
    const int w_out = hw_idx % W_out;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        const int h_in_start = h_out * stride_h - padding_h;
        const int w_in_start = w_out * stride_w - padding_w;
        const int h_in_end = h_in_start + kernel_h;
        const int w_in_end = w_in_start + kernel_w;

        float val = 0.0f;
        for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
            for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    const int input_idx = c_in * H_in * W_in + h_in * W_in + w_in;
                    val += input[input_idx] * weight[c_in * C_out + c_out];
                }
            }
        }
        sum += val;
    }

    float mean = training ? sum / C_in : running_mean[c_out];
    float inv_std = rsqrtf((training ? (sum - mean * C_in) / C_in + eps : running_var[c_out]) + eps);

    const float bn_val = (sum - mean) * inv_std * (bias ? bias[c_out] : 1.0f);
    const float softplus = log1pf(expf(bn_val));
    const float tanh_val = tanhf(softplus * bn_val);
    output[idx] = tanh_val * bn_val;
}

torch::Tensor conv_bn_activation_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    float eps, float momentum, bool training
) {
    const int C_in = input.size(1);
    const int C_out = weight.size(0);
    const int kernel_h = weight.size(2);
    const int kernel_w = weight.size(3);

    const int H_in = input.size(2);
    const int W_in = input.size(3);

    const int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    const int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), C_out, H_out, W_out}, input.options());

    const int total_elements = C_out * H_out * W_out;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    conv_bn_activation_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C_in, C_out, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w,
        H_in, W_in, H_out, W_out,
        eps, momentum, training
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_bn_activation_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    float eps, float momentum, bool training
);
"""

# Load the CUDA extension
conv_bn_activation = load_inline(
    name='conv_bn_activation',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_bn_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        return conv_bn_activation.conv_bn_activation_cuda(
            x, self.conv.weight, self.conv.bias,
            self.bn.running_mean, self.bn.running_var,
            self.bn.eps, self.bn.momentum, self.bn.training
        )