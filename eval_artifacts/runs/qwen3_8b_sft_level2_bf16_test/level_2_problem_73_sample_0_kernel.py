import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + BatchNorm + Scale
source = """
#include <torch/extension.h>

__global__ void convbn_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    float scaling_factor,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;

            for (int c_in = 0; c_in < C_in; ++c_in) {
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[c_in * C_out + c_out];
            }
        }
    }

    float mean = running_mean[c_out];
    float var = running_var[c_out];
    float inv_std = 1.0f / sqrtf(var + eps);
    float normalized = (sum - mean) * inv_std;
    output[idx] = normalized * gamma[c_out] + beta[c_out];
    output[idx] *= scaling_factor;
}

torch::Tensor convbn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float scaling_factor,
    int kernel_size,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(gamma.dim() == 1, "Gamma must be 1D");
    TORCH_CHECK(beta.dim() == 1, "Beta must be 1D");
    TORCH_CHECK(running_mean.dim() == 1, "Running mean must be 1D");
    TORCH_CHECK(running_var.dim() == 1, "Running var must be 1D");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel = kernel_size;
    int stride_h_val = stride_h;
    int stride_w_val = stride_w;
    int padding_h_val = padding_h;
    int padding_w_val = padding_w;
    int dilation_h_val = dilation_h;
    int dilation_w_val = dilation_w;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    convbn_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        scaling_factor,
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, output.size(2), output.size(3),
        kernel,
        stride_h_val, stride_w_val,
        padding_h_val, padding_w_val,
        dilation_h_val, dilation_w_val
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convbn_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps, float scaling_factor, int kernel_size, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
convbn_scale = load_inline(
    name='convbn_scale',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convbn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return convbn_scale.convbn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1]
        )