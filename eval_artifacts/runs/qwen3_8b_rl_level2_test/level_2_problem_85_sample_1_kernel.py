import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_groupnorm_scale_maxpool_clamp_kernel(
    const float* input, const float* weight, const float* bias,
    float* running_mean, float* running_var, float* scale,
    float* output, int num_groups, int C, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation,
    int H_in, int W_in, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int pad_h, int pad_w,
    int dilation_h, int dilation_w, float eps, float clamp_min, float clamp_max,
    int B, int C_out, int H_out, int W_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in = c_out * num_groups / C_out;
    int group_size = C / num_groups;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int h_in = h_out * stride_h - pad_h + i * dilation_h;
            int w_in = w_out * stride_w - pad_w + j * dilation_w;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in_idx = c_in + (i * kernel_w + j) * group_size;
                sum += input[((n * C_in + c_in_idx) * H_in + h_in) * W_in + w_in];
                sum_sq += sum * sum;
            }
        }
    }

    float mean = sum / kernel_h / kernel_w;
    float var = (sum_sq / kernel_h / kernel_w) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    float val = (sum - mean) * inv_std;
    val = val * scale[c_out] + bias[c_out];
    val = fminf(fmaxf(val, clamp_min), clamp_max);

    output[idx] = val;
}

torch::Tensor fused_ops(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                       torch::Tensor running_mean, torch::Tensor running_var,
                       torch::Tensor scale, int num_groups, int kernel_size,
                       int stride, int padding, float eps, float clamp_min,
                       float clamp_max, int C_in, int C_out, int H_in, int W_in,
                       int H_out, int W_out) {

    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");
    TORCH_CHECK(running_mean.dim() == 1, "Running mean must be 1D (C_out)");
    TORCH_CHECK(running_var.dim() == 1, "Running var must be 1D (C_out)");
    TORCH_CHECK(scale.dim() == 1, "Scale must be 1D (C_out)");

    auto output = torch::empty({input.size(0), C_out, H_out, W_out}, input.options());

    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = output.size(1);

    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_h = stride;
    int stride_w = stride;
    int pad_h = padding;
    int pad_w = padding;
    int dilation_h = 1;
    int dilation_w = 1;

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_groupnorm_scale_maxpool_clamp_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        running_mean.contiguous().data_ptr<float>(),
        running_var.contiguous().data_ptr<float>(),
        scale.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        num_groups, C_in, H_out, W_out, kernel_h, kernel_w,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        H_in, W_in, C_in, C_out, H_out, W_out, eps, clamp_min, clamp_max,
        B, C_in, C_out, H_in, W_in, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                       torch::Tensor running_mean, torch::Tensor running_var,
                       torch::Tensor scale, int num_groups, int kernel_size,
                       int stride, int padding, float eps, float clamp_min,
                       float clamp_max, int C_in, int C_out, int H_in, int W_in,
                       int H_out, int W_out);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        eps = self.group_norm.eps
        C_in = self.conv.in_channels
        C_out = self.conv.out_channels
        H_in = x.size(2)
        W_in = x.size(3)
        H_out = self.maxpool.output_size[0]
        W_out = self.maxpool.output_size[1]

        return fused_ops.fused_ops(
            x,
            self.conv.weight,
            self.conv.bias,
            self.group_norm.running_mean,
            self.group_norm.running_var,
            self.scale,
            self.group_norm.num_groups,
            kernel_size,
            stride,
            padding,
            eps,
            self.clamp_min,
            self.clamp_max,
            C_in,
            C_out,
            H_in,
            W_in,
            H_out,
            W_out
        )