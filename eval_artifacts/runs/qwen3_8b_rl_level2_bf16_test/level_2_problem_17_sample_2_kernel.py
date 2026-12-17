import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv + InstanceNorm + Divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_inst_norm_divide_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* divide_by,
    float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    int b = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Conv2d computation
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_out * stride + kh - padding;
            int w_in = w_out * stride + kw - padding;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = c_out; // Assuming input channels match output channels
                sum += input[b * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] * 
                       weight[c_out * C_in + c_in];
            }
        }
    }

    // InstanceNorm + Divide
    float mean = running_mean[c_out];
    float var = running_var[c_out];
    float inv_std = rsqrtf(var + 1e-5f);
    sum = (sum - mean) * inv_std + bias[c_out];
    sum /= divide_by[0];

    output[idx] = sum;
}

torch::Tensor fused_conv_inst_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float divide_by
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_size = weight.size(1);
    int stride = 1;
    int padding = 0;

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_inst_norm_divide_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        &divide_by,
        output.data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_inst_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float divide_by
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_inst_norm_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_conv_inst_norm_divide_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.instance_norm.running_mean,
            self.instance_norm.running_var,
            self.divide_by
        )