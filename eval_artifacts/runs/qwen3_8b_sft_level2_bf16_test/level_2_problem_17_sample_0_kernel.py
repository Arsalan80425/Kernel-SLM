import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, instance normalization, and division
source = """
#include <torch/extension.h>

__global__ void fused_conv_inst_norm_divide_kernel(
    const float* input, const float* weight, const float* bias,
    const float* instance_weight, const float* instance_bias,
    float* output,
    int H_in, int W_in, int kernel_size,
    int in_channels, int out_channels,
    int H_out, int W_out,
    float divide_by
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_out * W_out * out_channels) return;

    int h_out = idx / (W_out * out_channels);
    int w_out = (idx / out_channels) % W_out;
    int c = idx % out_channels;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in_start = h_out * kernel_size + i;
        for (int j = 0; j < kernel_size; ++j) {
            int w_in_start = w_out * kernel_size + j;
            if (h_in_start < H_in && w_in_start < W_in) {
                int input_idx = h_in_start * W_in * in_channels + w_in_start * in_channels + c;
                sum += input[input_idx];
            }
        }
    }

    float mean = sum / (kernel_size * kernel_size);
    float variance = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in_start = h_out * kernel_size + i;
        for (int j = 0; j < kernel_size; ++j) {
            int w_in_start = w_out * kernel_size + j;
            if (h_in_start < H_in && w_in_start < W_in) {
                int input_idx = h_in_start * W_in * in_channels + w_in_start * in_channels + c;
                variance += (input[input_idx] - mean) * (input[input_idx] - mean);
            }
        }
    }
    variance /= (kernel_size * kernel_size);

    float inv_std = 1.0f / sqrtf(variance + 1e-5);
    float normalized = (sum - mean) * inv_std;

    float weight_val = weight[c * out_channels + c];
    float bias_val = bias[c];
    float instance_weight_val = instance_weight[c];
    float instance_bias_val = instance_bias[c];

    output[idx] = (normalized * weight_val + bias_val) * instance_weight_val + instance_bias_val;
    output[idx] /= divide_by;
}

torch::Tensor fused_conv_inst_norm_divide_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor instance_weight, torch::Tensor instance_bias,
    float divide_by,
    int kernel_size
) {
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = H_in - kernel_size + 1;
    int W_out = W_in - kernel_size + 1;

    torch::Tensor output = torch::empty({input.size(0), weight.size(0), H_out, W_out}, input.options());
    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_inst_norm_divide_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        instance_weight.const_data_ptr<float>(),
        instance_bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        H_in, W_in, kernel_size,
        input.size(1), weight.size(0),
        H_out, W_out,
        divide_by
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_inst_norm_divide_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor instance_weight, torch::Tensor instance_bias,
    float divide_by,
    int kernel_size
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
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_conv_inst_norm_divide_cuda(
            x, self.conv.weight, self.conv.bias,
            self.instance_norm.weight, self.instance_norm.bias,
            self.divide_by,
            self.conv.kernel_size[0]
        )