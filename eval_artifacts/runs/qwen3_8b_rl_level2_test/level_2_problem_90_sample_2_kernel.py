import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + LeakyReLU + Add + Clamp + GELU
source = """
#include <torch/extension.h>

__global__ void fused_conv_leaky_relu_add_clamp_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* sum_tensor,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int dilation_D, int dilation_H, int dilation_W,
    float negative_slope, float clamp_min, float clamp_max
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Compute input window start indices
    int d_in_start = d_out * stride_D - padding_D;
    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    float sum = 0.0f;
    for (int d = 0; d < kernel_D; ++d) {
        int d_in = d_in_start + d * dilation_D;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int h = 0; h < kernel_H; ++h) {
            int h_in = h_in_start + h * dilation_H;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int w = 0; w < kernel_W; ++w) {
                int w_in = w_in_start + w * dilation_W;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                              (c_out * kernel_D * kernel_H * kernel_W + d * kernel_H * kernel_W + h * kernel_W + w) *
                              D_in * H_in * W_in +
                              d_in * H_in * W_in +
                              h_in * W_in +
                              w_in;

                float val = input[input_idx];
                val = val * weight[input_idx] + bias[c_out];
                val = val * (val > 0 ? 1.0f : negative_slope);
                val += sum_tensor[c_out];
                val = fmaxf(fminf(val, clamp_max), clamp_min);
                sum += val;
            }
        }
    }

    output[idx] = sum * 0.5f * (1.0f + tanhf(0.7978845608f * (sum * 0.5f + 0.5f)));
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor sum_tensor,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    float negative_slope,
    float clamp_min,
    float clamp_max
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C_in, D_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in, kernel_size, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");
    TORCH_CHECK(sum_tensor.dim() == 4, "Sum tensor must be 4D (C_out, 1, 1, 1)");
    TORCH_CHECK(sum_tensor.size(1) == 1 && sum_tensor.size(2) == 1 && sum_tensor.size(3) == 1, 
                "Sum tensor must have shape (C_out, 1, 1, 1)");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;

    int D_out = (D_in + 2 * padding - dilation * (kernel_D - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_H - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_W - 1) - 1) / stride + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_leaky_relu_add_clamp_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        sum_tensor.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride, stride, stride,
        padding, padding, padding,
        dilation, dilation, dilation,
        negative_slope, clamp_min, clamp_max
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor sum_tensor, 
                             int kernel_size, int stride, int padding, int dilation, 
                             float negative_slope, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        negative_slope = 0.2
        clamp_min = -1.0
        clamp_max = 1.0
        
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.sum_tensor,
            kernel_size,
            stride,
            padding,
            dilation,
            negative_slope,
            clamp_min,
            clamp_max
        )