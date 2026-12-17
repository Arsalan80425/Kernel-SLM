import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused convolution, subtraction, tanh, and average pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_act_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract1,
    float subtract2,
    float* output,
    int N,
    int C_in,
    int H_in, W_in,
    int C_out,
    int H_out, W_out,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel,
    int pool_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_start + kh;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_start + kw;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                    float val = input[input_idx];
                    val = val * weight[c_in * C_out + c_out] + bias[c_out];
                    val = fmaxf(fminf(val, 1.0f), -1.0f);
                    val -= subtract1;
                    val = fmaxf(fminf(val, 1.0f), -1.0f);
                    val -= subtract2;
                    sum += val;
                }
            }
        }
    }

    // Apply average pooling
    int pool_size = pool_kernel * pool_kernel;
    output[idx] = sum / pool_size;
}

torch::Tensor fused_conv_act_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract1,
    float subtract2,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel,
    int pool_stride
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C_in, H, W)");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D (C_in, C_out)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");
    TORCH_CHECK(weight.size(0) == input.size(1), "Input channels mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(1), "Bias channels mismatch");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(1);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_act_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract1,
        subtract2,
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        H_in,
        W_in,
        C_out,
        H_out,
        W_out,
        kernel_size,
        stride,
        padding,
        pool_kernel,
        pool_stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_act_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract1,
    float subtract2,
    int kernel_size,
    int stride,
    int padding,
    int pool_kernel,
    int pool_stride
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_act_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        pool_kernel = self.avgpool.kernel_size[0]
        pool_stride = self.avgpool.stride[0]
        return fused_ops.fused_conv_act_pool_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract1_value,
            self.subtract2_value,
            kernel_size,
            stride,
            padding,
            pool_kernel,
            pool_stride
        )