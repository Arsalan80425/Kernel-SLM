```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Softmax + Sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose_softmax_sigmoid_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int stride_d_input, int stride_h_input, int stride_w_input,
    int stride_d_output, int stride_h_output, int stride_w_output,
    int stride_c_input, int stride_n_input,
    int stride_c_output, int stride_n_output
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    // Compute input spatial dimensions for current output
    int d_in = (d_out - output_padding_d - kernel_d) * stride_d + padding_d;
    int h_in = (h_out - output_padding_h - kernel_h) * stride_h + padding_h;
    int w_in = (w_out - output_padding_w - kernel_w) * stride_w + padding_w;

    // Calculate input channel indices for current output
    int start_c_in = c_out * stride_c_input / stride_c_output;
    int end_c_in = start_c_in + C_out * stride_c_input / stride_c_output;

    for (int c_in = start_c_in; c_in < end_c_in; ++c_in) {
        int input_idx = n * stride_n_input + c_in * stride_c_input + d_in * stride_d_input + h_in * stride_h_input + w_in * stride_w_input;
        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
        sum_exp += expf(val - max_val);
    }

    max_val = fmaxf(max_val, 0.0f);
    sum_exp = fmaxf(sum_exp, 1.0f);

    float softmax_val = expf(max_val - max_val) * (sum_exp > 0.0f ? sum_exp : 1.0f);
    output[idx] = 1.0f / (1.0f + expf(-softmax_val));
}

torch::Tensor fused_op_cuda(torch::Tensor input, int C_out, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                            int output_padding_d, int output_padding_h, int output_padding_w) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - 1) * stride_d + kernel_d - 2 * padding_d + output_padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3), input.stride(4),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3), output.stride(4),
        input.stride(1), input.stride(0),
        output.stride(1), output.stride(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, int C_out, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                            int output_padding_d, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.S