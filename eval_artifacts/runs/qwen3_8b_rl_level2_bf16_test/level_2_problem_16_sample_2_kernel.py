import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv_transpose + Mish + Add + Hardtanh + Scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose_mish_add_hardtanh_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float add_value,
    float scale,
    float* output,
    int N,
    int C_in,
    int H_in, int W_in,
    int C_out,
    int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial dimensions
    int h_in = (h_out * stride_h - output_padding_h - padding_h) / kernel_h;
    int w_in = (w_out * stride_w - output_padding_w - padding_w) / kernel_w;

    // Calculate start positions
    int h_start = h_out * stride_h - padding_h - output_padding_h;
    int w_start = w_out * stride_w - padding_w - output_padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in_current = h_in + kh;
        if (h_in_current < 0 || h_in_current >= H_in) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in_current = w_in + kw;
            if (w_in_current < 0 || w_in_current >= W_in) continue;

            int input_idx = n * C_in * H_in * W_in +
                          c_out * H_in * W_in +
                          h_in_current * W_in +
                          w_in_current;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }

    // Apply bias
    sum += bias[c_out];

    // Compute Mish activation
    float softplus = logf(1.0f + expf(sum));
    float mish = sum * tanhf(softplus);

    // Apply add, clamp, scale
    float val = (mish + add_value) * scale;
    val = fmaxf(-1.0f, fminf(val, 1.0f));
    
    output[idx] = val;
}

torch::Tensor conv_transpose_mish_add_hardtanh_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float add_value,
    float scale,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;
    
    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value,
        scale,
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out,
        H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_mish_add_hardtanh_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float add_value,
    float scale,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Compile and load CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_mish_add_hardtanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        return conv_ext.conv_transpose_mish_add_hardtanh_scale_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.add_value,
            self.scale,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )