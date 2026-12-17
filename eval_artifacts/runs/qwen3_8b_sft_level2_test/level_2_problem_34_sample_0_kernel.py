import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D ConvTranspose + LayerNorm + GELU + Scaling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    float eps,
    float scaling_factor,
    int N,
    int C_in,
    int D_in, H_in, W_in,
    int C_out,
    int D_out, H_out, W_out,
    int kernel_d, kernel_h, kernel_w,
    int stride_d, stride_h, stride_w,
    int padding_d, padding_h, padding_w,
    int dilation_d, dilation_h, dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate 5D output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input spatial start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute input spatial window
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_start + kd * dilation_d;
        if (d_in < 0 || d_in >= D_in) continue;
        
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh * dilation_h;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw * dilation_w;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_out * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float mean = sum / (kernel_d * kernel_h * kernel_w);
    float var = (sum_sq / (kernel_d * kernel_h * kernel_w)) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    // Apply layer norm and GELU
    float normalized = (sum - mean) * inv_std;
    float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    output[idx] = gelu * scaling_factor;
}

torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_d, kernel_h, kernel_w,
    int stride_d, stride_h, stride_w,
    int padding_d, padding_h, padding_w,
    int dilation_d, dilation_h, dilation_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    
    int C_out = weight.size(0);
    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());
    
    int num_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    conv_transpose_layer_norm_gelu_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        eps,
        scaling_factor,
        N,
        C_in,
        D_in, H_in, W_in,
        C_out,
        D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float eps,
    float scaling_factor,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
);
"""

# Load CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_layer_norm_gelu_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        dilation = self.conv_transpose.dilation
        
        return conv_ext.conv_transpose_layer_norm_gelu_scale_cuda(
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.layer_norm.eps,
            self.scaling_factor,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2]
        )