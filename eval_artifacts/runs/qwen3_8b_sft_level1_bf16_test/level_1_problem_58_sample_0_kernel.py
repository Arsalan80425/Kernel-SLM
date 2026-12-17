```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(const float* input, float* output, const float* weight, const float* bias, int in_channels, int out_channels, 
                                        int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, 
                                        int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, int output_padding_w, 
                                        int D_in, int H_in, int W_in, int D_out, int H_out, int W_out, int B, int C_in, int C_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int batch = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int out_c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input start indices
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;
                
                // Calculate input index
                int input_idx = batch * C_in * D_in * H_in * W_in +
                               in_c * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    // Apply bias and weight
    int weight_idx = out_c * C_in + in_c;
    output[idx] = sum * weight[weight_idx] + bias[out_c];
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    std::vector<int64_t> kernel_size, std::vector<int64_t> stride, 
                                    std::vector<int64_t> padding, std::vector<int64_t> output_padding) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_d = kernel_size[0], kernel_h = kernel_size[1], kernel_w = kernel_size[2];
    int stride_d = stride[0], stride_h = stride[1], stride_w = stride[2];
    int padding_d = padding[0], padding_h = padding[1], padding_w = padding[2];
    int output_padding_d = output_padding[0], output_padding_h = output_padding[1], output_padding_w = output_padding[2];

    int D_in = input.size(2), H_in = input.size(3), W_in = input.size(4);
    int D_out = (D_in + stride_d - padding_d - output_padding_d) / stride_d;
    int H_out = (H_in + stride_h - padding_h - output_padding_h) / stride_h;
    int W_out = (W_in + stride_w - padding_w - output_padding_w) / stride_w;

    auto output = torch::empty({input.size(0), out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = input.size(0) * out_channels * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        input.size(0), in_channels, out_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                    std::vector<int64_t> kernel_size, std::vector<int64_t> stride, 
                                    std::vector<int64_t> padding, std::vector<int64_t> output_padding);
"""

# Load the CUDA extension
conv_transpose3d_extension = load_inline(
    name='conv_transpose3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_trans