import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate 5D output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices for each channel
    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        int input_d_start = d_out * stride - padding;
        int input_h_start = h_out * stride - padding;
        int input_w_start = w_out * stride - padding;

        for (int kd = 0; kd < kernel_size; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= D_in) continue;
            
            for (int kh = 0; kh < kernel_size; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= H_in) continue;
                
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= W_in) continue;

                    int input_idx = 
                        c_in * D_in * H_in * W_in +
                        input_d * H_in * W_in +
                        input_h * W_in +
                        input_w;
                    
                    sum += input[input_idx];
                }
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = C_in;
    int D_out = D_in + 2 * padding + output_padding;
    int H_out = H_in + 2 * padding + output_padding;
    int W_out = W_in + 2 * padding + output_padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding);
"""

# Compile and load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), 
                                                  stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0]
        )