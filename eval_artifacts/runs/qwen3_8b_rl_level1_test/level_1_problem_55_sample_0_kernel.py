import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + bias
source = """
#include <torch/extension.h>

__global__ void convtranspose_bias_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int G, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out, int kernel_size, int stride, int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * G * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Compute 5D indices
    int n = idx / (G * C_out * H_out * W_out);
    int g = (idx / (C_out * H_out * W_out)) % G;
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window start positions
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Compute sum over input window and kernel
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh * dilation;
            int w_in = w_in_start + kw * dilation;
            
            // Check if within bounds
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in * G + 
                               g * C_in * H_in * W_in + 
                               c_in * H_in * W_in + 
                               h_in * W_in + 
                               w_in;
                sum += input[idx] * weight[c_out * C_in * kernel_size * kernel_size + c_in * kernel_size * kernel_size + kh * kernel_size + kw];
            }
        }
    }

    // Apply bias and write output
    int output_idx = n * C_out * H_out * W_out * G + 
                    g * C_out * H_out * W_out + 
                    c_out * H_out * W_out + 
                    h_out * W_out + 
                    w_out;
    output[output_idx] = sum + bias[c_out];
}

torch::Tensor convtranspose_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding, int dilation
) {
    int N = input.size(0);
    int G = input.size(1);
    int C_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({N, G, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * G * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    convtranspose_bias_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, G, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding,
        dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor convtranspose_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load the CUDA extension
convtranspose_cuda = load_inline(
    name='convtranspose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convtranspose_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return convtranspose_cuda.convtranspose_bias_cuda(
            x, 
            self.conv2d.weight, 
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0), 
            self.conv2d.stride[0], 
            self.conv2d.padding[0], 
            self.conv2d.dilation[0]
        )