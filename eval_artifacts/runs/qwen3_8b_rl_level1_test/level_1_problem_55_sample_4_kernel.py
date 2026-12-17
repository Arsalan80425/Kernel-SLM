import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Conv2d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output, 
                              int N, int C, int H, int W, 
                              int kernel_size, int stride, int padding,
                              int G, int C_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (G * H_out * W_out);
    int g = (idx / (H_out * W_out)) % G;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for(int c = 0; c < C_out; ++c) {
        int input_c = g * C_out + c;
        for(int i = 0; i < kernel_size; ++i) {
            for(int j = 0; j < kernel_size; ++j) {
                int h_in = h_start + i;
                int w_in = w_start + j;
                if(h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    sum += input[n * C * H * W + input_c * H * W + h_in * W + w_in] * 
                           weight[g * C_out * C + c * C + i * kernel_size + j];
                }
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (G, C_out, C_in, kernel_size, kernel_size)");
    
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int kernel_size = weight.size(3);
    int G = weight.size(0);
    int C_out = weight.size(1);
    
    int H_out = (H + 2*padding - kernel_size)/stride + 1;
    int W_out = (W + 2*padding - kernel_size)/stride + 1;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * G * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        G, C_out, H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
conv_cuda = load_inline(
    name='conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), 
                               stride=stride, padding=padding, dilation=dilation, 
                               groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_cuda.conv2d_cuda(x, self.conv2d.weight, self.conv2d.stride[0], self.conv2d.padding[0])