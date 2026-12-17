import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for MaxPool2d
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, 
                                int N, int C, int H_in, int W_in,
                                int H_out, int W_out,
                                int kernel_size, int stride, int padding, int dilation) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * H_out * W_out) return;
    
    // Calculate output indices
    int n = index / (C * H_out * W_out);
    int rem = index % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;
    
    // Calculate input window start coordinates
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    
    // Apply dilation
    h_in_start += (h_out - 1) * dilation;
    w_in_start += (w_out - 1) * dilation;
    
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_in_start + i * dilation;
            int w_in = w_in_start + j * dilation;
            
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_index = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                max_val = fmaxf(max_val, input[input_index]);
            }
        }
    }
    output[index] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], H_in = sizes[2], W_in = sizes[3];
    
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    maxpool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding, dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
maxpool_cuda = load_inline(
    name='maxpool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool_cuda.maxpool2d_cuda(
            x,
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.maxpool.padding[0],
            self.maxpool.dilation[0]
        )