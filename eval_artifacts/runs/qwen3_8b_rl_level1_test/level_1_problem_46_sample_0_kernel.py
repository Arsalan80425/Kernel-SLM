import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D Average Pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                  int batch_size, int channels, int D_in, int H_in, int W_in,
                                  int D_out, int H_out, int W_out,
                                  int kernel_size, int stride, int padding) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * D_out * H_out * W_out;
    if (index >= total_elements) return;

    // Decompose index into 5D coordinates
    int n = index / (channels * D_out * H_out * W_out);
    int rem = index % (channels * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start positions
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Sum the window elements
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;
                
                int input_idx = n * channels * D_in * H_in * W_in +
                                c * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    // Compute output value
    output[index] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, D_out, H_out, W_out}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, channels, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, stride, padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
avg_pool3d_extension = load_inline(
    name='avg_pool3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size
        stride = self.avg_pool.stride
        padding = self.avg_pool.padding
        return avg_pool3d_extension.avg_pool3d_cuda(x, kernel_size, stride, padding)