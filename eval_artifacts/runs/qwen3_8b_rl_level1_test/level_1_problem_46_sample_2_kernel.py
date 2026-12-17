import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float *input, float *output, int input_depth, int input_height, int input_width, 
                                  int kernel_size, int stride, int padding, int batch_size, int channels,
                                  int output_depth, int output_height, int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_depth * output_height * output_width) return;

    // Calculate indices
    int b = idx / (channels * output_depth * output_height * output_width);
    int rem = idx % (channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem = rem % (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem = rem % (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    // Calculate input window start positions
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d = d_start + kd;
        if (d < 0 || d >= input_depth) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h = h_start + kh;
            if (h < 0 || h >= input_height) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w = w_start + kw;
                if (w < 0 || w >= input_width) continue;
                
                int input_idx = b * channels * input_depth * input_height * input_width +
                               c * input_depth * input_height * input_width +
                               d * input_height * input_width +
                               h * input_width +
                               w;
                sum += input[input_idx];
            }
        }
    }
    
    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, 
                              input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_depth, input_height, input_width,
        kernel_size, stride, padding,
        input.size(0), input.size(1),
        output_depth, output_height, output_width
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool3d = load_inline(
    name='avg_pool3d',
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
        stride = self.avg_pool.stride if self.avg_pool.stride else self.avg_pool.kernel_size
        return avg_pool3d.avg_pool3d_cuda(x, self.avg_pool.kernel_size, stride, self.avg_pool.padding)