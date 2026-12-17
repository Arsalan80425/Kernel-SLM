import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for 3D max pooling
source = """
#include <torch/extension.h>

__global__ void max_pool3d_kernel(const float* input, float* output, 
                                 int batch_size, int channels, 
                                 int input_d, int input_h, int input_w,
                                 int kernel_d, int kernel_h, int kernel_w,
                                 int stride_d, int stride_h, int stride_w,
                                 int padding_d, int padding_h, int padding_w,
                                 int dilation_d, int dilation_h, int dilation_w,
                                 int output_d, int output_h, int output_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * output_d * output_h * output_w;
    if (idx >= total_elements) return;

    // Decompose index into 5D coordinates
    int n = idx / (channels * output_d * output_h * output_w);
    int rem = idx % (channels * output_d * output_h * output_w);
    int c = rem / (output_d * output_h * output_w);
    rem = rem % (output_d * output_h * output_w);
    int d_out = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int h_out = rem / output_w;
    int w_out = rem % output_w;

    // Calculate input window start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_start + kd * dilation_d;
        if (d_in < 0 || d_in >= input_d) continue;
        
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh * dilation_h;
            if (h_in < 0 || h_in >= input_h) continue;
            
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw * dilation_w;
                if (w_in < 0 || w_in >= input_w) continue;
                
                int input_idx = n * channels * input_d * input_h * input_w +
                               c * input_d * input_h * input_w +
                               d_in * input_h * input_w +
                               h_in * input_w +
                               w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, 
                              std::vector<int64_t> kernel_size, 
                              std::vector<int64_t> stride, 
                              std::vector<int64_t> padding, 
                              std::vector<int64_t> dilation, 
                              bool ceil_mode) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];
    
    int stride_d = stride[0];
    int stride_h = stride[1];
    int stride_w = stride[2];
    
    int padding_d = padding[0];
    int padding_h = padding[1];
    int padding_w = padding[2];
    
    int dilation_d = dilation[0];
    int dilation_h = dilation[1];
    int dilation_w = dilation[2];
    
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);
    
    // Calculate output dimensions
    int output_d = (input_d + 2*padding_d - dilation_d*(kernel_d-1) -1) / stride_d + 1;
    int output_h = (input_h + 2*padding_h - dilation_h*(kernel_h-1) -1) / stride_h + 1;
    int output_w = (input_w + 2*padding_w - dilation_w*(kernel_w-1) -1) / stride_w + 1;
    
    auto output = torch::empty({input.size(0), input.size(1), output_d, output_h, output_w}, input.options());
    
    // Launch kernel
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        input_d, input_h, input_w,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        output_d, output_h, output_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, 
                              std::vector<int64_t> kernel_size, 
                              std::vector<int64_t> stride, 
                              std::vector<int64_t> padding, 
                              std::vector<int64_t> dilation, 
                              bool ceil_mode);
"""

# Load CUDA extension
max_pool3d_cuda = load_inline(
    name='max_pool3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices, ceil_mode=ceil_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = [self.maxpool.kernel_size]
        stride = [self.maxpool.stride] if self.maxpool.stride != 1 else [1]
        padding = [self.maxpool.padding]
        dilation = [self.maxpool.dilation]
        return max_pool3d_cuda.max_pool3d_cuda(x, kernel_size, stride, padding, dilation, self.maxpool.ceil_mode)