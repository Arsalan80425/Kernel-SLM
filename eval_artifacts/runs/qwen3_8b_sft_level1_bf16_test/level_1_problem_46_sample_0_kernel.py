import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                 int N, int C, int D_in, int H_in, int W_in,
                                 int kernel_size, int stride, int padding,
                                 int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int rem = idx % (C * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h = rem / W_out;
    int w = rem % W_out;

    // Calculate input window start positions
    int d_start = d * stride - padding;
    int h_start = h * stride - padding;
    int w_start = w * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int id = d_start + kd;
        if (id < 0 || id >= D_in) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int ih = h_start + kh;
            if (ih < 0 || ih >= H_in) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int iw = w_start + kw;
                if (iw < 0 || iw >= W_in) continue;
                
                sum += input[n * C * D_in * H_in * W_in +
                            c * D_in * H_in * W_in +
                            id * H_in * W_in +
                            ih * W_in +
                            iw];
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D_in = sizes[2], H_in = sizes[3], W_in = sizes[4];
    
    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    
    int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        kernel_size, stride, padding,
        D_out, H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
avg_pool3d_ext = load_inline(
    name='avg_pool3d_ext',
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
        stride = self.avg_pool.stride if self.avg_pool.stride is not None else kernel_size
        padding = self.avg_pool.padding
        return avg_pool3d_ext.avg_pool3d_cuda(x, kernel_size, stride, padding)