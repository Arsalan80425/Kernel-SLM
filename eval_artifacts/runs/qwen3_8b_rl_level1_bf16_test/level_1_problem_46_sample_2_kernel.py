import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for 3D Average Pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    int D_out,
    int H_out,
    int W_out,
    int k_d,
    int k_h,
    int k_w,
    int s_d,
    int s_h,
    int s_w,
    int p_d,
    int p_h,
    int p_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = index / (C * D_out * H_out * W_out);
    int remainder = index % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start indices
    int d_start = d_out * s_d - p_d;
    int h_start = h_out * s_h - p_h;
    int w_start = w_out * s_w - p_w;

    float sum = 0.0f;
    for (int kd = 0; kd < k_d; ++kd) {
        int d = d_start + kd;
        if (d < 0 || d >= D) continue;
        
        for (int kh = 0; kh < k_h; ++kh) {
            int h = h_start + kh;
            if (h < 0 || h >= H) continue;
            
            for (int kw = 0; kw < k_w; ++kw) {
                int w = w_start + kw;
                if (w < 0 || w >= W) continue;
                
                int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                sum += input[input_idx];
            }
        }
    }

    output[index] = sum / (k_d * k_h * k_w);
}

torch::Tensor avg_pool3d_cuda(
    torch::Tensor input,
    int k_d,
    int k_h,
    int k_w,
    int s_d,
    int s_h,
    int s_w,
    int p_d,
    int p_h,
    int p_w
) {
    // Calculate output dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    int D_out = (D + 2*p_d - k_d) / s_d + 1;
    int H_out = (H + 2*p_h - k_h) / s_h + 1;
    int W_out = (W + 2*p_w - k_w) / s_w + 1;
    
    torch::Tensor output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    
    int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 27;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        D_out, H_out, W_out,
        k_d, k_h, k_w,
        s_d, s_h, s_w,
        p_d, p_h, p_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int k_d, int k_h, int k_w, 
                              int s_d, int s_h, int s_w, int p_d, int p_h, int p_w);
"""

# Load the CUDA extension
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
        k_d = self.avg_pool.kernel_size[0]
        k_h = self.avg_pool.kernel_size[1]
        k_w = self.avg_pool.kernel_size[2]
        s_d = self.avg_pool.stride[0] if self.avg_pool.stride else k_d
        s_h = self.avg_pool.stride[1] if self.avg_pool.stride else k_h
        s_w = self.avg_pool.stride[2] if self.avg_pool.stride else k_w
        p_d = self.avg_pool.padding[0]
        p_h = self.avg_pool.padding[1]
        p_w = self.avg_pool.padding[2]
        
        return avg_pool3d_extension.avg_pool3d_cuda(
            x, k_d, k_h, k_w, s_d, s_h, s_w, p_d, p_h, p_w
        )