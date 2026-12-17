import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int output_D, int output_H, int output_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_D * output_H * output_W) return;

    // Decompose index into N, C, d, h, w
    int n = idx / (C * output_D * output_H * output_W);
    int remaining = idx % (C * output_D * output_H * output_W);
    int c = remaining / (output_D * output_H * output_W);
    remaining %= (output_D * output_H * output_W);
    int d = remaining / (output_H * output_W);
    remaining %= (output_H * output_W);
    int h = remaining / output_W;
    int w = remaining % output_W;

    // Calculate input window start indices
    int input_d_start = d * stride_D - padding_D;
    int input_h_start = h * stride_H - padding_H;
    int input_w_start = w * stride_W - padding_W;

    // Compute sum over window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= D) continue;
        
        for (int kh = 0; kh < kernel_H; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= H) continue;
            
            for (int kw = 0; kw < kernel_W; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= W) continue;
                
                sum += input[c * D * H * W + input_d * H * W + input_h * W + input_w];
            }
        }
    }

    // Write average to output
    output[idx] = sum / (kernel_D * kernel_H * kernel_W);
}

torch::Tensor avg_pool3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    // Calculate output dimensions
    int output_D = (D + 2 * padding - kernel_size) / stride + 1;
    int output_H = (H + 2 * padding - kernel_size) / stride + 1;
    int output_W = (W + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, output_D, output_H, output_W}, input.options());
    
    // Launch kernel
    int num_elements = N * C * output_D * output_H * output_W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        output_D, output_H, output_W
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
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool3d_ext.avg_pool3d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding
        )