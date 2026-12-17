import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D max pooling
source = """
#include <torch/extension.h>

__global__ void maxpool3d_kernel(const float* input, float* output, 
                                int N, int C, int D_in, int H_in, int W_in,
                                int D_out, int H_out, int W_out,
                                int kernel_d, int kernel_h, int kernel_w,
                                int stride_d, int stride_h, int stride_w,
                                int padding_d, int padding_h, int padding_w,
                                int dilation_d, int dilation_h, int dilation_w,
                                bool ceil_mode) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C * D_out * H_out * W_out;
    if (idx >= total_elements) return;
    
    // Decompose index into output dimensions
    int n = idx / (C * D_out * H_out * W_out);
    int rem = idx % (C * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;
    
    // Apply dilation
    d_start += (d_out - 1) * dilation_d;
    h_start += (h_out - 1) * dilation_h;
    w_start += (w_out - 1) * dilation_w;

    // Calculate window end positions
    int d_end = d_start + kernel_d - 1;
    int h_end = h_start + kernel_h - 1;
    int w_end = w_start + kernel_w - 1;
    
    // Apply ceil_mode if needed
    if (ceil_mode) {
        d_start = d_out * stride_d - padding_d;
        h_start = h_out * stride_h - padding_h;
        w_start = w_out * stride_w - padding_w;
        d_end = d_start + kernel_d - 1;
        h_end = h_start + kernel_h - 1;
        w_end = w_start + kernel_w - 1;
    }

    // Clamp window to valid input range
    d_start = max(d_start, 0);
    h_start = max(h_start, 0);
    w_start = max(w_start, 0);
    d_end = min(d_end, D_in - 1);
    h_end = min(h_end, H_in - 1);
    w_end = min(w_end, W_in - 1);

    // Find maximum value in window
    float max_val = -INFINITY;
    for (int dd = d_start; dd <= d_end; ++dd) {
        for (int hh = h_start; hh <= h_end; ++hh) {
            for (int ww = w_start; ww <= w_end; ++ww) {
                int input_idx = n * C * D_in * H_in * W_in +
                              c * D_in * H_in * W_in +
                              dd * H_in * W_in +
                              hh * W_in +
                              ww;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Write output
    int output_idx = n * C * D_out * H_out * W_out +
                   c * D_out * H_out * W_out +
                   d_out * H_out * W_out +
                   h_out * W_out +
                   w_out;
    output[output_idx] = max_val;
}

torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int D_out = (ceil_mode ? (D_in + stride - padding - dilation) / stride : (D_in + 2*padding - dilation*(kernel_size-1) -1) / stride +1);
    int H_out = (ceil_mode ? (H_in + stride - padding - dilation) / stride : (H_in + 2*padding - dilation*(kernel_size-1) -1) / stride +1);
    int W_out = (ceil_mode ? (W_in + stride - padding - dilation) / stride : (W_in + 2*padding - dilation*(kernel_size-1) -1) / stride +1);

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    
    const int kernel_size_3d = kernel_size;
    const int stride_3d = stride;
    const int padding_3d = padding;
    const int dilation_3d = dilation;
    
    const int block_size = 256;
    const int grid_size = (N * C * D_out * H_out * W_out + block_size - 1) / block_size;
    
    maxpool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size_3d, kernel_size_3d, kernel_size_3d,
        stride_3d, stride_3d, stride_3d,
        padding_3d, padding_3d, padding_3d,
        dilation_3d, dilation_3d, dilation_3d,
        ceil_mode
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode);
"""

# Load the CUDA extension
maxpool3d_ext = load_inline(
    name='maxpool3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool3d_ext.maxpool3d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode
        )