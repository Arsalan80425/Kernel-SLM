import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D Max Pooling
source = """
#include <torch/extension.h>

__global__ void max_pool3d_kernel(const float* input, float* output, int N, int C, int D_in, int H_in, int W_in, 
                                  int D_out, int H_out, int W_out, int kernel_d, int kernel_h, int kernel_w, 
                                  int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, 
                                  int dilation_d, int dilation_h, int dilation_w, int ceil_mode) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    int n = idx / (C * D_out * H_out * W_out);
    int rem = idx % (C * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_start + kd * dilation_d;
        if (ceil_mode) {
            d_in = (d_in + kernel_d - 1) / dilation_d;
        }
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh * dilation_h;
            if (ceil_mode) {
                h_in = (h_in + kernel_h - 1) / dilation_h;
            }
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw * dilation_w;
                if (ceil_mode) {
                    w_in = (w_in + kernel_w - 1) / dilation_w;
                }
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C * D_in * H_in * W_in + 
                               c * D_in * H_in * W_in + 
                               d_in * H_in * W_in + 
                               h_in * W_in + 
                               w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int kernel_d = kernel_size, kernel_h = kernel_size, kernel_w = kernel_size;
    int stride_d = stride, stride_h = stride, stride_w = stride;
    int padding_d = padding, padding_h = padding, padding_w = padding;
    int dilation_d = dilation, dilation_h = dilation, dilation_w = dilation;

    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_d - 1) - kernel_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    if (ceil_mode) {
        D_out = (D_in + 2 * padding_d - dilation_d * (kernel_d - 1) - kernel_d + stride_d - 1) / stride_d + 1;
        H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h + stride_h - 1) / stride_h + 1;
        W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w + stride_w - 1) / stride_w + 1;
    }

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        N, C, D_in, H_in, W_in, 
        D_out, H_out, W_out, kernel_d, kernel_h, kernel_w, 
        stride_d, stride_h, stride_w, 
        padding_d, padding_h, padding_w, 
        dilation_d, dilation_h, dilation_w, 
        ceil_mode ? 1 : 0
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode);
"""

# Load the CUDA extension
max_pool3d_ext = load_inline(
    name='max_pool3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool3d_ext.max_pool3d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode
        )