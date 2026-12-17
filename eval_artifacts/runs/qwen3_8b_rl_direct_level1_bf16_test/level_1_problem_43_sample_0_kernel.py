import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D Max Pooling
source = """
#include <torch/extension.h>

__global__ void max_pool3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int ceil_mode
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C * (D / stride_d) * (H / stride_h) * (W / stride_w);
    if (index >= total_output_elements) return;

    // Calculate output indices
    int n = index / (C * (D / stride_d) * (H / stride_h) * (W / stride_w));
    int remaining = index % (C * (D / stride_d) * (H / stride_h) * (W / stride_w));
    int c = remaining / ((D / stride_d) * (H / stride_h) * (W / stride_w));
    remaining = remaining % ((D / stride_d) * (H / stride_h) * (W / stride_w));
    int d_out = remaining / ((H / stride_h) * (W / stride_w));
    remaining = remaining % ((H / stride_h) * (W / stride_w));
    int h_out = remaining / (W / stride_w);
    int w_out = remaining % (W / stride_w);

    // Calculate input window start indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    d_start += (dilation_d - 1) * (d_out * stride_d - padding_d) / kernel_d;
    h_start += (dilation_h - 1) * (h_out * stride_h - padding_h) / kernel_h;
    w_start += (dilation_w - 1) * (w_out * stride_w - padding_w) / kernel_w;

    // Clamp to valid input range
    d_start = max(0, min(d_start, D - kernel_d));
    h_start = max(0, min(h_start, H - kernel_h));
    w_start = max(0, min(w_start, W - kernel_w));

    // Find max in window
    float max_val = -INFINITY;
    for (int dd = 0; dd < kernel_d; ++dd) {
        int d = d_start + dd * dilation_d;
        for (int dh = 0; dh < kernel_h; ++dh) {
            int h = h_start + dh * dilation_h;
            for (int dw = 0; dw < kernel_w; ++dw) {
                int w = w_start + dw * dilation_w;
                if (d + dd < D && h + dh < H && w + dw < W) {
                    int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    int output_idx = n * C * (D / stride_d) * (H / stride_h) * (W / stride_w) +
                     c * (D / stride_d) * (H / stride_h) * (W / stride_w) +
                     d_out * (H / stride_h) * (W / stride_w) +
                     h_out * (W / stride_w) +
                     w_out;
    output[output_idx] = max_val;
}

torch::Tensor max_pool3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool ceil_mode
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    int dilation_d = dilation;
    int dilation_h = dilation;
    int dilation_w = dilation;

    int D_out = (D + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int H_out = (H + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        ceil_mode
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