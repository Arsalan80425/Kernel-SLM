import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * (H - kernel_h + 1) * (W - kernel_w + 1);
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / ((H - kernel_h + 1) * (W - kernel_w + 1));
    int remaining = idx % ((H - kernel_h + 1) * (W - kernel_w + 1));
    int h_out = remaining / (W - kernel_w + 1);
    int w_out = remaining % (W - kernel_w + 1);

    // Calculate input window start positions
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    // Sum over kernel window
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_start + kh * dilation_h;
            int w_in = w_start + kw * dilation_w;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int input_idx = n * C * H * W + 
                              (h_in * W + w_in) * C + 
                              (threadIdx.x / (W - kernel_w + 1)) * C;
                sum += input[input_idx];
            }
        }
    }

    // Write output
    int output_idx = n * C * (H - kernel_h + 1) * (W - kernel_w + 1) +
                   h_out * (W - kernel_w + 1) + w_out;
    output[output_idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(input.stride(1) == 1, "Input must be contiguous");
    
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int H_out = H - kernel_h + 1;
    int W_out = W - kernel_w + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_h, int kernel_w, 
                                    int stride_h, int stride_w, int pad_h, int pad_w,
                                    int dilation_h, int dilation_w);
"""

# Load CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h = self.kernel_size
        kernel_w = 1
        stride_h = self.stride
        stride_w = self.stride
        pad_h = self.padding
        pad_w = 0
        dilation_h = self.dilation
        dilation_w = self.dilation
        
        return depthwise_conv.depthwise_conv2d_cuda(
            x,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w
        )