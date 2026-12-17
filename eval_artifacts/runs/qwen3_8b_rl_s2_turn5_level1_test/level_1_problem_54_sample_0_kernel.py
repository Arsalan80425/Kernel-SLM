import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, float* output, 
                              int N, int C, int D, int H, int W,
                              int kernel_D, int kernel_H, int kernel_W,
                              int stride_D, int stride_H, int stride_W,
                              int pad_D, int pad_H, int pad_W,
                              int dilation_D, int dilation_H, int dilation_W,
                              int out_D, int out_H, int out_W,
                              int M, int K, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M * out_D * out_H * out_W) return;

    // Decompose index into N, out_D, out_H, out_W, M
    int n = idx / (M * out_D * out_H * out_W);
    int remaining = idx % (M * out_D * out_H * out_W);
    int m = remaining / (out_D * out_H * out_W);
    remaining %= (out_D * out_H * out_W);
    int d_out = remaining / (out_H * out_W);
    remaining %= (out_H * out_W);
    int h_out = remaining / out_W;
    int w_out = remaining % out_W;

    // Calculate input window indices
    int d_start = d_out * stride_D - pad_D;
    int h_start = h_out * stride_H - pad_H;
    int w_start = w_out * stride_W - pad_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int d_in = d_start + kd * dilation_D;
        if (d_in < 0 || d_in >= D) continue;
        
        for (int kh = 0; kh < kernel_H; ++kh) {
            int h_in = h_start + kh * dilation_H;
            if (h_in < 0 || h_in >= H) continue;

            for (int kw = 0; kw < kernel_W; ++kw) {
                int w_in = w_start + kw * dilation_W;
                if (w_in < 0 || w_in >= W) continue;

                // Calculate input channel index
                int c_in = m % K;
                int c_out = m / K;
                
                sum += input[((n * C + c_in) * D + d_in) * H * W + 
                            h_in * W + w_in] * 
                       input[((c_out * L + c_in) * kernel_D + kd) * 
                            kernel_H * kernel_W + 
                            kh * kernel_W + kw];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_D, int kernel_H, int kernel_W,
                          int stride_D, int stride_H, int stride_W,
                          int pad_D, int pad_H, int pad_W,
                          int dilation_D, int dilation_H, int dilation_W) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D = sizes[2], H = sizes[3], W = sizes[4];
    int M = C / kernel_D;
    int K = kernel_D;
    int L = kernel_H * kernel_W;

    int out_D = (D + 2 * pad_D - dilation_D * (kernel_D - 1) - 1) / stride_D + 1;
    int out_H = (H + 2 * pad_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int out_W = (W + 2 * pad_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

    auto output = torch::empty({N, M, out_D, out_H, out_W}, input.options());
    int num_elements = N * M * out_D * out_H * out_W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        pad_D, pad_H, pad_W,
        dilation_D, dilation_H, dilation_W,
        out_D, out_H, out_W,
        M, K, L
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_D, int kernel_H, int kernel_W,
                          int stride_D, int stride_H, int stride_W,
                          int pad_D, int pad_H, int pad_W,
                          int dilation_D, int dilation_H, int dilation_W);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                               stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv3d.kernel_size[0]
        stride_D = self.conv3d.stride[0]
        stride_H = self.conv3d.stride[1]
        stride_W = self.conv3d.stride[2]
        pad_D = self.conv3d.padding[0]
        pad_H = self.conv3d.padding[1]
        pad_W = self.conv3d.padding[2]
        dilation_D = self.conv3d.dilation[0]
        dilation_H = self.conv3d.dilation[1]
        dilation_W = self.conv3d.dilation[2]
        return conv3d_cuda.conv3d_cuda(x, kernel_size, kernel_size, kernel_size,
                                     stride_D, stride_H, stride_W,
                                     pad_D, pad_H, pad_W,
                                     dilation_D, dilation_H, dilation_W)