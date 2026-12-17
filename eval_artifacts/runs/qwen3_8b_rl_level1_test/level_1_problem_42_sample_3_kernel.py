import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Max Pooling 2D
source = """
#include <torch/extension.h>

__global__ void max_pool2d_kernel(const float* input, float* output, 
                                 int N, int C, int H, int W, 
                                 int kernel_size, int stride, 
                                 int padding, int dilation,
                                 int H_out, int W_out) {
    const int window_idx = blockIdx.x;
    const int window_offset = window_idx * (C * H * W);
    const float* window_input = input + window_offset;
    
    float max_val = -INFINITY;
    
    // Process elements in the window
    for (int idx = threadIdx.x; idx < kernel_size * kernel_size; idx += blockDim.x) {
        const int total_idx = idx + window_offset;
        if (total_idx < N * C * H * W) {
            max_val = fmaxf(max_val, window_input[idx]);
        }
    }
    
    // Block-wide max reduction
    const int num_warps = blockDim.x / 32;
    max_val = warp_reduce_max(max_val);
    
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    
    if (lane_id == 0) {
        shm[warp_id] = max_val;
    }
    __syncthreads();
    
    if (warp_id == 0) {
        max_val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
        max_val = warp_reduce_max(max_val);
    }
    
    if (lane_id == 0) {
        output[window_idx] = max_val;
    }
}

float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, 
                              int padding, int dilation) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    
    const int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    const int total_windows = N * C * H_out * W_out;
    const int block_size = 256;
    
    max_pool2d_kernel<<<total_windows, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride,
        padding, dilation,
        H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, 
                              int padding, int dilation);
"""

# Load the CUDA extension
max_pool2d_cuda = load_inline(
    name='max_pool2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool2d_cuda.max_pool2d_cuda(x, 
                                               self.maxpool.kernel_size[0], 
                                               self.maxpool.stride[0], 
                                               self.maxpool.padding[0], 
                                               self.maxpool.dilation[0])