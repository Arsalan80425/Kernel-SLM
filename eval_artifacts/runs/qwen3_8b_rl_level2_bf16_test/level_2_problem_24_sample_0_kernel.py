import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused min and softmax CUDA kernel
source = """
#include <torch/extension.h>

__global__ void min_softmax_kernel(const float* input, float* output, 
                                   int batch_size, int out_channels, 
                                   int D, int H, int W) {
    // Each thread block handles a (n, h, w) slice
    int n = blockIdx.x / (H * W);
    int remaining = blockIdx.x % (H * W);
    int h = remaining / W;
    int w = remaining % W;
    
    // Each thread handles a portion of the D dimension
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Find the minimum along D dimension
    float min_val = INFINITY;
    for (int d = tid; d < D; d += stride) {
        int idx = n * out_channels * D * H * W + 
                  out_channels * d * H * W + 
                  h * W + w;
        min_val = fminf(min_val, input[idx]);
    }
    
    // Block-wide reduction for min
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            min_val = fminf(min_val, __shfl_down_sync(0xffffffff, min_val, s));
        }
    }
    if (tid == 0) {
        // Store min for the entire (n, h, w) slice
        int idx = n * out_channels * H * W + h * W + w;
        output[idx] = min_val;
    }
    
    __shared__ float max_val;
    __shared__ float sum_val;
    
    // Compute max and sum for softmax
    for (int c = tid; c < out_channels; c += blockDim.x) {
        int idx = n * out_channels * H * W + c * H * W + h * W + w;
        float val = output[idx] - min_val;
        max_val = fmaxf(max_val, val);
        sum_val += expf(val);
    }
    
    // Block-wide reduction for max and sum
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, s));
            sum_val += __shfl_down_sync(0xffffffff, sum_val, s);
        }
    }
    
    if (tid == 0) {
        max_val = fmaxf(max_val, -INFINITY);
        sum_val = fmaxf(sum_val, 0.0f);
        max_val = fminf(max_val, INFINITY);
        sum_val = fminf(sum_val, INFINITY);
    }
    
    __syncthreads();
    
    // Apply softmax
    for (int c = tid; c < out_channels; c += blockDim.x) {
        int idx = n * out_channels * H * W + c * H * W + h * W + w;
        output[idx] = expf(output[idx] - min_val - max_val) / sum_val;
    }
}

torch::Tensor min_softmax_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int out_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    auto output = torch::empty({batch_size, out_channels, H, W}, input.options());
    
    int total_slices = batch_size * H * W;
    int block_size = 256;
    min_softmax_kernel<<<total_slices, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        out_channels,
        D,
        H,
        W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor min_softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.min_softmax_cuda(x)