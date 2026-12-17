import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU + Adaptive Average Pooling
source = """
#include <torch/extension.h>

__global__ void gelu_adaptive_pool_kernel(const float* input, float* output, int H, int W, int C, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = idx / C;
    int c = idx % C;

    if (idx >= total_elements) {
        output[idx] = 0.0f;
        return;
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int input_idx = b * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        val = 0.5f * val * (1.0f + erff(val * 0.7071067811865475f));
        sum += val;
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[idx] = shared_sum[0] / (H * W);
    } else {
        output[idx] = 0.0f;
    }
}

torch::Tensor gelu_adaptive_pool_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = batch_size * channels;

    torch::Tensor output = torch::empty({batch_size, channels}, input.options());

    int block_size = 256;
    dim3 grid(total_elements);
    dim3 block(block_size);

    gelu_adaptive_pool_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        H,
        W,
        channels,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_adaptive_pool_cuda(torch::Tensor input);
"""

# Load the CUDA extension
gelu_pool_ext = load_inline(
    name='gelu_pool_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_adaptive_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = gelu_pool_ext.gelu_adaptive_pool_cuda(x)
        return x