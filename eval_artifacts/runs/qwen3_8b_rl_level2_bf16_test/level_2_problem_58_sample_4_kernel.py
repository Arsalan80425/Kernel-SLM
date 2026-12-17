import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations after ConvTranspose3d
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, 
                                int C, int D, int H, int W) {
    int block_idx = blockIdx.x;
    int d = block_idx / (H * W);
    int remainder = block_idx % (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int tid = threadIdx.x;
    if (tid >= C) return;

    float val = input[tid * D * H * W + d * H * W + h * W + w];

    float sum = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        sum += expf(val);
    }

    sum = warp_reduce_sum(sum);
    if (tid == 0) {
        float log_sum = logf(sum);
        float x = log_sum;
        float sig = 1.0f / (1.0f + expf(-x - 3.0f));
        float hard_swish = x * sig / 6.0f;
        hard_swish -= bias[0];
        hard_swish = fmaxf(-1.0f, fminf(hard_swish, 1.0f));
        output[d * H * W + h * W + w] = hard_swish;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int C, int D, int H, int W) {
    auto output = torch::empty({D, H, W}, input.options());
    int num_blocks = D * H * W;
    fused_ops_kernel<<<num_blocks, C>>>(
        input.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        C, D, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int C, int D, int H, int W);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        # Initialize bias with same shape as original (1,1,1,1)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        # Get fused operation parameters
        C = x.size(1)
        D, H, W = x.size(2), x.size(3), x.size(4)
        # Execute fused kernel
        x = fused_ops.fused_ops_cuda(x, self.bias, C, D, H, W)
        return x