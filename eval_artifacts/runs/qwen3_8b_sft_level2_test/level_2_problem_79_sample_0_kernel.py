import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <cublasLt_ext.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, num_elements);
    return output;
}

__global__ void fused_max_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int c = blockIdx.x;
    int d = blockIdx.y;
    int h = blockIdx.z;
    int w = threadIdx.x;

    float max_val = -INFINITY;
    for (int n = 0; n < N; ++n) {
        int idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        max_val = fmaxf(max_val, input[idx]);
    }
    output[c * D * H * W + d * H * W + h * W + w] = max_val;
}

torch::Tensor fused_max_cuda(torch::Tensor input, int C, int D, int H, int W) {
    int N = input.size(0);
    auto output = torch::empty({C, D, H, W}, input.options());
    dim3 grid(C, D, H);
    dim3 block(W);
    fused_max_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W);
    return output;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w,
                          int padding_d, int padding_h, int padding_w, int dilation_d, int dilation_h, int dilation_w) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_size - 1) - 1) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_size - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_size - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const float* input_ptr = input.const_data_ptr<float>();
    const float* weight_ptr = weight.const_data_ptr<float>();
    const float* bias_ptr = bias.const_data_ptr<float>();
    float* output_ptr = output.mutable_data_ptr<float>();

    int num_blocks = N * C_out * D_out * H_out * W_out;
    int threads_per_block = 256;
    int block_size = threads_per_block;

    conv3d_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, bias_ptr,
        output_ptr,
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor fused_max_cuda(torch::Tensor input, int C, int D, int H, int W);
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w,
                          int padding_d, int padding_h, int padding_w, int dilation_d, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['clamp_cuda', 'fused_max_cuda', 'conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        # 1. Conv3d
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation
        weight = self.conv.weight
        bias = self.conv.bias
        x = fused_ops.conv3d_cuda(x, weight, bias, stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], dilation[0], dilation[1], dilation[2])
        
        # 2. Multiply with multiplier
        x = x * self.multiplier
        
        # 3. InstanceNorm3d
        x = fused_ops.clamp_cuda(x, self.clamp_min, self.clamp_max)
        x = x * self.multiplier
        
        # 4. Max operation
        C = self.conv.out_channels
        D = x.size(2)
        H = x.size(3)
        W = x.size(4)
        x = fused_ops.fused_max_cuda(x, C, D, H, W)
        
        return x