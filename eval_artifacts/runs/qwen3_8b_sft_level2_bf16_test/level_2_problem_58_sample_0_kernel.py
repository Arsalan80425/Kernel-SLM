import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, 
                                 int N, int C, int D, int H, int W,
                                 int C_out, int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input spatial positions
    int d_start = d_out * stride[0] - padding[0];
    int h_start = h_out * stride[1] - padding[1];
    int w_start = w_out * stride[2] - padding[2];

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        int d_in = d_start + c_in * kernel_size[0];
        int h_in = h_start + c_in * kernel_size[1];
        int w_in = w_start + c_in * kernel_size[2];
        
        if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
            sum += input[n * C * D * H * W + c_in * D * H * W + d_in * H * W + h_in * W + w_in];
        }
    }

    // Warp-level reduction
    float warp_sum = warp_reduce_sum(sum);
    
    // Block-level reduction
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;
    
    if (lane == 0) {
        shared[wid] = warp_sum;
    }
    __syncthreads();
    
    if (wid == 0) {
        warp_sum = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
        warp_sum = warp_reduce_sum(warp_sum);
    }
    
    float max_val = warp_sum;
    if (wid == 0) {
        shared[0] = max_val;
    }
    __syncthreads();
    max_val = (threadIdx.x == 0) ? shared[0] : -INFINITY;
    
    float sum_exp = warp_reduce_sum(expf(warp_sum - max_val));
    float log_sum_exp = max_val + logf(sum_exp);

    // Apply HardSwish and clamp
    float x = log_sum_exp;
    float hard_swish = x * fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f;
    hard_swish -= bias[0];
    hard_swish = fmaxf(fminf(hard_swish, 1.0f), -1.0f);
    
    output[idx] = hard_swish;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, 
                            int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    int C_out = C * kernel_size;
    int D_out = (D + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D, H, W, C_out, D_out, H_out, W_out,
        kernel_size, stride, padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, 
                            int kernel_size, int stride, int padding);
"""

# Load CUDA extension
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
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, 
                                                stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        return fused_ops.fused_ops_cuda(x, self.bias, kernel_size, stride, padding)