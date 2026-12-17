import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_leaky_gelu_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float val = input[idx];
    float leaky = fmaxf(val * negative_slope, val);
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    output[idx] = leaky * gelu;
}

torch::Tensor fused_leaky_gelu_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_leaky_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}

torch::Tensor conv_mult_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int groups) {
    auto output = torch::empty({x.size(0), weight.size(0), x.size(2) / stride[0], x.size(3) / stride[1]}, x.options());
    
    auto input = x.contiguous();
    auto weight = weight.contiguous();
    auto bias = bias.contiguous();
    
    int M = input.size(0);
    int G = groups;
    int C = input.size(1) / G;
    int H = input.size(2);
    int W = input.size(3);
    int SH = stride[0];
    int SW = stride[1];
    int D = dilation[0];
    int E = dilation[1];
    int PH = padding[0];
    int PW = padding[1];
    
    int total_elements = M * weight.size(0) * output.size(2) * output.size(3);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    const float *A = weight.data_ptr<float>();
    const float *B = input.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return output;
    
    int m = idx / (weight.size(0) * output.size(2) * output.size(3));
    int remainder = idx % (weight.size(0) * output.size(2) * output.size(3));
    int g = m % G;
    int c = (m / G) * C + (remainder / (output.size(2) * output.size(3)));
    int h_out = (remainder / output.size(3)) % output.size(2);
    int w_out = remainder % output.size(3);
    
    int h_start = h_out * SH - PH + D * (h_out * SH - PH) / SH;
    int w_start = w_out * SW - PW + E * (w_out * SW - PW) / SW;
    
    float sum = 0.0f;
    for (int kh = 0; kh < weight.size(2); ++kh) {
        for (int kw = 0; kw < weight.size(3); ++kw) {
            int h_in = h_start + kh * D;
            int w_in = w_start + kw * E;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                sum += A[g * C * weight.size(2) * weight.size(3) + c * weight.size(2) * weight.size(3) + kh * weight.size(3) + kw] * B[m][g * C + c][h_in][w_in];
            }
        }
    }
    
    sum += bias_ptr[g * C];
    C[idx] = sum;
    return output;
}
"""

cpp_src = """
torch::Tensor fused_leaky_gelu_cuda(torch::Tensor input, float negative_slope);
torch::Tensor conv_mult_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int groups);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_leaky_gelu_cuda', 'conv_mult_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        x = custom_ops.conv_mult_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups
        )
        x = custom_ops.fused_leaky_gelu_cuda(x, self.leaky_relu.negative_slope)
        return x