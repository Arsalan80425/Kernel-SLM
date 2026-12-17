import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for optimized operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void gelu_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = x * cdf;
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void avg_pool2d_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    float sum = 0.0f;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            sum += input[((n * C + c) * H + i) * W + j];
        }
    }

    sum = block_reduce_sum(sum);
    output[idx] = sum / (H * W);
}

torch::Tensor adaptive_avg_pool2d_cuda(torch::Tensor input) {
    auto sizes = input.sizes();
    int64_t N = sizes[0];
    int64_t C = sizes[1];
    int64_t H = sizes[2];
    int64_t W = sizes[3];
    auto output = torch::empty({N, C}, input.options());
    int64_t num_elements = N * C;
    const int block_size = 256;
    int64_t grid_size = (num_elements + block_size - 1) / block_size;
    avg_pool2d_kernel<<<grid_size, block_size>>>(input.const_data_ptr<float>(), output.data_ptr<float>(), N, C, H, W);
    return output;
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int kW = weight.size(2);
    int kH = weight.size(3);
    int OH = H - kH + 1;
    int OW = W - kW + 1;

    auto output = torch::empty({M, weight.size(0), OH, OW}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C_ptr = output.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = M * weight.size(0);

    conv2d_kernel<<<grid_size, block_size>>>(
        B, A, bias_ptr, C_ptr,
        M, C, OH, OW, kW, kH,
        weight.size(0), weight.size(1), weight.size(2), weight.size(3),
        H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor adaptive_avg_pool2d_cuda(torch::Tensor input);
torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda', 'adaptive_avg_pool2d_cuda', 'conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = custom_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias)
        x = custom_ops.gelu_cuda(x)
        x = custom_ops.adaptive_avg_pool2d_cuda(x)
        x = x.squeeze(-1).squeeze(-1)
        return x