import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D convolution
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int M, int C_in, int L_in,
    int C_out, int K, int S, int P,
    int L_out
) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c_out = blockIdx.z;

    if (n >= M || g >= C_out || c_out >= C_out || n < 0 || g < 0 || c_out < 0) return;

    int c_in = c_out * C_in / C_out;

    float sum = 0.0f;

    for (int i = threadIdx.x; i < L_out; i += blockDim.x) {
        int start = g * C_in + c_in;
        int end = start + K;

        for (int j = i * S - P; j < i * S - P + K; j++) {
            if (j >= 0 && j < L_in) {
                int idx = (j - P) * C_in + start;
                sum += input[idx];
            }
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[n * C_out * L_out + g * C_out * L_out + c_out * L_out + i] = sum;
    }
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding
) {
    int M = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int K = weight.size(2);

    int L_out = (L_in + 2 * padding - K) / stride + 1;

    auto output = torch::empty({M, C_out, L_out}, input.options());

    dim3 grid(M, C_out, C_out);
    dim3 block(256);

    conv1d_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C_in, L_in,
        C_out, K, stride, padding,
        L_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
conv1d_cuda = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_cuda.conv1d_cuda(x, self.conv1d.weight, self.conv1d.stride[0], self.conv1d.padding[0])