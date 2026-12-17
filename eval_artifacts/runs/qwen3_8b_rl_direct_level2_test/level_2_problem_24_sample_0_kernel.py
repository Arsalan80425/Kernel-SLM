import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + min + softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__global__ void conv_min_softmax_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_size,
    int dim
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int c_out = blockIdx.y;
    if (c_out >= out_channels) return;

    int h_out = blockIdx.z;
    int w_out = threadIdx.x;

    if (h_out >= H_out || w_out >= W_out) return;

    int h_in_start = h_out * kernel_size;
    int w_in_start = w_out * kernel_size;

    float min_val = INFINITY;

    for (int d = 0; d < kernel_size; ++d) {
        int d_in = h_in_start + d;
        if (d_in >= D_in) break;

        for (int h = 0; h < kernel_size; ++h) {
            int h_in = h_in_start + h;
            if (h_in >= H_in) break;

            for (int w = 0; w < kernel_size; ++w) {
                int w_in = w_in_start + w;
                if (w_in >= W_in) break;

                int input_idx = b * in_channels * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                float val = input[input_idx];
                min_val = fminf(min_val, val);
            }
        }
    }

    min_val = block_reduce_min(min_val);

    float sum = 0.0f;
    for (int d = 0; d < kernel_size; ++d) {
        int d_in = h_in_start + d;
        if (d_in >= D_in) break;

        for (int h = 0; h < kernel_size; ++h) {
            int h_in = h_in_start + h;
            if (h_in >= H_in) break;

            for (int w = 0; w < kernel_size; ++w) {
                int w_in = w_in_start + w;
                if (w_in >= W_in) break;

                int input_idx = b * in_channels * D_in * H_in * W_in +
                                c_out * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                sum += expf(input[input_idx] - min_val);
            }
        }
    }

    float softmax_val = sum > 0.0f ? expf(input[input_idx] - min_val) / sum : 0.0f;

    int output_idx = b * out_channels * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = softmax_val;
}

torch::Tensor conv_min_softmax_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_size,
    int dim
) {
    int batch_size = input.size(0);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - kernel_size) / kernel_size + 1;
    int H_out = (H_in - kernel_size) / kernel_size + 1;
    int W_out = (W_in - kernel_size) / kernel_size + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    dim3 grid(batch_size, out_channels, H_out);
    dim3 block(W_out);

    conv_min_softmax_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size,
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_min_softmax_cuda(torch::Tensor input, int in_channels, int out_channels, int kernel_size, int dim);
"""

# Load the CUDA extension
conv_min_softmax = load_inline(
    name='conv_min_softmax',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_min_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        return conv_min_softmax.conv_min_softmax_cuda(
            x,
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size[0],
            self.dim
        )