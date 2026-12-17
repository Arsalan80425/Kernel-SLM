import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused Conv2d + ReLU + Bias kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__global__ void conv_relu_add_bias_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_k, int W_k,
    int H_out, int W_out,
    int stride_h, int stride_w,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int weight_stride_c_out, int weight_stride_c_in, int weight_stride_h, int weight_stride_w,
    int output_stride_n, int output_stride_c_out, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int c_in = threadIdx.y;
    if (c_in >= C_in) return;

    float max_val = -INFINITY;
    for (int h_in = h_out; h_in < h_out + H_k; ++h_in) {
        if (h_in >= H_in) continue;
        for (int w_in = w_out; w_in < w_out + W_k; ++w_in) {
            if (w_in >= W_in) continue;

            int input_idx = n * input_stride_n + c_in * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
            float val = input[input_idx];
            val *= weight[c_out * weight_stride_c_out + c_in * weight_stride_c_in + h_in * weight_stride_h + w_in * weight_stride_w];
            max_val = fmaxf(max_val, val);
        }
    }

    float sum = block_reduce_max(max_val);
    sum += bias[c_out * output_stride_c_out];

    int output_idx = n * output_stride_n + c_out * output_stride_c_out + h_out * output_stride_h + w_out * output_stride_w;
    output[output_idx] = sum;
}

torch::Tensor conv_relu_add_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride_h,
    int stride_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 3, "Bias must be 3D");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_k = kernel_size;
    int W_k = kernel_size;
    int H_out = (H_in - H_k) / stride_h + 1;
    int W_out = (W_in - W_k) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    dim3 grid(N * C_out * H_out * W_out);
    dim3 block(1, C_in);

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int weight_stride_c_out = weight.stride(0);
    int weight_stride_c_in = weight.stride(1);
    int weight_stride_h = weight.stride(2);
    int weight_stride_w = weight.stride(3);

    int output_stride_n = output.stride(0);
    int output_stride_c_out = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    conv_relu_add_bias_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_k, W_k,
        H_out, W_out,
        stride_h, stride_w,
        input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        weight_stride_c_out, weight_stride_c_in, weight_stride_h, weight_stride_w,
        output_stride_n, output_stride_c_out, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_relu_add_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
conv_relu_add = load_inline(
    name='conv_relu_add',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_relu_add_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_relu_add.conv_relu_add_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.stride[1]
        )