```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernels for ConvTranspose3d, BatchNorm3d, and AvgPool3d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_batchnorm_avgpool3d_kernel(
    const float* input, const float* weight, const float* bias, const float* running_mean,
    const float* running_var, float* output, int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w, int dilation_d, int dilation_h, int dilation_w,
    float eps, int pool_size_d, int pool_size_h, int pool_size_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C * (D * stride_d + 2 * padding_d - kernel_d + dilation_d * (kernel_d - 1)) *
                               (H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                               (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1));
    if (idx >= total_output_elements) return;

    // Calculate output indices
    int n = idx / (C * (D * stride_d + 2 * padding_d - kernel_d + dilation_d * (kernel_d - 1)) *
                   (H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                   (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1)));
    int remaining = idx % (C * (D * stride_d + 2 * padding_d - kernel_d + dilation_d * (kernel_d - 1)) *
                           (H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                           (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1)));
    int c = remaining / ((D * stride_d + 2 * padding_d - kernel_d + dilation_d * (kernel_d - 1)) *
                         (H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                         (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1)));
    remaining = remaining % ((D * stride_d + 2 * padding_d - kernel_d + dilation_d * (kernel_d - 1)) *
                               (H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                               (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1)));
    int d_out = remaining / ((H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                              (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1)));
    remaining = remaining % ((H * stride_h + 2 * padding_h - kernel_h + dilation_h * (kernel_h - 1)) *
                               (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1)));
    int h_out = remaining / (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1));
    int w_out = remaining % (W * stride_w + 2 * padding_w - kernel_w + dilation_w * (kernel_w - 1));

    // Calculate input window
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // ConvTranspose3d computation
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = d_start + kd * dilation_d;
        if (id < 0 || id >= D) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = h_start + kh * dilation_h;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = w_start + kw * dilation_w;
                if (iw < 0 || iw >= W) continue;
                int input_idx = n * C * D * H * W + c * D * H * W + id * H * W + ih * W + iw;
                sum += input[input_idx] * weight[c];
            }
        }
    }

    // BatchNorm3d
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);
    sum = (sum - mean) * inv_std;
    sum += bias[c];

    // AvgPool3d
    float pool_sum = 0.0f;
    for (int pd = 0; pd < pool_size_d; ++pd) {
        int pd_start = d_out * stride_d + pd;
        if (pd_start >= D) break;
        for (int ph = 0; ph < pool_size_h; ++ph) {
            int ph_start = h_out * stride_h + ph;
            if (ph_start >= H) break;
            for (int pw = 0; pw < pool_size_w; ++pw) {
                int pw_start = w_out * stride_w + pw;
                if (pw_start >= W) break;
                int pool_idx = n * C * D * H * W + c * D * H * W + pd_start * H * W + ph_start * W + pw_start;
                pool_sum += output[pool_idx];
            }
        }
    }
    pool_sum /= (pool_size_d * pool_size_h * pool_size_w);
    output[idx] = pool_sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                            torch::Tensor running_mean, torch::Tensor running_var,
                            int kernel_size, int stride, int padding, int dilation,
                            int pool_size) {
    auto output = torch::empty({input.size(0), weight.size(0),
                               input.size(2) * stride + 2 * padding - kernel_size + dilation * (kernel_size - 1),
                               input.size(3) * stride + 2 * padding - kernel_size + dilation * (kernel_size - 1),
                               input.size(4) * stride + 2 * padding - kernel_size + dilation * (kernel_size - 1)},
                               input.options());

    int N = input.size(0);
    int C = weight.size(0);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int total_elements = N * C * output.size(2) * output.size(3) * output.size(4);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_batchnorm_avgpool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        dilation, dilation, dilation,
        1e-5f, pool_size, pool_size, pool_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                            torch::Tensor running_mean, torch::Tensor running_var,
                            int kernel_size, int stride, int padding, int dilation,
                            int pool_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride,