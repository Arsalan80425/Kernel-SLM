import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D transpose conv + leaky_relu + mul + leaky_relu + max_pool
source = """
#include <torch/extension.h>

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
    return warp_reduce_max(v);
}

__global__ void fused_transpose_conv_leaky_mul_leaky_max_kernel(
    const float* input, const float* weight, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_batch, int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float negative_slope, float multiplier_val
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    // Calculate spatial indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input spatial indices
    int id_start = d * stride_d - padding_d;
    int ih_start = h * stride_h - padding_h;
    int iw_start = w * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = id_start + kd;
        if (id < 0 || id >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = ih_start + kh;
            if (ih < 0 || ih >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = iw_start + kw;
                if (iw < 0 || iw >= input_width) continue;
                
                // Compute input channel index
                int input_c = (c * kernel_d * kernel_h * kernel_w + kd * kernel_h * kernel_w + kh * kernel_w + kw) / kernel_d;
                if (input_c < 0 || input_c >= input_channels) continue;
                
                // Compute input batch index
                int input_n = n;
                if (input_n < 0 || input_n >= input_batch) continue;
                
                // Compute input element index
                int input_idx = input_n * input_channels * input_depth * input_height * input_width +
                               input_c * input_depth * input_height * input_width +
                               id * input_height * input_width +
                               ih * input_width +
                               iw;
                
                // Apply LeakyReLU and multiply
                float val = fmaxf(input[input_idx], 0.0f) * negative_slope;
                val = val * multiplier_val;
                val = fmaxf(val, 0.0f) * negative_slope;
                
                sum += val * weight[input_c * kernel_d * kernel_h * kernel_w + kd * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    // Apply max pooling
    float max_val = block_reduce_max(sum);
    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float negative_slope
) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    
    int input_batch = input_sizes[0];
    int input_channels = input_sizes[1];
    int input_depth = input_sizes[2];
    int input_height = input_sizes[3];
    int input_width = input_sizes[4];
    
    int output_depth = (input_depth * stride_d - 2 * padding_d + output_padding_d) / kernel_d;
    int output_height = (input_height * stride_h - 2 * padding_h + output_padding_h) / kernel_h;
    int output_width = (input_width * stride_w - 2 * padding_w + output_padding_w) / kernel_w;
    
    int output_channels = input_channels;
    int output_batch = input_batch;
    
    auto output = torch::empty({output_batch, output_channels, output_depth, output_height, output_width}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_transpose_conv_leaky_mul_leaky_max_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output_batch, output_channels, output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        negative_slope, 1.0f
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, int kernel_d, int kernel_h, int kernel_w, 
                             int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                             int output_padding_d, int output_padding_h, int output_padding_w, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.max_pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        kernel_d = self.conv_transpose.kernel_size[0]
        kernel_h = self.conv_transpose.kernel_size[1]
        kernel_w = self.conv_transpose.kernel_size[2]
        stride_d = self.conv_transpose.stride[0]
        stride_h = self.conv_transpose.stride[1]
        stride_w = self.conv_transpose.stride[2]
        padding_d = self.conv_transpose.padding[0]
        padding_h = self.conv_transpose.padding[1]
        padding_w = self.conv_transpose.padding[2]
        output_padding_d = self.conv_transpose.output_padding[0]
        output_padding_h = self.conv_transpose.output_padding[1]
        output_padding_w = self.conv_transpose.output_padding[2]
        negative_slope = self.leaky_relu.negative_slope
        
        return fused_ops.fused_ops_cuda(
            x, self.conv_transpose.weight,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w,
            negative_slope
        )