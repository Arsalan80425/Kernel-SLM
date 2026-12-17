import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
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
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(val);
}

__global__ void fused_ops_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float scaling_factor,
    float* output,
    int B, int C, int D, int H, int W,
    int input_stride_b, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_b, int output_stride_c, int output_stride_h, int output_stride_w
) {
    const int bc_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = bc_idx / C;
    const int c = bc_idx % C;
    
    if (b >= B || c >= C) return;

    const int d_in = D + 2*padding - kernel_size + stride;
    const int h_in = H + 2*padding - kernel_size + stride;
    const int w_in = W + 2*padding - kernel_size + stride;

    float sum_val = 0.0f;
    for (int d = 0; d < kernel_size; ++d) {
        const int d_start = d_in * stride - padding;
        const int d_end = d_start + kernel_size;
        for (int h = 0; h < kernel_size; ++h) {
            const int h_start = h_in * stride - padding;
            const int h_end = h_start + kernel_size;
            for (int w = 0; w < kernel_size; ++w) {
                const int w_start = w_in * stride - padding;
                const int w_end = w_start + kernel_size;
                
                const int d_in_idx = d_start + d;
                const int h_in_idx = h_start + h;
                const int w_in_idx = w_start + w;
                
                const int input_offset = b * input_stride_b + c * input_stride_c + 
                                       d_in_idx * input_stride_d + h_in_idx * input_stride_h + 
                                       w_in_idx * input_stride_w;
                sum_val += input[input_offset];
            }
        }
    }

    const float mean_val = block_reduce_sum(sum_val) / (kernel_size * kernel_size * kernel_size);
    const float sum_bias = mean_val + bias[c];
    const float max_val = block_reduce_sum(sum_bias);
    const float sum_exp = block_reduce_sum(expf(sum_bias - max_val));
    const float softmax_val = expf(sum_bias - max_val) / sum_exp;
    const float tanh_val = tanhf(softmax_val * scaling_factor);
    
    const int output_offset = b * output_stride_b + c * output_stride_c + 
                            H * output_stride_h + W * output_stride_w;
    output[output_offset] = tanh_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding,
    int input_stride_b, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_b, int output_stride_c, int output_stride_h, int output_stride_w
) {
    const int B = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    
    const int total_bc = B * C;
    const int block_size = 256;
    const int grid_size = (total_bc + block_size - 1) / block_size;
    
    auto output = torch::empty({B, C, 1, H, W}, input.options());
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        B, C, D, H, W,
        input_stride_b, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        output_stride_b, output_stride_c, output_stride_h, output_stride_w
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding,
    int input_stride_b, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_b, int output_stride_c, int output_stride_h, int output_stride_w
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Get input dimensions
        B, C_in, D, H, W = x.shape
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        
        # Calculate output dimensions
        D_out = D * stride - 2 * padding
        H_out = H * stride - 2 * padding
        W_out = W * stride - 2 * padding
        
        # Get input strides
        input_stride_b = x.stride(0)
        input_stride_c = x.stride(1)
        input_stride_d = x.stride(2)
        input_stride_h = x.stride(3)
        input_stride_w = x.stride(4)
        
        # Get output strides
        output_stride_b = 1
        output_stride_c = D_out * H_out * W_out
        output_stride_h = W_out
        output_stride_w = 1
        
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.scaling_factor,
            kernel_size,
            stride,
            padding,
            input_stride_b, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
            output_stride_b, output_stride_c, output_stride_h, output_stride_w
        )