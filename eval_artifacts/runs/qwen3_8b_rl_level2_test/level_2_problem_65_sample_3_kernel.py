import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv + AvgPool + Sigmoid + Sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_avgpool_sigmoid_sum_kernel(
    const float* input, float* output,
    int in_channels, int out_channels,
    int H, int W, int kernel_size,
    int pool_kernel_size,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= output.size(0)) return;

    int output_h = H / pool_kernel_size;
    int output_w = W / pool_kernel_size;

    for (int c_out = threadIdx.x; c_out < out_channels; c_out += blockDim.x) {
        float sum = 0.0f;

        // Compute convolution output position (i,j) for current channel
        int i = threadIdx.y;
        int j = threadIdx.z;
        if (i >= output_h || j >= output_w) continue;

        // Compute input window start positions
        int input_i_start = i * pool_kernel_size;
        int input_j_start = j * pool_kernel_size;

        // Apply convolution
        for (int ci = 0; ci < in_channels; ++ci) {
            for (int di = 0; di < kernel_size; ++di) {
                for (int dj = 0; dj < kernel_size; ++dj) {
                    int input_i = input_i_start + di;
                    int input_j = input_j_start + dj;

                    if (input_i >= H || input_j >= W) continue;

                    int input_idx = batch_idx * input_stride_n +
                                   ci * input_stride_c +
                                   input_i * input_stride_h +
                                   input_j * input_stride_w;

                    sum += input[input_idx];
                }
            }
        }

        // Apply average pooling and sigmoid
        sum /= (kernel_size * kernel_size);
        sum = 1.0f / (1.0f + expf(-sum));

        // Write to output
        int output_idx = batch_idx * output_stride_n +
                         c_out * output_stride_c +
                         i * output_stride_h +
                         j * output_stride_w;

        output[output_idx] = sum;
    }
}

torch::Tensor fused_conv_avgpool_sigmoid_sum_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_size,
    int pool_kernel_size
) {
    int batch_size = input.size(0);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({batch_size, out_channels, H/pool_kernel_size, W/pool_kernel_size}, input.options());

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    dim3 grid(batch_size);
    dim3 block(256, 16, 1); // 16x16 threads per block for output H/W

    fused_conv_avgpool_sigmoid_sum_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        H,
        W,
        kernel_size,
        pool_kernel_size,
        input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avgpool_sigmoid_sum_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_size,
    int pool_kernel_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avgpool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avgpool_sigmoid_sum_cuda(
            x,
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size[0],
            self.avg_pool.kernel_size[0]
        )