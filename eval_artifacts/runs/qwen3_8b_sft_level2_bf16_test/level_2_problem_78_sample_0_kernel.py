import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused transposed conv + pooling + sum
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void conv_transpose_max_pool_sum_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int input_depth, int input_height, int input_width,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_depth, int output_height, int output_width,
    int pool1_kernel_d, int pool1_kernel_h, int pool1_kernel_w,
    int pool2_kernel_d, int pool2_kernel_h, int pool2_kernel_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int b = idx / (out_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % out_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input start positions for transposed conv
    int id_start = d * stride_d - padding_d;
    int ih_start = h * stride_h - padding_h;
    int iw_start = w * stride_w - padding_w;

    float sum_val = 0.0f;

    // 3D loop over input kernel positions
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int id_in = id_start + kd;
                int ih_in = ih_start + kh;
                int iw_in = iw_start + kw;

                // Check if input position is valid
                if (id_in >= 0 && id_in < input_depth &&
                    ih_in >= 0 && ih_in < input_height &&
                    iw_in >= 0 && iw_in < input_width) {
                    
                    // Apply pooling
                    int pool1_d_start = (id_in / pool1_kernel_d) * pool1_kernel_d;
                    int pool1_h_start = (ih_in / pool1_kernel_h) * pool1_kernel_h;
                    int pool1_w_start = (iw_in / pool1_kernel_w) * pool1_kernel_w;

                    int pool1_d_end = pool1_d_start + pool1_kernel_d;
                    int pool1_h_end = pool1_h_start + pool1_kernel_h;
                    int pool1_w_end = pool1_w_start + pool1_kernel_w;

                    int pool2_d_start = (pool1_d_start / pool2_kernel_d) * pool2_kernel_d;
                    int pool2_h_start = (pool1_h_start / pool2_kernel_h) * pool2_kernel_h;
                    int pool2_w_start = (pool1_w_start / pool2_kernel_w) * pool2_kernel_w;

                    int pool2_d_end = pool2_d_start + pool2_kernel_d;
                    int pool2_h_end = pool2_h_start + pool2_kernel_h;
                    int pool2_w_end = pool2_w_start + pool2_kernel_w;

                    // Find max in pool2 window
                    float max_val = -INFINITY;
                    for (int pd = pool2_d_start; pd < pool2_d_end; ++pd) {
                        for (int ph = pool2_h_start; ph < pool2_h_end; ++ph) {
                            for (int pw = pool2_w_start; pw < pool2_w_end; ++pw) {
                                if (pd < input_depth && ph < input_height && pw < input_width) {
                                    max_val = fmaxf(max_val, input[b * in_channels * input_depth * input_height * input_width 
                                        + c * input_depth * input_height * input_width 
                                        + pd * input_height * input_width 
                                        + ph * input_width 
                                        + pw]);
                                }
                            }
                        }
                    }

                    sum_val += max_val;
                }
            }
        }
    }

    output[idx] = sum_val;
}

torch::Tensor conv_transpose_max_pool_sum_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int pool1_kernel_d, int pool1_kernel_h, int pool1_kernel_w,
    int pool2_kernel_d, int pool2_kernel_h, int pool2_kernel_w
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, 1, output_depth, output_height, output_width}, input.options());
    
    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_max_pool_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        input_depth, input_height, input_width,
        in_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_depth, output_height, output_width,
        pool1_kernel_d, pool1_kernel_h, pool1_kernel_w,
        pool2_kernel_d, pool2_kernel_h, pool2_kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_max_pool_sum_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
    int pool1_kernel_d, int pool1_kernel_h, int pool1_kernel_w,
    int pool2_kernel_d, int pool2_kernel_h, int pool2_kernel_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_max_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        return fused_ops.conv_transpose_max_pool_sum_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.stride[2],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.padding[2],
            self.max_pool1.kernel_size[0],
            self.max_pool1.kernel_size[1],
            self.max_pool1.kernel_size[2],
            self.max_pool2.kernel_size[0],
            self.max_pool2.kernel_size[1],
            self.max_pool2.kernel_size[2]
        )