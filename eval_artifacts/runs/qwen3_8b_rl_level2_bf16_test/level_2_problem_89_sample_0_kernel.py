```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <cublasLt_ext.h>
#include <cudnn.h>

__global__ void softmax_sub_swish_max_kernel(const float* input, const float* subtract, float* output, 
                                            int B, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D * H * W) return;

    int b = idx / (D * H * W);
    int remaining = idx % (D * H * W);
    int d = remaining / (H * W);
    remaining %= (H * W);
    int h = remaining / W;
    int w = remaining % W;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = b * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = b * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        sum += expf(input[input_idx] - max_val);
    }
    float inv_sum = 1.0f / sum;

    for (int c = 0; c < C; ++c) {
        int input_idx = b * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        float val = expf(input[input_idx] - max_val) * inv_sum;
        val = val - subtract[c];
        val = val * __fdividef(1.0f + tanhf(val), 2.0f);
        output[c * B * D * H * W + b * D * H * W + d * H * W + h * W + w] = val;
    }
}

torch::Tensor softmax_sub_swish_max_cuda(torch::Tensor input, torch::Tensor subtract) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({C, B, D, H, W}, input.options());
    int total_elements = B * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    softmax_sub_swish_max_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        subtract.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, D, H, W
    );

    return output;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding) {
    int batch_size = x.size(0);
    int in_channels = x.size(1);
    int input_depth = x.size(2);
    int input_height = x.size(3);
    int input_width = x.size(4);

    int kernel_depth = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_width = weight.size(4);

    int output_depth = (input_depth + 2 * padding[0] - kernel_depth + output_padding[0]) / stride[0] + 1;
    int output_height = (input_height + 2 * padding[1] - kernel_height + output_padding[1]) / stride[1] + 1;
    int output_width = (input_width + 2 * padding[2] - kernel_width + output_padding[2]) / stride[2] + 1;

    auto output = torch::empty({batch_size, weight.size(0), output_depth, output_height, output_width}, x.options());

    const float* input_ptr = x.const_data_ptr<float>();
    const float* weight_ptr = weight.const_data_ptr<float>();
    float* output_ptr = output.mutable_data_ptr<float>();

    int num_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input_ptr, weight_ptr,
        input_depth, input_height, input_width,
        kernel_depth, kernel_height, kernel_width,
        output_depth, output_height, output_width,
        padding[0], padding[1], padding[2],
        output_padding[0], output_padding[1], output_padding[2],
        stride[0], stride[1], stride[2],
        batch_size, in_channels, weight.size(0),
        output_ptr
    );

    return output;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int depth = input.size(2);
    int height = input.size(3);
    int width = input.size(4);

    int out_depth = (depth + 2 * padding[0] - kernel_size[0]) / stride[0] + 1;
    int out_height = (height + 2 * padding[1] - kernel_size[1]) / stride[1] + 1;
    int out_width = (width + 2 * padding[2] - kernel_size[2]) / stride[2] + 1;

    auto output = torch::empty({batch_size, channels, out_depth, out_height, out_width}, input.options());

    const float* input_ptr = input.const_data_ptr<float>();
    float* output_ptr = output.mutable_data_ptr<float>();

    int num_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input_ptr, output_ptr,
        depth, height, width,
        kernel_size[0], kernel_size[1], kernel_size[2],
        padding[0], padding[1], padding[2],
        stride[0], stride[1], stride[2],
        batch_size, channels,
        out_depth, out_height, out_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor softmax_sub_swish_max_cuda(torch::Tensor input, torch::Tensor subtract);
torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding);
torch::Tensor max_pool3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'softmax_sub_swish_max_cuda',
        'conv_transpose3d_cuda',
        'max_pool3d_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Maintain original attributes

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.weight, self.conv_transpose.stride, self.conv_transpose.padding, self.conv_transpose.output_padding)
        x = custom_ops.max_pool3d_cuda(x, self.max_pool.kernel_size, self.max_pool.stride, self.max_pool.padding)
        return custom_ops.softmax_sub_swish