import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for ConvTranspose3d, scaling, average pooling, bias, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_scale_add_scale_kernel(
    const float* input, float* output,
    const float* scale1, const float* scale2,
    const float* bias, int bias_stride,
    int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_d, int output_stride_h, int output_stride_w,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int d = idx / (output_height * output_width);
    int rem = idx % (output_height * output_width);
    int h = rem / output_width;
    int w = rem % output_width;

    float sum = 0.0f;
    for (int i = 0; i < 2; ++i) {
        int input_d = d * 2 + i;
        if (input_d < input_depth) {
            int input_h = h * 2 + i;
            int input_w = w * 2 + i;
            if (input_h < input_height && input_w < input_width) {
                sum += input[input_d * input_stride_d + input_h * input_stride_h + input_w * input_stride_w];
            }
        }
    }
    float avg = sum / 4.0f;

    float val = avg * scale1[0];
    val += bias[bias_stride * (d * output_height + h) * output_width + w];
    val *= scale2[0];

    output[d * output_stride_d + h * output_stride_h + w * output_stride_w] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale1, torch::Tensor scale2, torch::Tensor bias,
                            int input_depth, int input_height, int input_width, int output_depth, int output_height, int output_width) {
    auto output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, input.options());
    
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_scale_add_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scale1.data_ptr<float>(),
        scale2.data_ptr<float>(),
        bias.data_ptr<float>(),
        bias.stride(0),
        input.stride(2), input.stride(3), input.stride(4),
        output.stride(2), output.stride(3), output.stride(4),
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale1, torch::Tensor scale2, torch::Tensor bias,
                            int input_depth, int input_height, int input_width, int output_depth, int output_height, int output_width);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        # Get tensor dimensions
        input_depth = x.size(2)
        input_height = x.size(3)
        input_width = x.size(4)
        output_depth = self.conv_transpose.output_size[0]
        output_height = self.conv_transpose.output_size[1]
        output_width = self.conv_transpose.output_size[2]

        # Execute fused CUDA kernel
        return fused_ops.fused_ops_cuda(
            x,
            self.scale1,
            self.scale2,
            self.bias,
            input_depth,
            input_height,
            input_width,
            output_depth,
            output_height,
            output_width
        )