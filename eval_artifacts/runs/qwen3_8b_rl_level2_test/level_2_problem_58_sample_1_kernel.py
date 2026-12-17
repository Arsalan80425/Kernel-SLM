import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + logsumexp + HardSwish + bias + clamp
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, const float* bias, int input_channels, int output_channels, 
                                 int kernel_size, int stride, int padding, int batch_size, int input_depth, int input_height, int input_width, 
                                 int output_depth, int output_height, int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_depth * output_height * output_width) return;

    int n = idx / (output_depth * output_height * output_width);
    int remaining = idx % (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate input window start positions
    int in_d_start = d * stride - padding;
    int in_h_start = h * stride - padding;
    int in_w_start = w * stride - padding;

    // ConvTranspose3d calculation
    float max_val = -INFINITY;
    for(int c = 0; c < input_channels; ++c) {
        int in_d = in_d_start + c;
        int in_h = in_h_start + c;
        int in_w = in_w_start + c;
        if(in_d >= 0 && in_d < input_depth && in_h >=0 && in_h < input_height && in_w >=0 && in_w < input_width) {
            max_val = fmaxf(max_val, input[n*input_channels*input_depth*input_height*input_width + 
                                        c*input_depth*input_height*input_width + 
                                        in_d*input_height*input_width + 
                                        in_h*input_width + 
                                        in_w]);
        }
    }

    float sum_exp = 0.0f;
    for(int c = 0; c < input_channels; ++c) {
        int in_d = in_d_start + c;
        int in_h = in_h_start + c;
        int in_w = in_w_start + c;
        if(in_d >= 0 && in_d < input_depth && in_h >=0 && in_h < input_height && in_w >=0 && in_w < input_width) {
            float val = input[n*input_channels*input_depth*input_height*input_width + 
                            c*input_depth*input_height*input_width + 
                            in_d*input_height*input_width + 
                            in_h*input_width + 
                            in_w] - max_val;
            sum_exp += expf(val);
        }
    }
    float logsumexp_val = max_val + logf(sum_exp);

    // HardSwish calculation
    float x = logsumexp_val + 3.0f;
    float swish = x * (x + 6.0f) / 6.0f;
    float hardswish_val = logsumexp_val * swish;

    // Final operations
    hardswish_val -= bias[0];
    hardswish_val = fmaxf(fminf(hardswish_val, 1.0f), -1.0f);

    output[idx] = hardswish_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int input_channels, int output_channels, 
                             int kernel_size, int stride, int padding, torch::Tensor bias) {
    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - 1) * stride + kernel_size - 2 * padding;
    int output_height = (input_height - 1) * stride + kernel_size - 2 * padding;
    int output_width = (input_width - 1) * stride + kernel_size - 2 * padding;

    torch::Tensor output = torch::empty({batch_size, 1, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        padding,
        batch_size,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int input_channels, int output_channels, 
                             int kernel_size, int stride, int padding, torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # Keep original bias shape for state dict compatibility

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv_transpose.in_channels, self.conv_transpose.out_channels,
                                        self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0],
                                        self.conv_transpose.padding[0], self.bias)