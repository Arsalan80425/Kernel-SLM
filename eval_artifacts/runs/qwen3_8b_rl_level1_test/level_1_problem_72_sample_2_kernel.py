import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for 3D ConvTranspose
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    if (index >= total_elements) return;

    // Calculate output indices
    int n = index / (out_channels * output_d * output_h * output_w);
    int rem = index % (out_channels * output_d * output_h * output_w);
    int c = rem / (output_d * output_h * output_w);
    rem = rem % (output_d * output_h * output_w);
    int d = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int h = rem / output_w;
    int w = rem % output_w;

    // Calculate input indices
    int input_c = c * kernel_d * kernel_h * kernel_w / groups;
    int input_d_start = d * stride_d - padding_d;
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int input_group_c = input_c + g * in_channels / groups;
        int weight_group_c = c * in_channels / groups + g;
        
        for (int kd = 0; kd < kernel_d; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= input_d_size) continue;
            
            for (int kh = 0; kh < kernel_h; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= input_h_size) continue;
                
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= input_w_size) continue;
                    
                    int input_idx = n * in_channels * input_d_size * input_h_size * input_w_size +
                                   input_group_c * input_d_size * input_h_size * input_w_size +
                                   input_d * input_h_size * input_w_size +
                                   input_h * input_w_size +
                                   input_w;
                    
                    int weight_idx = weight_group_c * kernel_d * kernel_h * kernel_w +
                                     kd * kernel_h * kernel_w +
                                     kh * kernel_w +
                                     kw;
                    
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    int output_idx = n * out_channels * output_d * output_h * output_w +
                     c * output_d * output_h * output_w +
                     d * output_h * output_w +
                     h * output_w +
                     w;

    if (bias) {
        sum += bias[c];
    }

    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    int input_n = input.size(0);
    int input_c = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int kernel_size = kernel_d * kernel_h * kernel_w;
    int stride_size = stride_d * stride_h * stride_w;
    int padding_size = padding_d * padding_h * padding_w;
    int output_padding_size = output_padding_d * output_padding_h * output_padding_w;

    int output_d = (input_d - 1) * stride_d + kernel_d - 2 * padding_d + output_padding_d;
    int output_h = (input_h - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int output_w = (input_w - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({input_n, out_channels, output_d, output_h, output_w}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input_n,
        input_c,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
);
"""

# Load CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_d, kernel_h, kernel_w = self.conv_transpose3d.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose3d.stride
        padding_d, padding_h, padding_w = self.conv_transpose3d.padding
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([])
        
        return conv_transpose3d.conv_transpose3d_cuda(
            x, self.conv_transpose3d.weight, bias,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w,
            groups
        )