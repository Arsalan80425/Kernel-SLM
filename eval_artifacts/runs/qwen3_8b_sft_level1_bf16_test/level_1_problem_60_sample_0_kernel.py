```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose3d + Softplus
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_softplus_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_batch,
    int input_channels,
    int input_width,
    int input_height,
    int input_depth,
    int output_batch,
    int output_channels,
    int output_width,
    int output_height,
    int output_depth,
    int kernel_width,
    int kernel_height,
    int kernel_depth,
    int stride_width,
    int stride_height,
    int stride_depth,
    int padding_width,
    int padding_height,
    int padding_depth,
    int dilation_width,
    int dilation_height,
    int dilation_depth,
    int groups,
    float beta
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_batch * output_channels * output_width * output_height * output_depth) return;

    // Decompose index into output dimensions
    int n = index / (output_channels * output_width * output_height * output_depth);
    int c = (index / (output_width * output_height * output_depth)) % output_channels;
    int w = (index / (output_height * output_depth)) % output_width;
    int h = (index / output_depth) % output_height;
    int d = index % output_depth;

    // Calculate input window start positions
    int input_start_w = w * stride_width - padding_width;
    int input_start_h = h * stride_height - padding_height;
    int input_start_d = d * stride_depth - padding_depth;

    // Apply dilation
    input_start_w += (dilation_width - 1) * (w % dilation_width);
    input_start_h += (dilation_height - 1) * (h % dilation_height);
    input_start_d += (dilation_depth - 1) * (d % dilation_depth);

    float sum = 0.0f;

    // Iterate through kernel window
    for (int kw = 0; kw < kernel_width; ++kw) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kd = 0; kd < kernel_depth; ++kd) {
                int input_w = input_start_w + kw * dilation_width;
                int input_h = input_start_h + kh * dilation_height;
                int input_d = input_start_d + kd * dilation_depth;

                // Check if window is within bounds
                if (input_w < 0 || input_w >= input_width || input_h < 0 || input_h >= input_height || input_d < 0 || input_d >= input_depth) {
                    continue;
                }

                // Calculate input channel index
                int input_c = (c / groups) * input_channels / groups + (c % groups) * input_channels / groups;
                int input_offset = n * input_channels * input_width * input_height * input_depth +
                                   input_c * input_width * input_height * input_depth +
                                   input_w * input_height * input_depth +
                                   input_h * input_depth +
                                   input_d;

                sum += weight[input_c * kernel_width * kernel_height * kernel_depth + 
                              kw * kernel_height * kernel_depth + 
                              kh * kernel_depth + 
                              kd] * 
                       input[input_offset];
            }
        }
    }

    // Apply Softplus activation
    output[index] = sum > 0 ? logf(1.0f + expf(sum * beta)) : sum * beta;
}

torch::Tensor conv_transpose3d_softplus_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_width,
    int64_t stride_height,
    int64_t stride_depth,
    int64_t padding_width,
    int64_t padding_height,
    int64_t padding_depth,
    int64_t dilation_width,
    int64_t dilation_height,
    int64_t dilation_depth,
    int64_t groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D");
    
    int64_t input_batch = input.size(0);
    int64_t input_channels = input.size(1);
    int64_t input_width = input.size(2);
    int64_t input_height = input.size(3);
    int64_t input_depth = input.size(4);
    
    int64_t output_channels = weight.size(1);
    int64_t kernel_width = weight.size(2);
    int64_t kernel_height = weight.size(3);
    int64_t kernel_depth = weight.size(4);
    
    int64_t output_width = (input_width + 2 * padding_width - dilation_width * (kernel_width - 1) - 1) / stride_width + 1;
    int64_t output_height = (input_height + 2 * padding_height - dilation_height * (kernel_height - 1) - 1) / stride_height + 1;
    int64_t output_depth = (input_depth + 2 * padding_depth - dilation_depth * (kernel_depth - 1) - 1) / stride_depth + 1;
    
    auto output = torch::empty({input_batch, output_channels, output_width, output_height, output_depth}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose3d_softplus_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_width,
        input_height,
        input_depth,
        output.numel() / (output_channels * output_width * output_height * output_depth),
        output_channels,
        output_width,
        output_height,
        output_depth,
        kernel_width,
        kernel_height,
        kernel_depth,
        stride_width,
        stride_height,
        stride_depth,
        padding_width,
        padding_height,
        padding_depth,
        dilation_width,
        dilation_height,
        dilation_depth,
        groups,
        1.0f // beta parameter for Softplus
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_softplus_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_width,
    int64_t stride_height,
    int64_t stride_depth,
    int64_t padding_width,
    int64_t padding_height,
    int64_t padding_depth,
    int64_t dilation_width,
    int64_t dilation_height,
    int64_t dilation_depth,
    int64_t groups
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_softplus_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv_transpose3d_softplus_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.stride[1],
            self.conv3d.stride[2],
            self.conv3d.stride[3],
            self.conv3d.padding[1],
            self.conv3d.padding[2],
            self.conv3