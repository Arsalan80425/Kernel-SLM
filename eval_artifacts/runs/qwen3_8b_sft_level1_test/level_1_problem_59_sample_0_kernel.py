import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution with 3x3x1 kernel
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int depth,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width * depth;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * height * width * depth);
    int remaining = idx % (out_channels * height * width * depth);
    int c = remaining / (height * width * depth);
    remaining %= (height * width * depth);
    int h_out = remaining / (width * depth);
    remaining %= (width * depth);
    int w_out = remaining / depth;
    int d_out = remaining % depth;

    // Calculate input window start indices
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Compute sum
    float sum = 0.0f;
    for (int dh = 0; dh < dilation; dh++) {
        for (int dw = 0; dw < dilation; dw++) {
            int h_in = h_start + dh * dilation;
            int w_in = w_start + dw * dilation;
            
            if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                for (int kc = 0; kc < kernel_size; kc++) {
                    int c_in = c * kernel_size + kc;
                    if (c_in >= in_channels) break;
                    
                    int input_idx = n * in_channels * height * width * depth +
                                   c_in * height * width * depth +
                                   h_in * width * depth +
                                   w_in * depth +
                                   d_out;
                    
                    if (input_idx >= 0 && input_idx < (batch_size * in_channels * height * width * depth)) {
                        sum += input[input_idx] * weight[kc];
                    }
                }
            }
        }
    }

    // Apply bias if present
    if (has_bias) {
        sum += bias[c];
    }

    // Write output
    int output_idx = n * out_channels * height * width * depth +
                     c * height * width * depth +
                     h_out * width * depth +
                     w_out * depth +
                     d_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int depth = input.size(4);
    
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    
    // Calculate output dimensions
    int h_out = (height + 2*padding - kernel_size)/stride + 1;
    int w_out = (width + 2*padding - kernel_size)/stride + 1;
    int d_out = depth;
    
    auto output = torch::empty({batch_size, out_channels, h_out, w_out, d_out}, input.options());
    
    int total_elements = batch_size * out_channels * h_out * w_out * d_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        height,
        width,
        depth,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        bias.defined(),
        bias.const_data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load CUDA extension
conv3d_ext = load_inline(
    name='conv3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv3d.weight
        bias = self.conv3d.bias
        return conv3d_ext.conv3d_cuda(
            x,
            weight,
            bias if self.conv3d.bias is not None else torch.tensor([]),
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.dilation[0]
        )