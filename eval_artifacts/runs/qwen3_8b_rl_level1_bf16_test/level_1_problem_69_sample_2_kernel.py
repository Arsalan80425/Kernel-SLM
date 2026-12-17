import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d with 1x1 kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose_1x1_kernel(
    const float* input,
    const float* weight,
    float* output,
    int B,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    // Calculate output indices
    int b = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int h_in = h_out * stride_h - padding_h;
    int w_in = w_out * stride_w - padding_w;

    // Clamp to valid input range
    h_in = max(0, min(h_in, H_in - 1));
    w_in = max(0, min(w_in, W_in - 1));

    // Get input channel index (assuming groups=1)
    int c_in = c_out % C_in;

    // Calculate output channel index (assuming groups=1)
    int c_out_idx = c_out / C_in;

    // Perform element-wise multiplication
    output[idx] = input[b * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] * weight[c_out_idx * C_in + c_in];
}

torch::Tensor conv_transpose_1x1_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (B, C_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D (C_out, C_in)");
    TORCH_CHECK(input.size(1) == weight.size(1), "Input channels must match weight's C_in");

    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);

    // Calculate output dimensions
    int H_out = (H_in - 1) * stride_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + output_padding_w;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_1x1_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H_in, W_in, C_out,
        H_out, W_out,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_1x1_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_1x1_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        # Store parameters for kernel configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        
        # Create a dummy ConvTranspose2d to preserve state dict structure
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, 
            output_padding=output_padding, dilation=dilation, 
            groups=groups, bias=bias
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters from the dummy layer
        s_h = self.conv_transpose.stride[0]
        s_w = self.conv_transpose.stride[1]
        p_h = self.conv_transpose.padding[0]
        p_w = self.conv_transpose.padding[1]
        op_h = self.conv_transpose.output_padding[0]
        op_w = self.conv_transpose.output_padding[1]
        
        # Get weight tensor (C_out, C_in)
        weight = self.conv_transpose.weight
        
        # Execute custom kernel
        return conv_transpose_cuda.conv_transpose_1x1_cuda(
            x, weight, s_h, s_w, p_h, p_w, op_h, op_w
        )