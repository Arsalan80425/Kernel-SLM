import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 1x1 convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, float* output, 
                             int N, int C_in, int C_out, int H, int W, 
                             int input_stride_n, int input_stride_c, int input_stride_h, 
                             int input_stride_w, int output_stride_n, 
                             int output_stride_c, int output_stride_h, 
                             int output_stride_w, bool has_bias, const float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H * W;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * H * W);
    int remainder = idx % (C_out * H * W);
    int c_out = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Calculate input slice indices
    int c_in_start = c_out * C_in;  // Assuming weight is (C_in, C_out)
    float sum = 0.0f;

    // Compute dot product of input slice with weight
    for (int c_in = c_in_start; c_in < c_in_start + C_in; ++c_in) {
        int input_idx = n * input_stride_n + c_in * input_stride_c + h * input_stride_h + w * input_stride_w;
        sum += input[input_idx] * weight[c_in * C_out + c_out];
    }

    // Apply bias if present
    if (has_bias) sum += bias[c_out];

    // Write output
    int output_idx = n * output_stride_n + c_out * output_stride_c + h * output_stride_h + w * output_stride_w;
    output[output_idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, bool has_bias) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK((has_bias && bias.dim() == 1) || (!has_bias && bias.numel() == 0), "Bias dimensions mismatch");

    int N = input.size(0);
    int C_in = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int C_out = weight.size(1);

    auto output = torch::empty({N, C_out, H, W}, input.options());

    // Compute strides
    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);
    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int total_elements = N * C_out * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, C_out, H, W,
        input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_h, output_stride_w,
        has_bias, bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, bool has_bias);
"""

# Load the CUDA extension
conv1d_cuda = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv1d.weight
        bias = self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([], device=x.device)
        has_bias = self.conv1d.bias is not None
        return conv1d_cuda.conv1d_cuda(x, weight, bias, has_bias)