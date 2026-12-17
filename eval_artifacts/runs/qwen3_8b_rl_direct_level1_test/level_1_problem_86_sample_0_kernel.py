import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused depthwise and pointwise convolutions
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    const float* depthwise_bias,
    const float* pointwise_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels;
    if (idx >= total_elements) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int h_out = (input->size(2) + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int w_out = (input->size(3) + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_offset = b * in_channels * h_out * w_out * kernel_size * kernel_size + c_in * h_out * w_out * kernel_size * kernel_size;
        int weight_offset = c_in * out_channels * kernel_size * kernel_size + c_out * kernel_size * kernel_size;
        int bias_offset = c_in * out_channels;

        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int input_idx = input_offset + (threadIdx.y + i * h_out) * w_out * kernel_size * kernel_size + (threadIdx.x + j * w_out) * kernel_size * kernel_size;
                int weight_idx = weight_offset + i * kernel_size + j;
                float val = input[input_idx] * depthwise_weights[weight_idx];
                if (has_bias) val += depthwise_bias[bias_offset];
                sum += val;
            }
        }
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0) {
        int output_offset = b * out_channels * h_out * w_out + c_out;
        output[output_offset] = sum * pointwise_weights[c_out] + (has_bias ? pointwise_bias[c_out] : 0.0f);
    }
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = pointwise_weights.size(0);
    int h_out = (input.size(2) + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int w_out = (input.size(3) + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, h_out, w_out}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        depthwise_weights.data_ptr<float>(),
        pointwise_weights.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        has_bias,
        depthwise_bias.data_ptr<float>(),
        pointwise_bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_pointwise_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.depthwise.bias if self.depthwise.bias is not None else torch.empty(0),
            self.pointwise.bias if self.pointwise.bias is not None else torch.empty(0),
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0],
            self.depthwise.dilation[0],
            self.depthwise.bias is not None or self.pointwise.bias is not None
        )