import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_hardswish_groupnorm_mean_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels, int out_channels,
    int D, int H, int W, int kernel_size, int stride, int padding,
    int num_groups, int group_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_groups * group_size;
    if (idx >= total) return;

    // Decompose index into (n, g, c)
    int n = idx / (num_groups * group_size);
    int g = (idx / group_size) % num_groups;
    int c = idx % group_size;

    // Calculate input offset
    int input_offset = n * in_channels * D * H * W +
                       c * D * H * W;
    
    // Calculate output offset
    int output_offset = n * out_channels * group_size +
                        g * group_size;

    // Convolution with stride
    int total_elements = D * H * W;
    float sum = 0.0f;

    for(int d=0; d<D; d++) {
        for(int h=0; h<H; h++) {
            for(int w=0; w<W; w++) {
                int input_d = d * stride + kernel_size;
                int input_h = h * stride + kernel_size;
                int input_w = w * stride + kernel_size;
                
                if(input_d < D && input_h < H && input_w < W) {
                    int c_in = (input_offset + input_d * H * W + input_h * W + input_w) / (D * H * W);
                    
                    // Apply weight and bias
                    float val = input[input_offset + input_d * H * W + input_h * W + input_w] *
                                (weight[c_in * out_channels] + (bias ? bias[c_in] : 0.0f));
                    
                    // Apply HardSwish
                    float x = val + 3.0f;
                    val = val * fmaxf(0.0f, fminf(x, 6.0f)) / 6.0f;
                    
                    sum += val;
                }
            }
        }
    }

    // Apply GroupNorm
    int group_idx = g * group_size + c;
    float mean = sum / total_elements;
    float var = 0.0f;

    for(int d=0; d<D; d++) {
        for(int h=0; h<H; h++) {
            for(int w=0; w<W; w++) {
                int input_d = d * stride + kernel_size;
                int input_h = h * stride + kernel_size;
                int input_w = w * stride + kernel_size;
                
                if(input_d < D && input_h < H && input_w < W) {
                    int c_in = (input_offset + input_d * H * W + input_h * W + input_w) / (D * H * W);
                    float val = input[input_offset + input_d * H * W + input_h * W + input_w] *
                                (weight[c_in * out_channels] + (bias ? bias[c_in] : 0.0f));
                    
                    // Apply HardSwish
                    float x = val + 3.0f;
                    val = val * fmaxf(0.0f, fminf(x, 6.0f)) / 6.0f;
                    
                    var += (val - mean) * (val - mean);
                }
            }
        }
    }

    float std = sqrtf(var / total_elements);
    output[output_offset + g * group_size + c] = (mean - (std * 0.1f)) / (std + 1e-8);
}

torch::Tensor fused_conv_hardswish_groupnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int num_groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int out_channels = weight.size(0);
    int group_size = in_channels / num_groups;

    auto output = torch::empty({batch_size, num_groups, group_size}, input.options());

    int total_elements = batch_size * num_groups * group_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_hardswish_groupnorm_mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        D, H, W, kernel_size, stride, padding,
        num_groups, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_groupnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int num_groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_groupnorm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_hardswish_groupnorm_mean_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0],
            self.group_norm.num_groups
        )