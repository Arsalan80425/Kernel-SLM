import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv + BatchNorm + Scaling
source = """
#include <torch/extension.h>

__global__ void conv_bn_scale_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var, float eps,
    float scaling_factor, float* output,
    int batch_size, int in_channels, int out_channels, int kernel_size,
    int H, int W, int stride, int padding, int dilation,
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * H * W;
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int n = idx / (out_channels * H * W);
    int c_out = (idx / (H * W)) % out_channels;
    int h = (idx / W) % H;
    int w = idx % W;

    // Calculate input spatial window
    int start_h = h * stride - padding;
    int start_w = w * stride - padding;
    
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int in_h = start_h + kh;
            int in_w = start_w + kw;
            if (in_h >= 0 && in_h < H && in_w >= 0 && in_w < W) {
                for (int c_in = 0; c_in < in_channels; ++c_in) {
                    int input_idx = n * in_channels * H * W + 
                                  c_in * H * W + 
                                  in_h * W + in_w;
                    sum += input[input_idx];
                }
            }
        }
    }

    float mean = running_mean[c_out];
    float var = running_var[c_out];
    float inv_std = rsqrtf(var + eps);
    float normalized = (sum - mean) * inv_std;
    output[idx] = normalized * bias[c_out] * scaling_factor;
}

torch::Tensor conv_bn_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float eps,
    float scaling_factor, int kernel_size, int stride, int padding, int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int out_channels = weight.size(0);
    
    torch::Tensor output = torch::empty_like(input);
    
    int total_elements = batch_size * out_channels * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_bn_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        scaling_factor,
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels, kernel_size,
        H, W, stride, padding, dilation,
        H * W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_bn_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float eps,
    float scaling_factor, int kernel_size, int stride, int padding, int dilation
);
"""

# Load the CUDA extension
conv_bn_scale = load_inline(
    name='conv_bn_scale',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_bn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return conv_bn_scale.conv_bn_scale_cuda(
            x,
            self.conv.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0]
        )