import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output, 
                             int batch_size, int in_channels, int out_channels, 
                             int kernel_h, int kernel_w, int stride_h, int stride_w,
                             int padding_h, int padding_w, int dilation_h, int dilation_w,
                             int groups, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    int n = idx / (out_channels * H_out * W_out);
    int oc = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int group_size = in_channels / groups;
    int input_channel_start = oc % groups * group_size;
    int weight_channel_start = oc / groups * group_size;

    float sum = 0.0f;
    for (int c = 0; c < group_size; ++c) {
        int input_h_start = h_out * stride_h - padding_h;
        int input_w_start = w_out * stride_w - padding_w;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = input_h_start + kh * dilation_h;
            if (input_h < 0 || input_h >= input_h_size) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw * dilation_w;
                if (input_w < 0 || input_w >= input_w_size) continue;

                int input_idx = ((n * in_channels + input_channel_start + c) * input_h_size + input_h) * input_w_size + input_w;
                int weight_idx = ((oc / groups) * group_size + c) * kernel_h * kernel_w + kh * kernel_w + kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, 
                          torch::Tensor bias, 
                          std::vector<int64_t> stride, 
                          std::vector<int64_t> padding, 
                          std::vector<int64_t> dilation, 
                          int groups) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h_size = input.size(2);
    int input_w_size = input.size(3);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int H_out = (input_h_size + 2 * padding[0] - dilation[0] * (kernel_h - 1) - 1) / stride[0] + 1;
    int W_out = (input_w_size + 2 * padding[1] - dilation[1] * (kernel_w - 1) - 1) / stride[1] + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        kernel_h, kernel_w,
        stride[0], stride[1],
        padding[0], padding[1],
        dilation[0], dilation[1],
        groups, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, 
                          torch::Tensor bias, 
                          std::vector<int64_t> stride, 
                          std::vector<int64_t> padding, 
                          std::vector<int64_t> dilation, 
                          int groups);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, 
                 stride: tuple = (1, 1), padding: tuple = (0, 0), 
                 dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, 
                               stride=stride, padding=padding, dilation=dilation, 
                               groups=groups, bias=bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.conv2d_cuda(
            x, 
            self.conv2d.weight, 
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], dtype=x.dtype, device=x.device),
            self.conv2d.stride,
            self.conv2d.padding,
            self.conv2d.dilation,
            self.conv2d.groups
        )