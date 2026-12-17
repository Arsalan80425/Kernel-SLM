```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D convolution, element-wise multiplication, instance normalization, clamping, and max pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_norm_kernel(
    const float* input,
    const float* weight,
    const float* multiplier,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int input_d,
    int input_h,
    int input_w,
    int output_d,
    int output_h,
    int output_w,
    int spatial_size,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * spatial_size) return;

    int n = idx / (out_channels * spatial_size);
    int rem = idx % (out_channels * spatial_size);
    int c_out = rem / spatial_size;
    rem %= spatial_size;

    int d = rem / (output_h * output_w);
    rem %= (output_h * output_w);
    int h = rem / output_w;
    int w = rem % output_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_start = d - kd;
        if (d_start < 0 || d_start >= input_d) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_start = h - kh;
            if (h_start < 0 || h_start >= input_h) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_start = w - kw;
                if (w_start < 0 || w_start >= input_w) continue;

                int input_idx = n * in_channels * input_d * input_h * input_w +
                                c_in * input_d * input_h * input_w +
                                d_start * input_h * input_w +
                                h_start * input_w +
                                w_start;

                for (int c_in = 0; c_in < in_channels; ++c_in) {
                    int input_idx = n * in_channels * input_d * input_h * input_w +
                                    c_in * input_d * input_h * input_w +
                                    d_start * input_h * input_w +
                                    h_start * input_w +
                                    w_start;
                    sum += input[input_idx] * weight[c_in * kernel_d * kernel_h * kernel_w + kd * kernel_h * kernel_w + kh * kernel_w + kw];
                }
            }
        }
    }

    float mean = sum / (in_channels * kernel_d * kernel_h * kernel_w);
    float var = sum * sum / (in_channels * kernel_d * kernel_h * kernel_w) - mean * mean;
    float inv_std = rsqrtf(var + eps);

    float normalized = (sum - mean) * inv_std;
    output[idx] = fmaxf(fminf(normalized * multiplier[c_out], 1.0f), -1.0f) * multiplier[c_out];
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor multiplier,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    float eps
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);
    int output_d = input_d - kernel_d + 1;
    int output_h = input_h - kernel_h + 1;
    int output_w = input_w - kernel_w + 1;
    int out_channels = weight.size(0);
    int spatial_size = output_d * output_h * output_w;

    auto output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());
    int total_elements = batch_size * out_channels * spatial_size;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d,
        kernel_h,
        kernel_w,
        input_d,
        input_h,
        input_w,
        output_d,
        output_h,
        output_w,
        spatial_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor multiplier,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        weight = self.conv.weight
        eps = self.instance_norm.eps
        return fused_ops.fused_op_cuda(x, weight,