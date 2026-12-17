import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for each operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(const float* input, float* output, const float* weight, const float* bias, int batch_size, int in_channels, int out_channels, int kernel_size, int stride, int padding, int input_depth, int input_height, int input_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * input_depth * input_height * input_width) return;

    int n = idx / (out_channels * input_depth * input_height * input_width);
    int rem = idx % (out_channels * input_depth * input_height * input_width);
    int c_out = rem / (input_depth * input_height * input_width);
    rem %= (input_depth * input_height * input_width);
    int d_out = rem / (input_height * input_width);
    rem %= (input_height * input_width);
    int h_out = rem / input_width;
    int w_out = rem % input_width;

    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= input_width) continue;
                int input_idx = n * in_channels * input_depth * input_height * input_width + 
                               c_out * input_depth * input_height * input_width + 
                               d_in * input_height * input_width + 
                               h_in * input_width + 
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    int output_idx = n * out_channels * input_depth * input_height * input_width + 
                   c_out * input_depth * input_height * input_width + 
                   d_out * input_height * input_width + 
                   h_out * input_width + 
                   w_out;
    output[output_idx] = sum / (kernel_size * kernel_size * kernel_size);
}

__global__ void batch_norm3d_kernel(const float* input, float* output, const float* weight, const float* bias, const float* running_mean, const float* running_var, float eps, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float x = input[idx];
    float inv_std = rsqrtf(running_var[idx % running_var->size()] + eps);
    output[idx] = (x - running_mean[idx % running_mean->size()]) * inv_std * weight[idx % weight->size()] + bias[idx % bias->size()];
}

__global__ void avg_pool3d_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int rem = idx % (C * D * H * W);
    int c = rem / (D * H * W);
    rem %= (D * H * W);
    int d = rem / (H * W);
    rem %= (H * W);
    int h = rem / W;
    int w = rem % W;

    int output_d = d / kernel_size;
    int output_h = h / kernel_size;
    int output_w = w / kernel_size;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d + kd;
        if (d_in >= D) break;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h + kh;
            if (h_in >= H) break;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w + kw;
                if (w_in >= W) break;
                sum += input[n * C * D * H * W + c * D * H * W + d_in * H * W + h_in * W + w_in];
            }
        }
    }
    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding) {
    auto output = torch::empty({input.size(0), weight.size(0), input.size(2) * stride, input.size(3) * stride, input.size(4) * stride}, input.options());
    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.size(0),
        input.size(1),
        weight.size(0),
        kernel_size,
        stride,
        padding,
        input.size(2),
        input.size(3),
        input.size(4)
    );
    return output;
}

torch::Tensor batch_norm3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    batch_norm3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        num_elements
    );
    return output;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size) {
    auto output = torch::empty({input.size(0), input.size(1), input.size(2)/kernel_size, input.size(3)/kernel_size, input.size(4)/kernel_size}, input.options());
    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        input.size(4),
        kernel_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
torch::Tensor batch_norm3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'batch_norm3d_cuda', 'avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.weight, self.conv_transpose.bias, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0])
        x = custom_ops.batch_norm3d_cuda(x, self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.running_mean, self.batch_norm.running_var, self.batch_norm.eps)
        x = custom_ops.avg_pool3d_cuda(x, self.avg_pool1.kernel_size[0])
        x = custom_ops.avg_pool3d_cuda(x, self.avg_pool2.kernel_size[0])
        return x