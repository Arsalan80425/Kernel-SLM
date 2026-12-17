```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for each operation in the forward pass
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, num_elements);
    return output;
}

__global__ void group_norm_scale_kernel(const float* input, const float* scale, float* output, int N, int C, int H, int W,
                                       int group_size, float eps, int num_groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    int group_idx = (n * H + h) / num_groups;
    int c_start = group_idx * group_size;
    int c_end = c_start + group_size;

    float sum = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        sum += input[input_idx];
    }
    float mean = sum / group_size;

    sum = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        sum += (input[input_idx] - mean) * (input[input_idx] - mean);
    }
    float var = sum / group_size;
    float inv_std = rsqrtf(var + eps);

    for (int c = c_start; c < c_end; ++c) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        output[input_idx] = (input[input_idx] - mean) * inv_std * scale[c];
    }
}

torch::Tensor group_norm_scale_cuda(torch::Tensor input, torch::Tensor scale, int num_groups, float eps) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    TORCH_CHECK(C % num_groups == 0, "Number of groups must divide the number of channels");
    int group_size = C / num_groups;

    auto output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = (N * H * W + block_size - 1) / block_size;
    group_norm_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), scale.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H, W, group_size, eps, num_groups
    );
    return output;
}

__global__ void conv_transpose_kernel(const float* input, const float* weight, const float* bias,
                                      float* output, int N, int C_in, int C_out, int H_in, int W_in,
                                      int kernel_size, int stride, int padding, int output_padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    int h_in_end = h_in_start + kernel_size;
    int w_in_end = w_in_start + kernel_size;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int i = h_in_start; i < h_in_end; ++i) {
            for (int j = w_in_start; j < w_in_end; ++j) {
                if (i >= 0 && i < H_in && j >= 0 && j < W_in) {
                    int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + i * W_in + j;
                    int weight_idx = c_out * C_in * kernel_size * kernel_size + c_in * kernel_size * kernel_size + i * kernel_size + j;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }
    sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int output_padding) {
    int N = input.size(0), C_in = input.size(1), H_in = input.size(2), W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding + output_padding - stride) / stride;
    int W_out = (W_in + 2 * padding + output_padding - stride) / stride;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    const int block_size = 256;
    int grid_size = (N * C_out * H_out * W_out + block_size - 1) / block_size;
    conv_transpose_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), N, C_in, C_out, H_in, W_in, kernel_size, stride, padding, output_padding
    );
    return output;
}

torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size) {
    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    int H_out = H / kernel_size;
    int W_out = W / kernel_size;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    const int block_size = 256;
    int grid_size = (N * C * H_out * W_out + block_size - 1) / block_size;
    max_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W, kernel_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor group_norm_scale_cuda(torch::Tensor input, torch::Tensor scale, int num_groups, float eps);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'clamp_cuda',
        'group_norm_scale_cuda',
        'conv_transpose_cuda',
        'max_pool2d_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=2, padding=1, output_padding=1)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = custom_ops.conv_transpose_cuda(
            x, self.conv.weight