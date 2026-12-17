import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose2d + activation and BatchNorm2d
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void conv_activation_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                      int num_output, int channels, int H_out, int W_out, 
                                      int stride_h, int stride_w, int kernel_h, int kernel_w,
                                      int stride_h_weight, int stride_w_weight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output * H_out * W_out) return;

    int n = idx / (H_out * W_out);
    int c_out = (idx / W_out) % H_out;
    int h_out = idx % H_out;
    int w_out = (idx / (H_out * W_out)) % W_out;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_out * stride_h - kh;
            int w_in = w_out * stride_w - kw;
            if (h_in >= 0 && h_in < channels && w_in >= 0 && w_in < H_out) {
                sum += input[n * channels * H_out * W_out + c_out * H_out * W_out + h_in * W_out + w_in];
            }
        }
    }

    float sp = log1pf(expf(sum));
    float tanh_sp = tanhf(sp);
    output[idx] = tanh_sp * sum + bias[c_out];
}

torch::Tensor conv_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                  int stride_h, int stride_w, int kernel_h, int kernel_w) {
    int num_output = weight.size(0);
    int channels = input.size(1);
    int H_out = input.size(2) * stride_h;
    int W_out = input.size(3) * stride_w;

    auto output = torch::empty({input.size(0), num_output, H_out, W_out}, input.options());

    int total_elements = num_output * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        num_output,
        channels,
        H_out,
        W_out,
        stride_h,
        stride_w,
        kernel_h,
        kernel_w,
        weight.stride(2),
        weight.stride(3)
    );

    return output;
}

torch::Tensor batchnorm_cuda(torch::Tensor input, float eps, c10::optional<torch::Tensor> gamma, c10::optional<torch::Tensor> beta) {
    auto output = torch::empty_like(input);
    int channels = input.size(1);
    int spatial_size = input.numel() / input.size(0) / channels;

    float* gamma_ptr = gamma ? gamma->data_ptr<float>() : nullptr;
    float* beta_ptr = beta ? beta->data_ptr<float>() : nullptr;

    #pragma omp parallel for
    for (int c = 0; c < channels; ++c) {
        float mean = 0.0f;
        float var = 0.0f;
        for (int i = 0; i < spatial_size; ++i) {
            int idx = c * spatial_size + i;
            mean += input[0][c][idx];
            var += input[0][c][idx] * input[0][c][idx];
        }
        mean /= spatial_size;
        var = (var / spatial_size) - mean * mean;
        var = std::max(var, 1e-5f);

        for (int i = 0; i < spatial_size; ++i) {
            int idx = c * spatial_size + i;
            float x = input[0][c][idx] - mean;
            float inv_std = 1.0f / sqrtf(var + eps);
            float normalized = x * inv_std;
            output[0][c][idx] = (gamma_ptr ? gamma_ptr[c] : 1.0f) * normalized + (beta_ptr ? beta_ptr[c] : 0.0f);
        }
    }
    return output;
}
"""

cpp_src = """
torch::Tensor conv_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                  int stride_h, int stride_w, int kernel_h, int kernel_w);
torch::Tensor batchnorm_cuda(torch::Tensor input, float eps, c10::optional<torch::Tensor> gamma, c10::optional<torch::Tensor> beta);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_activation_cuda', 'batchnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        stride_h = stride[0]
        stride_w = stride[1]
        kernel_h = kernel_size[0]
        kernel_w = kernel_size[1]
        return fused_ops.batchnorm_cuda(
            fused_ops.conv_activation_cuda(x, self.conv.weight, self.conv.bias, stride_h, stride_w, kernel_h, kernel_w),
            self.bn.eps,
            self.bn.weight,
            self.bn.bias
        )