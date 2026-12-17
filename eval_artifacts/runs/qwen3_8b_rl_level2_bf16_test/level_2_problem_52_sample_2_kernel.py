import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define custom CUDA kernels for Conv2d, activation, and BatchNorm
source = """
#include <torch/extension.h>

__global__ void conv_activation_kernel(const float* input, const float* weight, const float* bias,
                                       float* output, int batch_size, int channels_in, int channels_out,
                                       int height_in, int width_in, int kernel_size, int stride,
                                       int padding, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels_out * height_in * width_in;
    if (idx >= total_elements) return;

    // Compute output indices
    int b = idx / (channels_out * height_in * width_in);
    int remaining = idx % (channels_out * height_in * width_in);
    int c_out = remaining / (height_in * width_in);
    remaining %= (height_in * width_in);
    int h_out = remaining / width_in;
    int w_out = remaining % width_in;

    // Calculate input window
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < channels_in / groups; ++c_in) {
        int input_idx = ((b * channels_in + c_in * groups + c_out % groups) * height_in * width_in) +
                        h_in_start * width_in + w_in_start;
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int h_in = h_in_start + i;
                int w_in = w_in_start + j;
                if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                    sum += input[input_idx];
                }
                input_idx += channels_in;
            }
        }
    }

    sum += bias[c_out];
    float weight_val = weight[c_out * channels_in / groups + c_in];
    float val = sum * weight_val;

    // Apply activation
    val = tanhf(softplus(val));
    output[idx] = val;
}

__global__ void batchnorm_kernel(const float* input, float* output, const float* weight,
                                 const float* bias, float* running_mean, float* running_var,
                                 float eps, float momentum, bool training) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input->numel();
    if (idx >= total_elements) return;

    float x = input[idx];
    float mean = training ? 0.0f : running_mean[idx % input->size(1)];
    float var = training ? 1.0f : running_var[idx % input->size(1)];

    float normalized = (x - mean) / sqrtf(var + eps);
    output[idx] = normalized * weight[idx % input->size(1)] + bias[idx % input->size(1)];
}

torch::Tensor conv_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int groups) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int channels_in = input.size(1);
    int channels_out = weight.size(0);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int total_elements = batch_size * channels_out * height_in * width_in;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, channels_in, channels_out,
        height_in, width_in, kernel_size, stride, padding, groups
    );

    return output;
}

torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                              torch::Tensor running_mean, torch::Tensor running_var,
                              float eps, float momentum, bool training) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    batchnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps, momentum, training
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int groups);
torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                              torch::Tensor running_mean, torch::Tensor running_var,
                              float eps, float momentum, bool training);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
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
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        groups = self.conv.groups
        
        x = custom_ops.conv_activation_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            kernel_size, 
            stride, 
            padding, 
            groups
        )
        
        x = custom_ops.batchnorm_cuda(
            x, 
            self.bn.weight, 
            self.bn.bias, 
            self.bn.running_mean, 
            self.bn.running_var, 
            self.bn.eps, 
            self.bn.momentum, 
            self.training
        )
        
        return x