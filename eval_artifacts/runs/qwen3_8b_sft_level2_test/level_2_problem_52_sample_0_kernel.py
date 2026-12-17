import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + activation + BatchNorm
source = """
#include <torch/extension.h>

__global__ void conv_activation_bn_kernel(
    const float* input,
    const float* conv_weights,
    const float* conv_bias,
    const float* bn_gamma,
    const float* bn_beta,
    const float* bn_running_mean,
    const float* bn_running_var,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    float eps,
    float* output
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    // Convolution window: 3x3
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int h_in = h_out * 2 + i;
            int w_in = w_out * 2 + j;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = c_out;
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * conv_weights[c_out * C_in * 9 + c_in * 9 + i + 3 * j];
            }
        }
    }

    // Add bias
    sum += conv_bias[c_out];

    // Activation (tanh(softplus(x)))
    float sp = log1pf(expf(sum));
    float act = tanhf(sp);

    // BatchNorm
    float inv_std = rsqrtf(bn_running_var[c_out] + eps);
    float bn_val = (act - bn_running_mean[c_out]) * inv_std * bn_gamma[c_out] + bn_beta[c_out];

    output[idx] = bn_val;
}

torch::Tensor conv_activation_bn_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    torch::Tensor bn_gamma,
    torch::Tensor bn_beta,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = conv_weights.size(0);
    int H_out = H_in / 2;
    int W_out = W_in / 2;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_activation_bn_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        conv_weights.const_data_ptr<float>(),
        conv_bias.const_data_ptr<float>(),
        bn_gamma.const_data_ptr<float>(),
        bn_beta.const_data_ptr<float>(),
        bn_running_mean.const_data_ptr<float>(),
        bn_running_var.const_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        eps,
        output.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_activation_bn_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    torch::Tensor bn_gamma,
    torch::Tensor bn_beta,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps
);
"""

# Load the CUDA extension
conv_activation_bn = load_inline(
    name='conv_activation_bn',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_activation_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        return conv_activation_bn.conv_activation_bn_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )