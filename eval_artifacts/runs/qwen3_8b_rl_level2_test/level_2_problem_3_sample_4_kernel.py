import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDAMathCompat.h>

__global__ void fused_add_norm_kernel(const float* input, float sum_weight, float* output, int num_elements, float eps, const float* weight, const float* bias, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int N = num_elements / (C * 16 * 32 * 32);
    int c = (idx / (16 * 32 * 32)) % C;

    float mean = 0.0f, var = 0.0f;
    for(int d=0; d<16; ++d) {
        for(int h=0; h<32; ++h) {
            for(int w=0; w<32; ++w) {
                int pos = idx + d*(32*32) + h*32 + w;
                float val = input[pos];
                mean += val;
                var += val * val;
            }
        }
    }

    mean /= (16*32*32);
    var = (var / (16*32*32)) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    for(int d=0; d<16; ++d) {
        for(int h=0; h<32; ++h) {
            for(int w=0; w<32; ++w) {
                int pos = idx + d*(32*32) + h*32 + w;
                float val = input[pos] + sum_weight;
                val = (val * inv_std * weight[c]) + bias[c];
                output[pos] = val;
            }
        }
    }
}

__global__ void avg_pool3d_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int kernel_d, int kernel_h, int kernel_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * (D/kernel_d) * (H/kernel_h) * (W/kernel_w)) return;

    int n = idx / (C * (D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    int remainder = idx % (C * (D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    int c = remainder / ((D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    remainder %= (D/kernel_d) * (H/kernel_h) * (W/kernel_w);
    int d = remainder / ((H/kernel_h) * (W/kernel_w));
    remainder %= (H/kernel_h) * (W/kernel_w);
    int h = remainder / (W/kernel_w);
    int w = remainder % (W/kernel_w);

    float sum = 0.0f;
    for(int kd=0; kd<kernel_d; ++kd) {
        for(int kh=0; kh<kernel_h; ++kh) {
            for(int kw=0; kw<kernel_w; ++kw) {
                int input_d = d + kd;
                int input_h = h + kh;
                int input_w = w + kw;
                sum += input[input_d*H*W + input_h*W + input_w];
            }
        }
    }
    output[n*C*(d)*(h)*(w)] = sum / (kernel_d * kernel_h * kernel_w);
}

__global__ void gelu_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    float x = input[idx];
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[idx] = x * cdf;
}

torch::Tensor fused_add_norm_cuda(torch::Tensor input, float sum_weight, torch::Tensor weight, torch::Tensor bias, float eps) {
    int num_elements = input.numel();
    auto output = torch::empty_like(input);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int kernel_d = D / 16;
    int kernel_h = H / 32;
    int kernel_w = W / 32;

    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    fused_add_norm_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        sum_weight,
        output.data_ptr<float>(),
        num_elements,
        eps,
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        C
    );

    return output;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];

    auto output = torch::empty({N, C, D/kernel_d, H/kernel_h, W/kernel_w}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w
    );

    return output;
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int num_elements = input.numel();
    auto output = torch::empty_like(input);
    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_add_norm_cuda(torch::Tensor input, float sum_weight, torch::Tensor weight, torch::Tensor bias, float eps);
torch::Tensor avg_pool3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size);
torch::Tensor gelu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_add_norm_cuda', 'avg_pool3d_cuda', 'gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = custom_ops.fused_add_norm_cuda(x, self.sum_weight.item(), self.norm.weight, self.norm.bias, self.norm.eps)
        x = custom_ops.avg_pool3d_cuda(x, list(self.avg_pool.kernel_size))
        x = custom_ops.gelu_cuda(x)
        return x