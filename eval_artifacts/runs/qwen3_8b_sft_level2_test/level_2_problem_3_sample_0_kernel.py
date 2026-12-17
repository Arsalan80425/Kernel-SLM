import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for optimized operations
source = """
#include <torch/extension.h>

__global__ void fused_add_kernel(const float* input, const float* weight, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] + weight[0];
    }
}

torch::Tensor fused_add_cuda(torch::Tensor input, torch::Tensor weight) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    fused_add_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int D = x.size(4);
    int total_elements = N * C * H * W * D;

    auto output = torch::empty_like(x);
    const float eps = 1e-5f;

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    layer_norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, D,
        eps
    );

    return output;
}

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                 int N, int C, int D, int H, int W,
                                 int kernel_d, int kernel_h, int kernel_w,
                                 int stride_d, int stride_h, int stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * (D/kernel_d) * (H/kernel_h) * (W/kernel_w)) return;

    int n = idx / (C * (D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    int remainder = idx % (C * (D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    int c = remainder / ((D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    remainder %= ((D/kernel_d) * (H/kernel_h) * (W/kernel_w));
    int d_out = remainder / ((H/kernel_h) * (W/kernel_w));
    remainder %= ((H/kernel_h) * (W/kernel_w));
    int h_out = remainder / (W/kernel_w);
    int w_out = remainder % (W/kernel_w);

    int d_start = d_out * stride_d;
    int h_start = h_out * stride_h;
    int w_start = w_out * stride_w;

    float sum = 0.0f;
    for(int kd=0; kd<kernel_d; ++kd) {
        for(int kh=0; kh<kernel_h; ++kh) {
            for(int kw=0; kw<kernel_w; ++kw) {
                int d = d_start + kd;
                int h = h_start + kh;
                int w = w_start + kw;
                if(d >= D || h >= H || w >= W) continue;
                sum += input[((n * C + c) * H * W + h) * W + w];
            }
        }
    }
    output[idx] = sum / (kernel_d * kernel_h * kernel_w);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size, std::vector<int64_t> stride) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];

    int stride_d = stride[0];
    int stride_h = stride[1];
    int stride_w = stride[2];

    int out_D = (D + stride_d - kernel_d) / stride_d;
    int out_H = (H + stride_h - kernel_h) / stride_h;
    int out_W = (W + stride_w - kernel_w) / stride_w;

    auto output = torch::empty({N, C, out_D, out_H, out_W}, input.options());

    int total_elements = N * C * out_D * out_H * out_W;
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w
    );

    return output;
}

__global__ void gelu_kernel(const float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input->numel()) return;
    
    float x = input[idx];
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[idx] = x * cdf;
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>());
    return output;
}
"""

cpp_src = """
torch::Tensor fused_add_cuda(torch::Tensor input, torch::Tensor weight);
torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor avg_pool3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size, std::vector<int64_t> stride);
torch::Tensor gelu_cuda(torch::Tensor input);
"""

# Load the custom CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_add_cuda', 'layer_norm_cuda', 'avg_pool3d_cuda', 'gelu_cuda'],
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
        x = custom_ops.fused_add_cuda(x, self.sum_weight)
        x = custom_ops.layer_norm_cuda(x, self.norm.weight, self.norm.bias)
        x = custom_ops.avg_pool3d_cuda(x, self.avg_pool.kernel_size, self.avg_pool.stride)
        x = custom_ops.gelu_cuda(x)
        return x