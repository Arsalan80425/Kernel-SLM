import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Pooling + BatchNorm + GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose_pool_batchnorm_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_h, int output_w,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_h * output_w) return;

    // Calculate output indices
    int n = idx / (C * output_h * output_w);
    int c = (idx / (output_h * output_w)) % C;
    int oh = (idx / output_w) % output_h;
    int ow = idx % output_w;

    // Calculate input window start positions
    int ih_start = oh * stride_h - padding_h;
    int iw_start = ow * stride_w - padding_w;

    // Compute sum over kernel elements
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int ih = ih_start + kh;
            int iw = iw_start + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                sum += input[((n * C + c) * H + ih) * W + iw];
            }
        }
    }

    // Apply pooling and activation
    float pooled = sum / kernel_w;

    // BatchNorm with affine
    float inv_std = rsqrtf(running_var[c] + eps);
    float bn = (pooled - running_mean[c]) * inv_std * gamma[c] + beta[c];

    // GELU approximation
    float gelu = 0.5f * bn * (1.0f + tanhf(0.7978845608f * (bn + 0.044715f * bn * bn * bn)));

    // Write output
    output[((n * C + c) * output_h + oh) * output_w + ow] = gelu;
}

torch::Tensor conv_transpose_pool_batchnorm_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(running_mean.dim() == 1, "Running mean must be 1D");
    TORCH_CHECK(running_var.dim() == 1, "Running var must be 1D");
    TORCH_CHECK(gamma.dim() == 1, "Gamma must be 1D");
    TORCH_CHECK(beta.dim() == 1, "Beta must be 1D");

    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * C * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_batchnorm_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w,
        1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_batchnorm_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_batchnorm_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, (kernel_size_h, kernel_size_w), stride=(stride_h, stride_w), padding=(padding_h, padding_w), dilation=(dilation_h, dilation_w), groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get submodule parameters
        conv2d = self.conv2d
        kernel_h = conv2d.kernel_size[0]
        kernel_w = conv2d.kernel_size[1]
        stride_h = conv2d.stride[0]
        stride_w = conv2d.stride[1]
        padding_h = conv2d.padding[0]
        padding_w = conv2d.padding[1]
        groups = conv2d.groups
        eps = conv2d.eps
        
        # Get BN parameters
        running_mean = conv2d.running_mean
        running_var = conv2d.running_var
        gamma = conv2d.weight if conv2d.affine else torch.tensor([], device=x.device)
        beta = conv2d.bias if conv2d.affine else torch.tensor([], device=x.device)
        
        # Get activation parameters
        if isinstance(self, nn.GELU):
            activation_type = 'gelu'
        else:
            activation_type = 'relu'
        
        return conv_ext.conv_transpose_pool_batchnorm_gelu_cuda(
            x,
            conv2d.weight,
            conv2d.bias,
            running_mean,
            running_var,
            gamma,
            beta,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w
        )