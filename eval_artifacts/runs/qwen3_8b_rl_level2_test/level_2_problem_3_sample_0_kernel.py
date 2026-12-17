import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Sum + LayerNorm + AvgPool3d + GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    const float* sum_weight,
    const float* gamma,
    const float* beta,
    float* mean,
    float* rstd,
    int N, int C, int D, int H, int W,
    int stride_d, int stride_h, int stride_w,
    int kernel_d, int kernel_h, int kernel_w,
    int pad_d, int pad_h, int pad_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int stride_d_out, int stride_h_out, int stride_w_out,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int remainder = idx % (C * D * H * W);
    int c = remainder / (D * H * W);
    remainder %= (D * H * W);
    int d = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    float val = input[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];

    // Sum operation
    val += *sum_weight;

    // LayerNorm
    float normalized = (val - *mean) / (sqrtf(*rstd) + eps) * *gamma + *beta;

    // AvgPool3d
    int pool_d_start = d * stride_d_out - pad_d;
    int pool_h_start = h * stride_h_out - pad_h;
    int pool_w_start = w * stride_w_out - pad_w;

    int pool_count = 0;
    for (int pd = pool_d_start; pd < pool_d_start + kernel_d; pd++) {
        for (int ph = pool_h_start; ph < pool_h_start + kernel_h; ph++) {
            for (int pw = pool_w_start; pw < pool_w_start + kernel_w; pw++) {
                if (pd >= 0 && pd < D && ph >= 0 && ph < H && pw >= 0 && pw < W) {
                    normalized += output[n * C * D * H * W + c * D * H * W + pd * H * W + ph * W + pw];
                    pool_count++;
                }
            }
        }
    }

    // GELU
    float gelu = normalized * 0.5f * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));

    output[idx] = gelu / pool_count;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor mean,
    torch::Tensor rstd,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    int pad_d = padding;
    int pad_h = padding;
    int pad_w = padding;

    int output_padding_d = output_padding;
    int output_padding_h = output_padding;
    int output_padding_w = output_padding;

    int D_out = (D - 1) * stride_d + kernel_d - 2 * pad_d + output_padding_d;
    int H_out = (H - 1) * stride_h + kernel_h - 2 * pad_h + output_padding_h;
    int W_out = (W - 1) * stride_w + kernel_w - 2 * pad_w + output_padding_w;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        sum_weight.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        mean.data_ptr<float>(),
        rstd.data_ptr<float>(),
        N, C, D_out, H_out, W_out,
        stride_d, stride_h, stride_w,
        kernel_d, kernel_h, kernel_w,
        pad_d, pad_h, pad_w,
        output_padding_d, output_padding_h, output_padding_w,
        stride_d, stride_h, stride_w,
        1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor mean,
    torch::Tensor rstd,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)

    def forward(self, x):
        sum_weight = self.sum_weight
        gamma = self.norm.weight
        beta = self.norm.bias
        mean = self.norm.running_mean
        rstd = self.norm.running_var
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding

        return fused_ops.fused_ops_cuda(
            x,
            sum_weight,
            gamma,
            beta,
            mean,
            rstd,
            kernel_size,
            stride,
            padding,
            output_padding
        )