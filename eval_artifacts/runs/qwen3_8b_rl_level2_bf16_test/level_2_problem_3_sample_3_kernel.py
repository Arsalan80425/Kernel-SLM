```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* sum_weight,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    const float* pool_kernel,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w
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

    // 1. ConvTranspose3d
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = d - kd - padding_d;
        if (id < 0) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = h - kh - padding_h;
            if (ih < 0) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = w - kw - padding_w;
                if (iw < 0) continue;
                if (iw >= input.size(3) || ih >= input.size(2) || id >= input.size(1)) continue;
                sum += input[n][c][id][ih][iw];
            }
        }
    }

    // 2. Add sum_weight
    sum += *sum_weight;

    // 3. LayerNorm
    float inv_std = 1.0f / sqrtf(*var + 1e-5);
    float normalized = (sum - *mean) * inv_std;

    // 4. AvgPool3d
    float pool_sum = 0.0f;
    for (int pd = 0; pd < pool_kernel[0]; ++pd) {
        int pd_total = d * stride_d + pd * output_padding_d;
        for (int ph = 0; ph < pool_kernel[1]; ++ph) {
            int ph_total = h * stride_h + ph * output_padding_h;
            for (int pw = 0; pw < pool_kernel[2]; ++pw) {
                int pw_total = w * stride_w + pw * output_padding_w;
                if (pd_total >= D || ph_total >= H || pw_total >= W) break;
                pool_sum += normalized;
            }
        }
    }
    float avg = pool_sum / (pool_kernel[0] * pool_kernel[1] * pool_kernel[2]);

    // 5. GELU
    float gelu = 0.5f * avg * (1.0f + tanhf(0.7978845608f * (avg + 0.044715f * avg * avg * avg)));

    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor mean,
    torch::Tensor var,
    torch::Tensor pool_kernel
) {
    auto output = torch::empty_like(input);

    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = pool_kernel.size(0);
    int kernel_h = pool_kernel.size(1);
    int kernel_w = pool_kernel.size(2);

    int total_elements = N * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_weight.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        mean.data_ptr<float>(),
        var.data_ptr<float>(),
        pool_kernel.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        input.stride(2), input.stride(3), input.stride(4),
        input.padding(2), input.padding(3), input.padding(4),
        output.padding(2), output.padding(3), output.padding(4)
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
    torch::Tensor var,
    torch::Tensor pool_kernel
);
"""

# Compile and load the CUDA extension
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
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride,