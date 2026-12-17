import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>

__global__ void scaled_dot_product_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int B, int H, int S, int D,
    int stride_Q_bs, int stride_Q_h, int stride_Q_s,
    int stride_K_bs, int stride_K_h, int stride_K_s,
    int stride_V_bs, int stride_V_h, int stride_V_s,
    int stride_Output_bs, int stride_Output_h, int stride_Output_s
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;
    int B_total = B * H;

    for (int i = tid; i < B_total; i += total_threads) {
        int b = i / H;
        int h = i % H;

        float sum = 0.0f;

        // Compute attention weights
        for (int s = 0; s < S; ++s) {
            float q = Q[b * stride_Q_bs + h * stride_Q_h + s * stride_Q_s];
            float k = K[b * stride_K_bs + h * stride_K_h + s * stride_K_s];
            sum += q * k;
        }

        // Compute attention weights (divided by sqrt(D))
        float scale = sum / sqrtf(D);

        // Apply softmax (approximate using max and exp)
        float max_val = -INFINITY;
        for (int s = 0; s < S; ++s) {
            float val = Q[b * stride_Q_bs + h * stride_Q_h + s * stride_Q_s] * K[b * stride_K_bs + h * stride_K_h + s * stride_K_s];
            max_val = fmaxf(max_val, val);
        }
        float sum_exp = 0.0f;
        for (int s = 0; s < S; ++s) {
            float val = expf(Q[b * stride_Q_bs + h * stride_Q_h + s * stride_Q_s] * K[b * stride_K_bs + h * stride_K_h + s * stride_K_s] - max_val);
            sum_exp += val;
        }
        float softmax = expf((sum - max_val) / sum_exp);

        // Compute final output
        for (int s = 0; s < S; ++s) {
            float val = Q[b * stride_Q_bs + h * stride_Q_h + s * stride_Q_s] * K[b * stride_K_bs + h * stride_K_h + s * stride_K_s];
            val = (val / sqrtf(D)) * softmax;
            output[b * stride_Output_bs + h * stride_Output_h + s * stride_Output_s] = val * V[b * stride_V_bs + h * stride_V_h + s * stride_V_s];
        }
    }
}

torch::Tensor scaled_dot_product_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float scale, float eps
) {
    auto output = torch::empty_like(Q);
    int B = Q.size(0);
    int H = Q.size(1);
    int S = Q.size(2);
    int D = Q.size(3);

    int stride_Q_bs = Q.stride(0);
    int stride_Q_h = Q.stride(1);
    int stride_Q_s = Q.stride(2);
    int stride_Q_d = Q.stride(3);

    int stride_K_bs = K.stride(0);
    int stride_K_h = K.stride(1);
    int stride_K_s = K.stride(2);
    int stride_K_d = K.stride(3);

    int stride_V_bs = V.stride(0);
    int stride_V_h = V.stride(1);
    int stride_V_s = V.stride(2);
    int stride_V_d = V.stride(3);

    int stride_Output_bs = output.stride(0);
    int stride_Output_h = output.stride(1);
    int stride_Output_s = output.stride(2);
    int stride_Output_d = output.stride(3);

    int total_threads = B * H;
    int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    scaled_dot_product_kernel<<<grid_size, block_size>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        output.data_ptr<float>(),
        B, H, S, D,
        stride_Q_bs, stride_Q_h, stride_Q_s, stride_Q_d,
        stride_K_bs, stride_K_h, stride_K_s, stride_K_d,
        stride_V_bs, stride_V_h, stride_V_s, stride_V_d,
        stride_Output_bs, stride_Output_h, stride_Output_s, stride_Output_d
    );

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale, float eps);
"""

# Load the CUDA extension
scaled_dot_cuda = load_inline(
    name='scaled_dot_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot_cuda.scaled_dot_product_cuda(Q, K, V, 1.0, 1e-6)