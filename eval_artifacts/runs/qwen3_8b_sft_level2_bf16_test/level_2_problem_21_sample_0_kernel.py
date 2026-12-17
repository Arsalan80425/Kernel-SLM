```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_ops_kernel(const float* input, float* output, int N, int C, int H, int W, int kernel_size, float eps) {
    const int group_idx = blockIdx.x;
    const int n = group_idx / (C * H * W);
    const int c = (group_idx / (H * W)) % C;
    const int h = (group_idx / W) % H;
    const int w = group_idx % W;

    const int num_elements = N * C * H * W / 32;
    float sum = 0.0f, sum_sq = 0.0f;

    for (int offset = 0; offset < num_elements; offset += blockDim.x) {
        int idx = offset + threadIdx.x;
        if (idx < num_elements) {
            int n_idx = n * C * H * W + c * H * W + h * W + w;
            float val = input[n_idx];
            sum += val;
            sum_sq += val * val;
        }
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    float mean = sum / num_elements;
    float variance = (sum_sq / num_elements) - (mean * mean);

    for (int offset = 0; offset < num_elements; offset += blockDim.x) {
        int idx = offset + threadIdx.x;
        if (idx < num_elements) {
            int n_idx = n * C * H * W + c * H * W + h * W + w;
            float val = input[n_idx];
            float normalized = (val - mean) / sqrtf(variance + eps);
            output[n_idx] = normalized;
        }
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int num_elements = N * C * H * W / 32;
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = N * C * H * W;
    fused_ops_kernel<<<grid_size, block_size>>>(input.const_data_ptr<float>(), output.mutable_data_ptr<float>(), N, C, H, W, kernel_size, eps);
    return output;
}

torch::Tensor conv_bias_scale_sigmoid_cuda(torch::Tensor x, torch::Tensor bias, torch::Tensor scale) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int kernel_size = 3;
    int out_channels = C;
    int height_out = H - kernel_size + 1;
    int width_out = W - kernel_size + 1;

    auto output = torch::empty({N, out_channels, height_out, width_out}, x.options());

    const float *input = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    const float *scale_ptr = scale.data_ptr<float>();

    const float alpha = 1.0f;
    const float beta = 0.0f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, out_channels, kernel_size, kernel_size);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, kernel_size, in_channels, in_channels);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, out_channels, in_channels, in_channels);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    int batch_size = N;
    int M = out_channels;
    int K = kernel_size;
    int N_ = in_channels;

    cublasLtMatmul(handle, matmul_desc, input, A_desc, weight.data_ptr<float>(), B_desc, nullptr,
                   C_desc, output.data_ptr<float>(), nullptr, beta, output.data_ptr<float>(), alpha,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, float eps);
torch::Tensor conv_bias_scale_sigmoid_cuda(torch::Tensor x, torch::Tensor bias, torch::Tensor scale);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'conv_bias_scale_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)