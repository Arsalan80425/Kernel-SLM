import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused GEMM, GroupNorm, and Hardtanh
source = """
#include <torch/extension.h>

__global__ void group_norm_hardtanh_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    int num_groups, int C, int H, int W,
    float eps, float min_val, float max_val
) {
    int group_id = blockIdx.x;
    int group_size = C / num_groups;
    int elements_per_group = group_size * H * W;
    int elements_per_block = (elements_per_group + blockDim.x - 1) / blockDim.x;
    int tid = threadIdx.x;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = tid; i < elements_per_group; i += blockDim.x) {
        int c = (i / H / W) % group_size;
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;
        int input_idx = group_id * (C * H * W) + c * H * W + h * W + w;
        float val = input[input_idx];
        sum += val;
        sum_sq += val * val;
    }

    __shared__ float s_sum[1], s_sum_sq[1];
    __shared__ float s_gamma, s_beta;

    if (tid == 0) {
        s_sum[0] = sum;
        s_sum_sq[0] = sum_sq;
        s_gamma = gamma[group_id];
        s_beta = beta[group_id];
    }
    __syncthreads();

    float mean = s_sum[0] / elements_per_group;
    float var = s_sum_sq[0] / elements_per_group - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < elements_per_group; i += blockDim.x) {
        int c = (i / H / W) % group_size;
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;
        int input_idx = group_id * (C * H * W) + c * H * W + h * W + w;
        float val = input[input_idx];
        float normalized = (val - mean) * inv_std * s_gamma + s_beta;
        normalized = fmaxf(min_val, fminf(normalized, max_val));
        output[input_idx] = normalized;
    }
}

torch::Tensor group_norm_hardtanh_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
    int num_groups, float eps, float min_val, float max_val
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    auto output = torch::empty_like(input);
    int elements_per_group = C / num_groups * H * W;
    int blocks = N * num_groups;
    int threads = 256;

    group_norm_hardtanh_kernel<<<blocks, threads>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        num_groups, C, H, W,
        eps, min_val, max_val
    );
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0), K = x.size(1), N = weight.size(0);
    auto output = torch::empty({M, N}, x.options());
    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    const float alpha = 1.f, beta = 0.f;
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = at::cuda::Empty(workspace_size, torch::dtype::float32).contiguous();

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr, workspace.data_ptr<float>(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor group_norm_hardtanh_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps, float min_val, float max_val);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'group_norm_hardtanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.gemm.weight, self.gemm.bias)
        return fused_ops.group_norm_hardtanh_cuda(
            x, self.group_norm.weight, self.group_norm.bias,
            self.group_norm.num_groups, self.group_norm.eps,
            self.hardtanh.min_val, self.hardtanh.max_val
        )