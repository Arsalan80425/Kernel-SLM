import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void add_mul_kernel(const float* x, const float* y, float* out, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        out[idx] = (x[idx] + y[idx]) * y[idx];
    }
}

torch::Tensor add_mul_cuda(torch::Tensor x, torch::Tensor y) {
    auto out = torch::empty_like(x);
    int num_elements = x.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    add_mul_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), num_elements);
    return out;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc, nullptr, workspace.get(),
                   workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}

torch::Tensor instance_norm_cuda(torch::Tensor x) {
    int batch_size = x.size(0);
    int channels = x.size(1);
    int spatial_dims = x.numel() / (batch_size * channels);

    auto mean = torch::empty({channels}, x.options());
    auto inv_std = torch::empty({channels}, x.options());

    for (int i = 0; i < batch_size; ++i) {
        for (int c = 0; c < channels; ++c) {
            auto x_channel = x.narrow(0, i, 1).narrow(1, c, 1).contiguous().view({spatial_dims});
            float sum = 0.0f, sum_sq = 0.0f;
            for (int s = 0; s < spatial_dims; ++s) {
                float val = x_channel.data_ptr<float>()[s];
                sum += val;
                sum_sq += val * val;
            }
            float mean_val = sum / spatial_dims;
            float var_val = (sum_sq / spatial_dims) - (mean_val * mean_val);
            mean_val = mean_val;
            var_val = var_val + 1e-5f;
            mean_val = mean_val;
            inv_std_val = 1.0f / sqrtf(var_val);
            mean[c] = mean_val;
            inv_std[c] = inv_std_val;
        }
    }

    auto output = torch::empty_like(x);
    for (int i = 0; i < batch_size; ++i) {
        for (int c = 0; c < channels; ++c) {
            float mean_val = mean[c];
            float inv_std_val = inv_std[c];
            auto x_channel = x.narrow(0, i, 1).narrow(1, c, 1).contiguous().view({spatial_dims});
            auto output_channel = output.narrow(0, i, 1).narrow(1, c, 1).contiguous().view({spatial_dims});
            for (int s = 0; s < spatial_dims; ++s) {
                float val = x_channel.data_ptr<float>()[s];
                output_channel.data_ptr<float>()[s] = (val - mean_val) * inv_std_val;
            }
        }
    }

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor instance_norm_cuda(torch::Tensor x);
torch::Tensor add_mul_cuda(torch::Tensor x, torch::Tensor y);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'instance_norm_cuda', 'add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        x = custom_ops.linear_cuda(x, self.bmm.weight, self.bmm.bias)
        x = custom_ops.instance_norm_cuda(x)
        x = custom_ops.add_mul_cuda(x, y)
        return x