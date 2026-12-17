import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for the custom model
@triton.jit
def model_kernel(x, scaling_factor, out, batch_size, input_size, hidden_size, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    block_size = tl.num_elements(0)
    offset = pid * block_size
    mask = tl.arange(0, block_size) < block_size

    # Load input
    x_block = tl.load(x + offset, mask=mask, other=0.0)
    x_block = x_block.to(tl.float32)

    # Compute sigmoid
    x_block = tl.sigmoid(x_block)

    # Apply scaling factor
    x_block = x_block * scaling_factor

    # Add original x (we assume original x is the same as x_block before sigmoid)
    x_block = x_block + x_block

    # Store output
    tl.store(out + offset, x_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scaling_factor = scaling_factor
        self.register_buffer('dummy', torch.tensor(0.0))  # dummy buffer for parameter tracking

    def forward(self, x):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        hidden_size = self.hidden_size

        # Ensure input is BF16
        x = x.to(torch.bfloat16)
        out = torch.empty_like(x)

        # Launch Triton kernel
        grid = (triton.cdiv(input_size, 128),)
        model_kernel[grid](x, torch.tensor(self.scaling_factor, dtype=torch.float32), out, batch_size, input_size, hidden_size, 128)

        return out.to(x.dtype)