"""
Constraint-Satisfying Random PyTorch Computation DAG Composer (DRTriton-inspired).

Procedurally synthesizes valid 2-to-6-node PyTorch operator DAGs over symbolic shapes
`(B, C, H, W)` or `(B, M, K)` while strictly tracking tensor rank & axis constraints
so every emitted `Model(nn.Module)` executes cleanly in both `fp32` and `bf16` and
has an independent odd-perturbed `dynamic_shape_code` counterpart.
"""

from __future__ import annotations

import random


def _rand_odd(rng: random.Random, base: int) -> int:
    return base + rng.choice([0, 3, 5, 7, 11])


def compose_random_dag(rng: random.Random, idx: int, precision: str = "fp32") -> tuple[str, str, str, int]:
    """Return `(summary, reference_code, dynamic_shape_code, difficulty)`."""
    mode = rng.choice(["2d_tensor_dag", "3d_seq_dag", "4d_spatial_dag"])

    if mode == "2d_tensor_dag":
        m = _rand_odd(rng, rng.choice([64, 128, 192, 256]))
        k = rng.choice([128, 256, 384, 512])
        n = _rand_odd(rng, rng.choice([128, 256, 384]))
        jm, jk, jn = m + 13, k, n + 11

        init_lines: list[str] = [
            "    def __init__(self, in_features: int, hidden: int) -> None:",
            "        super().__init__()",
            "        self.w = nn.Parameter(torch.randn(in_features, hidden) * (in_features ** -0.5))",
            "        self.bias = nn.Parameter(torch.zeros(hidden))",
            "        self.gamma = nn.Parameter(torch.ones(hidden))",
        ]
        fwd_lines: list[str] = [
            "    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:",
            "        h = torch.matmul(x, self.w) + self.bias",
        ]
        ops_desc = ["matmul+bias"]

        # Stage 2: Random activation or gating
        act = rng.choice(["silu", "gelu", "mish", "tanh_scale"])
        if act == "silu":
            fwd_lines.append("        h = F.silu(h)")
        elif act == "gelu":
            fwd_lines.append("        h = F.gelu(h, approximate='tanh')")
        elif act == "mish":
            fwd_lines.append("        h = F.mish(h)")
        else:
            fwd_lines.append("        h = torch.tanh(h * 0.5) * h")
        ops_desc.append(act)

        # Stage 3: Random normalization / residual / dropout-free scaling
        norm = rng.choice(["rmsnorm", "layernorm", "l2norm", "softmax_mul"])
        if norm == "rmsnorm":
            fwd_lines.append("        h = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5) * self.gamma")
        elif norm == "layernorm":
            fwd_lines.append("        mu = h.mean(dim=-1, keepdim=True)")
            fwd_lines.append("        var = ((h - mu) ** 2).mean(dim=-1, keepdim=True)")
            fwd_lines.append("        h = (h - mu) * torch.rsqrt(var + 1e-5) * self.gamma")
        elif norm == "l2norm":
            fwd_lines.append("        h = h * torch.rsqrt(torch.sum(h * h, dim=-1, keepdim=True) + 1e-6) * self.gamma")
        else:
            fwd_lines.append("        h = torch.softmax(h, dim=-1) * res * self.gamma")
        ops_desc.append(norm)

        # Stage 4: Residual skip + optional non-last-axis reduction / clamp
        tail = rng.choice(["res_silu", "clamp_res", "row_sum_sub"])
        if tail == "res_silu":
            fwd_lines.append("        return F.silu(h + res * 0.25)")
        elif tail == "clamp_res":
            fwd_lines.append("        return torch.clamp(h + res, min=-3.0, max=3.0)")
        else:
            fwd_lines.append("        centered = (h + res) - torch.mean(h + res, dim=0, keepdim=True)")
            fwd_lines.append("        return centered * 0.5")
        ops_desc.append(tail)

        code = (
            '"""Constraint-satisfying random 2D tensor DAG."""\n\n'
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"
            "class Model(nn.Module):\n"
            + "\n".join(init_lines)
            + "\n\n"
            + "\n".join(fwd_lines)
            + "\n\n"
            + f"def get_init_inputs():\n    return [{k}, {n}]\n\n"
            + "def get_inputs(seed: int = 0, dist_scale: float = 1.0, dist_shift: float = 0.0):\n"
            + "    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            + "    g = torch.Generator(device=dev).manual_seed(seed)\n"
            + f"    x = torch.randn(({m}, {k}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale + dist_shift\n"
            + f"    r = torch.randn(({m}, {n}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale\n"
            + "    return [x, r]\n"
        )
        dyn_code = (
            code.replace(f"[{k}, {n}]", f"[{jk}, {jn}]")
            .replace(f"({m}, {k})", f"({jm}, {jk})")
            .replace(f"({m}, {n})", f"({jm}, {jn})")
        )
        return f"CSP-DAG({' -> '.join(ops_desc)}) [{precision}]", code, dyn_code, 3

    elif mode == "3d_seq_dag":
        bsz = rng.choice([4, 8, 12])
        seq = _rand_odd(rng, rng.choice([96, 128, 192]))
        dim = _rand_odd(rng, rng.choice([128, 192, 256]))
        jseq, jdim = seq + 13, dim + 7

        use_conv1d = rng.choice([True, False])
        tail_op = rng.choice(["logsumexp_res", "cumsum_gate", "attn_pool"])

        init_lines = [
            "    def __init__(self, dim: int) -> None:",
            "        super().__init__()",
        ]
        fwd_lines = ["    def forward(self, x: torch.Tensor) -> torch.Tensor:"]
        ops_desc = []

        if use_conv1d:
            init_lines.append("        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=1)")
            fwd_lines.append("        h = self.conv(x.transpose(1, 2)).transpose(1, 2)")
            ops_desc.append("conv1d_t")
        else:
            init_lines.append("        self.scale = nn.Parameter(torch.ones(dim))")
            fwd_lines.append("        h = F.silu(x) * self.scale")
            ops_desc.append("silu_scale")

        if tail_op == "logsumexp_res":
            fwd_lines.append("        lse = torch.logsumexp(h, dim=1, keepdim=True)")
            fwd_lines.append("        return (h - lse) + x * 0.1")
        elif tail_op == "cumsum_gate":
            fwd_lines.append("        cs = torch.cumsum(torch.sigmoid(h), dim=1) * (1.0 / h.shape[1])")
            fwd_lines.append("        return h * cs + x")
        else:
            fwd_lines.append("        w = torch.softmax(h.mean(dim=-1, keepdim=True), dim=1)")
            fwd_lines.append("        return torch.sum(h * w, dim=1) + x.mean(dim=1)")
        ops_desc.append(tail_op)

        code = (
            '"""Constraint-satisfying random 3D sequence DAG."""\n\n'
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"
            "class Model(nn.Module):\n"
            + "\n".join(init_lines)
            + "\n\n"
            + "\n".join(fwd_lines)
            + "\n\n"
            + f"def get_init_inputs():\n    return [{dim}]\n\n"
            + "def get_inputs(seed: int = 0, dist_scale: float = 1.0, dist_shift: float = 0.0):\n"
            + "    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            + "    g = torch.Generator(device=dev).manual_seed(seed)\n"
            + f"    x = torch.randn(({bsz}, {seq}, {dim}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale + dist_shift\n"
            + "    return [x]\n"
        )
        dyn_code = (
            code.replace(f"[{dim}]", f"[{jdim}]")
            .replace(f"({bsz}, {seq}, {dim})", f"({bsz + 2}, {jseq}, {jdim})")
        )
        return f"CSP-3D({' -> '.join(ops_desc)}) [{precision}]", code, dyn_code, 3

    else:
        bsz = rng.choice([4, 8, 12])
        ch = rng.choice([16, 32, 48])
        hw = _rand_odd(rng, rng.choice([24, 32, 48]))
        jhw = hw + 6

        op = rng.choice(["conv_gn_silu", "deconv_pool_add", "dwconv_pool_norm"])
        if op == "conv_gn_silu":
            body = (
                f"    def __init__(self, ch: int = {ch}) -> None:\n"
                "        super().__init__()\n"
                "        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=True)\n"
                "        self.gn = nn.GroupNorm(num_groups=4, num_channels=ch)\n\n"
                "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
                "        return F.silu(self.gn(self.conv(x))) + x * 0.5\n"
            )
        elif op == "deconv_pool_add":
            body = (
                f"    def __init__(self, ch: int = {ch}) -> None:\n"
                "        super().__init__()\n"
                "        self.deconv = nn.ConvTranspose2d(ch, ch, kernel_size=2, stride=2, bias=True)\n"
                "        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)\n\n"
                "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
                "        return F.relu(self.pool(self.deconv(x)) + x)\n"
            )
        else:
            body = (
                f"    def __init__(self, ch: int = {ch}) -> None:\n"
                "        super().__init__()\n"
                "        self.dw = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)\n"
                "        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)\n\n"
                "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
                "        y = F.hardswish(self.pool(self.dw(x)))\n"
                "        return y - y.mean(dim=(2, 3), keepdim=True)\n"
            )

        code = (
            '"""Constraint-satisfying random 4D spatial DAG."""\n\n'
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"
            "class Model(nn.Module):\n"
            + body
            + "\n"
            + f"def get_init_inputs():\n    return [{ch}]\n\n"
            + "def get_inputs(seed: int = 0, dist_scale: float = 1.0, dist_shift: float = 0.0):\n"
            + "    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            + "    g = torch.Generator(device=dev).manual_seed(seed)\n"
            + f"    x = torch.randn(({bsz}, {ch}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            + "    return [x]\n"
        )
        dyn_code = code.replace(f"({bsz}, {ch}, {hw}, {hw})", f"({bsz + 2}, {ch}, {jhw}, {jhw})")
        return f"CSP-4D({op}) [{precision}]", code, dyn_code, 3
