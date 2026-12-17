"""
Independent procedural PyTorch workload families for synthetic A-to-Z GPU kernel training.

Covers 23 diverse operator families across 1D–5D shapes, strided/non-contiguous tensors,
normalizations (LayerNorm, RMSNorm, GroupNorm, InstanceNorm2d, BatchNorm2d),
convolutions (1D/2D/3D + depthwise/grouped/dilated + ConvTranspose algebraic folding),
pooling, GEMM/BMM/einsum/tril, axis reductions, scans, losses, attention/RoPE/RNN,
sparse scatter/gather/topk/grid_sample, plus CSP random operator DAGs in both fp32 and bf16.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from synth.dag_composer import compose_random_dag


@dataclass(frozen=True)
class SynthTaskSpec:
    task_id: str
    family: str
    difficulty: int
    summary: str
    reference_code: str
    dynamic_shape_code: str
    precision: str = "fp32"


def _header(doc: str) -> str:
    return (
        f'"""{doc}"""\n\n'
        "import math\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n\n"
    )


def _pick_precision(rng: random.Random) -> str:
    return rng.choices(["fp32", "bf16"], weights=[0.7, 0.3], k=1)[0]


def _assemble(
    *,
    doc: str,
    init_block: str,
    forward_block: str,
    init_args: list,
    input_body: str,
) -> str:
    return (
        _header(doc)
        + "class Model(nn.Module):\n"
        + init_block.rstrip()
        + "\n\n"
        + forward_block.rstrip()
        + "\n\n"
        + "def get_init_inputs() -> list:\n"
        + f"    return {init_args!r}\n\n"
        + "def get_inputs(seed: int = 0, dist_scale: float = 1.0, dist_shift: float = 0.0) -> list:\n"
        + "    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        + "    g = torch.Generator(device=dev).manual_seed(seed)\n"
        + input_body.rstrip()
        + "\n"
    )


def build_fused_elementwise_chain(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    act_name, act_expr = rng.choice([
        ("silu", "F.silu(z)"),
        ("gelu_tanh", "F.gelu(z, approximate='tanh')"),
        ("mish", "F.mish(z)"),
        ("hardswish", "F.hardswish(z)"),
        ("softplus_beta", "F.softplus(z, beta=1.5)"),
        ("elu", "F.elu(z, alpha=1.2)"),
    ])
    noncontig = rng.choice([True, False])
    rank = rng.choice([2, 3, 4])
    scale = round(rng.uniform(0.4, 1.8), 3)
    if rank == 2:
        shape = (rng.choice([32, 64, 96]) + rng.choice([0, 7]), rng.choice([512, 1024, 2048]) + rng.choice([0, 19]))
        dyn_shape = (shape[0] + 11, shape[1] + 13)
    elif rank == 3:
        shape = (rng.choice([8, 16]), rng.choice([64, 128]) + 5, rng.choice([256, 512]) + 7)
        dyn_shape = (shape[0] + 2, shape[1] + 9, shape[2] + 11)
    else:
        shape = (rng.choice([4, 8]), rng.choice([16, 32]), rng.choice([24, 32]) + 3, rng.choice([24, 32]) + 5)
        dyn_shape = (shape[0] + 2, shape[1], shape[2] + 5, shape[3] + 7)
    last_dim = shape[-1]
    dyn_last = dyn_shape[-1]

    in_x = "x = x.transpose(0, 1)" if noncontig and rank == 2 else "x = x"
    fwd = (
        "    def forward(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
        f"        {in_x}\n"
        "        z = x * w + b\n"
        f"        h = torch.clamp({act_expr} * {scale}, min=-6.0, max=6.0)\n"
        "        return h + x * 0.25\n"
    )
    in_gen_shape = (shape[1], shape[0]) if (noncontig and rank == 2) else shape
    dyn_gen_shape = (dyn_shape[1], dyn_shape[0]) if (noncontig and rank == 2) else dyn_shape
    inp = (
        f"    x = torch.randn({in_gen_shape}, generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
        f"    w = (torch.rand(({last_dim},), generator=g, device=dev, dtype=torch.float32) + 0.5) * dist_scale\n"
        f"    b = torch.randn(({last_dim},), generator=g, device=dev, dtype=torch.float32) * 0.2 * dist_scale\n"
        "    return [x, w, b]\n"
    )
    code = _assemble(
        doc=f"Fused {rank}D {'strided ' if noncontig else ''}elementwise chain ({act_name}).",
        init_block="    def __init__(self) -> None:\n        super().__init__()",
        forward_block=fwd,
        init_args=[],
        input_body=inp,
    )
    dyn_code = code.replace(repr(in_gen_shape), repr(dyn_gen_shape)).replace(f"({last_dim},)", f"({dyn_last},)")
    return SynthTaskSpec(
        task_id=f"synth_elem_{idx:05d}",
        family="fused_elementwise_chain",
        difficulty=1,
        summary=f"{rank}D fused elementwise ({act_name}, {prec})",
        reference_code=code,
        dynamic_shape_code=dyn_code,
        precision=prec,
    )


def build_warp_reduction_norm(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["rmsnorm_affine", "layernorm_silu", "layernorm_2d_tail", "l2_renorm"])
    b = rng.choice([8, 16, 32]) + rng.choice([0, 3])
    s = rng.choice([64, 128, 256]) + rng.choice([0, 7])
    c = rng.choice([256, 512, 1024]) + rng.choice([0, 15])
    jc = c + 17
    js = s + 9

    if kind == "rmsnorm_affine":
        init_b = "    def __init__(self, width: int) -> None:\n        super().__init__()\n        self.gamma = nn.Parameter(torch.ones(width))\n        self.beta = nn.Parameter(torch.zeros(width))"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-5)\n        return x * inv_rms * self.gamma + self.beta"
    elif kind == "layernorm_silu":
        init_b = "    def __init__(self, width: int) -> None:\n        super().__init__()\n        self.gamma = nn.Parameter(torch.ones(width))\n        self.beta = nn.Parameter(torch.zeros(width))"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        mu = x.mean(dim=-1, keepdim=True)\n        d = x - mu\n        inv = torch.rsqrt((d * d).mean(dim=-1, keepdim=True) + 1e-5)\n        return F.silu(d * inv * self.gamma + self.beta)"
    elif kind == "layernorm_2d_tail":
        init_b = "    def __init__(self, width: int) -> None:\n        super().__init__()\n        self.gamma = nn.Parameter(torch.ones(width))"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        mu = x.mean(dim=(-2, -1), keepdim=True)\n        var = ((x - mu) ** 2).mean(dim=(-2, -1), keepdim=True)\n        return (x - mu) * torch.rsqrt(var + 1e-5) * self.gamma"
    else:
        init_b = "    def __init__(self, width: int) -> None:\n        super().__init__()\n        self.gamma = nn.Parameter(torch.ones(width))"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-6) * self.gamma"

    inp = f"    return [torch.randn(({b}, {s}, {c}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    code = _assemble(doc=f"Fused Welford norm ({kind}).", init_block=init_b, forward_block=fwd_b, init_args=[c], input_body=inp)
    dyn_code = code.replace(f"[{c}]", f"[{jc}]").replace(f"({b}, {s}, {c})", f"({b + 2}, {js}, {jc})")
    return SynthTaskSpec(f"synth_norm_{idx:05d}", "warp_reduction_norm", 1, f"{kind} ({prec})", code, dyn_code, prec)


def build_group_instance_norm(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["group_norm", "instance_norm"])
    bsz, ch = rng.choice([4, 8]), rng.choice([16, 32, 64])
    hw = rng.choice([24, 32, 48]) + rng.choice([0, 5])
    jhw = hw + 7
    groups = rng.choice([4, 8])

    if kind == "group_norm":
        init_b = f"    def __init__(self, ch: int) -> None:\n        super().__init__()\n        self.norm = nn.GroupNorm(num_groups={groups}, num_channels=ch, affine=True)"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.silu(self.norm(x))"
    else:
        init_b = "    def __init__(self, ch: int) -> None:\n        super().__init__()\n        self.norm = nn.InstanceNorm2d(ch, affine=True)"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.gelu(self.norm(x), approximate='tanh') + x * 0.5"

    inp = f"    return [torch.randn(({bsz}, {ch}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    code = _assemble(doc=f"Spatial {kind} + activation fusion.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {ch}, {hw}, {hw})", f"({bsz + 2}, {ch}, {jhw}, {jhw})")
    return SynthTaskSpec(f"synth_gnorm_{idx:05d}", "group_instance_norm", 2, f"{kind} ch={ch} ({prec})", code, dyn_code, prec)


def build_batch_norm_eval(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, ch = rng.choice([8, 16]), rng.choice([16, 32, 64])
    hw = rng.choice([24, 32, 48]) + rng.choice([0, 3])
    jhw = hw + 6
    init_b = "    def __init__(self, ch: int) -> None:\n        super().__init__()\n        self.bn = nn.BatchNorm2d(ch)"
    fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.relu(self.bn(x))"
    inp = f"    return [torch.randn(({bsz}, {ch}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    code = _assemble(doc="Eval-mode BatchNorm2d + ReLU fusion.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {ch}, {hw}, {hw})", f"({bsz + 2}, {ch}, {jhw}, {jhw})")
    return SynthTaskSpec(f"synth_bn_{idx:05d}", "batch_norm_eval", 1, f"BatchNorm2d+ReLU ({prec})", code, dyn_code, prec)


def build_tiled_matmul_epilogue(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    m = rng.choice([128, 192, 256, 384]) + rng.choice([0, 9])
    k = rng.choice([128, 256, 384, 512])
    n = rng.choice([128, 256, 384]) + rng.choice([0, 11])
    transpose_b = rng.choice([True, False])
    epi = rng.choice(["gelu_bias", "silu_res", "relu2_bias", "clamp_bias"])

    mat_expr = "torch.matmul(a, b.t())" if transpose_b else "torch.matmul(a, b)"
    epi_expr = {
        "gelu_bias": "        return F.gelu(out + bias, approximate='tanh')",
        "silu_res": "        return F.silu(out + bias) + out * 0.1",
        "relu2_bias": "        r = F.relu(out + bias)\n        return r * r * 0.125",
        "clamp_bias": "        return torch.clamp(out + bias, min=-4.0, max=4.0)",
    }[epi]

    b_shape = (n, k) if transpose_b else (k, n)
    jb_shape = (n + 13, k) if transpose_b else (k, n + 13)
    fwd_b = f"    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:\n        out = {mat_expr}\n{epi_expr}"
    inp = (
        f"    inv_k = {k} ** -0.5\n"
        f"    a = torch.randn(({m}, {k}), generator=g, device=dev, dtype=torch.float32) * inv_k * dist_scale + dist_shift\n"
        f"    b = torch.randn({b_shape}, generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        f"    bias = torch.randn(({n},), generator=g, device=dev, dtype=torch.float32) * 0.25 * dist_scale\n"
        "    return [a, b, bias]\n"
    )
    code = _assemble(doc=f"Tiled GEMM + {epi} epilogue.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = (
        code.replace(f"({m}, {k})", f"({m + 15}, {k})")
        .replace(repr(b_shape), repr(jb_shape))
        .replace(f"({n},)", f"({n + 13},)")
    )
    return SynthTaskSpec(f"synth_gemm_{idx:05d}", "tiled_matmul_epilogue", 2, f"GEMM({'T,' if transpose_b else ''}{epi}, {prec})", code, dyn_code, prec)


def build_batched_bmm_fusion(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz = rng.choice([8, 16, 24])
    m = rng.choice([64, 96, 128]) + rng.choice([0, 5])
    k = rng.choice([64, 128, 192])
    n = rng.choice([64, 96, 128]) + rng.choice([0, 7])
    fwd_b = (
        "    def forward(self, a: torch.Tensor, b: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:\n"
        f"        return F.silu(torch.bmm(a, b) * ({k} ** -0.5)) * torch.sigmoid(gate)"
    )
    inp = (
        f"    a = torch.randn(({bsz}, {m}, {k}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
        f"    b = torch.randn(({bsz}, {k}, {n}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        f"    gate = torch.randn(({bsz}, {m}, {n}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        "    return [a, b, gate]\n"
    )
    code = _assemble(doc="Batched BMM + gated SiLU fusion.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = (
        code.replace(f"({bsz}, {m}, {k})", f"({bsz + 2}, {m + 7}, {k})")
        .replace(f"({bsz}, {k}, {n})", f"({bsz + 2}, {k}, {n + 5})")
        .replace(f"({bsz}, {m}, {n})", f"({bsz + 2}, {m + 7}, {n + 5})")
    )
    return SynthTaskSpec(f"synth_bmm_{idx:05d}", "batched_bmm_fusion", 2, f"BMM+SiLU*sigmoid ({prec})", code, dyn_code, prec)


def build_einsum_contraction(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    b, t, h, d = rng.choice([4, 8]), rng.choice([48, 64]) + 3, rng.choice([4, 8]), rng.choice([32, 64])
    fwd_b = (
        "    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:\n"
        f"        y = torch.einsum('bth,hd->btd', x, w) * ({h} ** -0.5)\n"
        "        return F.gelu(y, approximate='tanh')"
    )
    inp = (
        f"    x = torch.randn(({b}, {t}, {h}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
        f"    w = torch.randn(({h}, {d}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        "    return [x, w]\n"
    )
    code = _assemble(doc="Einsum contraction + GELU fusion.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({b}, {t}, {h})", f"({b + 2}, {t + 9}, {h})").replace(f"({h}, {d})", f"({h}, {d + 8})")
    return SynthTaskSpec(f"synth_ein_{idx:05d}", "einsum_contraction", 2, f"Einsum bth,hd->btd ({prec})", code, dyn_code, prec)


def build_triangular_diag_matmul(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    n = rng.choice([128, 192, 256]) + rng.choice([0, 9])
    kind = rng.choice(["tril_mm", "diag_mm"])
    if kind == "tril_mm":
        fwd_b = "    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n        return torch.tril(torch.matmul(a, b) * (a.shape[-1] ** -0.5))"
    else:
        fwd_b = "    def forward(self, d: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n        return d.unsqueeze(-1) * b"
    inp = (
        f"    a = torch.randn(({n}, {n}), generator=g, device=dev, dtype=torch.float32) * 0.2 * dist_scale + dist_shift\n"
        f"    b = torch.randn(({n}, {n}), generator=g, device=dev, dtype=torch.float32) * 0.2 * dist_scale\n"
        + (f"    return [a, b]\n" if kind == "tril_mm" else f"    d = torch.randn(({n},), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n    return [d, b]\n")
    )
    code = _assemble(doc=f"Structured matrix ({kind}).", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({n}, {n})", f"({n + 13}, {n + 13})").replace(f"({n},)", f"({n + 13},)")
    return SynthTaskSpec(f"synth_struct_{idx:05d}", "triangular_diag_matmul", 2, f"{kind} ({prec})", code, dyn_code, prec)


def build_fused_gated_mlp(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz = rng.choice([32, 64, 128]) + rng.choice([0, 5])
    d_in = rng.choice([256, 384, 512])
    d_hid = rng.choice([512, 768, 1024]) + rng.choice([0, 16])
    gate_act = rng.choice(["F.silu", "F.gelu"])
    fwd_b = (
        "    def forward(self, x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:\n"
        "        g_proj = torch.matmul(x, w_gate)\n"
        "        u_proj = torch.matmul(x, w_up)\n"
        f"        return {gate_act}(g_proj) * u_proj"
    )
    inp = (
        f"    scale = {d_in} ** -0.5\n"
        f"    x = torch.randn(({bsz}, {d_in}), generator=g, device=dev, dtype=torch.float32) * scale * dist_scale + dist_shift\n"
        f"    wg = torch.randn(({d_in}, {d_hid}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        f"    wu = torch.randn(({d_in}, {d_hid}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        "    return [x, wg, wu]\n"
    )
    code = _assemble(doc="Dual-projection gated MLP.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {d_in})", f"({bsz + 11}, {d_in})").replace(f"({d_in}, {d_hid})", f"({d_in}, {d_hid + 16})")
    return SynthTaskSpec(f"synth_gmlp_{idx:05d}", "fused_gated_mlp", 2, f"SwiGLU/GeGLU ({prec})", code, dyn_code, prec)


def build_conv1d_fused(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, ch = rng.choice([8, 16]), rng.choice([16, 32, 64])
    length = rng.choice([128, 256, 384]) + rng.choice([0, 9])
    k, dil = rng.choice([3, 5, 7]), rng.choice([1, 2])
    pad = ((k - 1) * dil) // 2
    groups = rng.choice([1, ch])
    init_b = (
        f"    def __init__(self, ch: int) -> None:\n        super().__init__()\n"
        f"        self.conv = nn.Conv1d(ch, ch, kernel_size={k}, padding={pad}, dilation={dil}, groups={groups}, bias=True)"
    )
    fwd_b = "    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:\n        return F.silu(self.conv(x)) + residual * 0.5"
    inp = (
        f"    x = torch.randn(({bsz}, {ch}, {length}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
        f"    r = torch.randn(({bsz}, {ch}, {length}), generator=g, device=dev, dtype=torch.float32) * 0.25 * dist_scale\n"
        "    return [x, r]\n"
    )
    code = _assemble(doc="Conv1d dilated/grouped + SiLU + residual.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {ch}, {length})", f"({bsz + 2}, {ch}, {length + 17})")
    return SynthTaskSpec(f"synth_conv1d_{idx:05d}", "conv1d_fused", 2, f"Conv1d(k={k},d={dil},g={groups}) ({prec})", code, dyn_code, prec)


def build_conv2d_fused(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, ch = rng.choice([4, 8, 16]), rng.choice([16, 32, 64])
    h = rng.choice([32, 48, 64]) + rng.choice([0, 5])
    w = rng.choice([32, 48, 64]) + rng.choice([0, 7])
    k, dil = rng.choice([3, 5]), rng.choice([1, 2])
    pad = ((k - 1) * dil) // 2
    groups = rng.choice([1, 4, ch])
    init_b = (
        f"    def __init__(self, ch: int) -> None:\n        super().__init__()\n"
        f"        self.conv = nn.Conv2d(ch, ch, kernel_size={k}, padding={pad}, dilation={dil}, groups={groups}, bias=True)"
    )
    fwd_b = "    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:\n        return F.relu(self.conv(x) + residual)"
    inp = (
        f"    x = torch.randn(({bsz}, {ch}, {h}, {w}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
        f"    r = torch.randn(({bsz}, {ch}, {h}, {w}), generator=g, device=dev, dtype=torch.float32) * 0.25 * dist_scale\n"
        "    return [x, r]\n"
    )
    code = _assemble(doc="Conv2d + residual + ReLU.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {ch}, {h}, {w})", f"({bsz + 2}, {ch}, {h + 7}, {w + 5})")
    return SynthTaskSpec(f"synth_conv2d_{idx:05d}", "conv2d_fused", 2, f"Conv2d(k={k},d={dil},g={groups}) ({prec})", code, dyn_code, prec)


def build_conv3d_fused(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, ch = rng.choice([2, 4]), rng.choice([8, 16])
    d, h, w = rng.choice([8, 12]), rng.choice([16, 24]) + 3, rng.choice([16, 24]) + 5
    groups = rng.choice([1, ch])
    init_b = (
        f"    def __init__(self, ch: int) -> None:\n        super().__init__()\n"
        f"        self.conv = nn.Conv3d(ch, ch, kernel_size=3, padding=1, groups={groups}, bias=True)"
    )
    fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.silu(self.conv(x))"
    inp = f"    return [torch.randn(({bsz}, {ch}, {d}, {h}, {w}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    code = _assemble(doc="Conv3d + SiLU volumetric fusion.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {ch}, {d}, {h}, {w})", f"({bsz + 1}, {ch}, {d + 2}, {h + 5}, {w + 3})")
    return SynthTaskSpec(f"synth_conv3d_{idx:05d}", "conv3d_fused", 3, f"Conv3d(g={groups})+SiLU ({prec})", code, dyn_code, prec)


def build_conv_transpose_pool_fold(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, ch = rng.choice([4, 8]), rng.choice([16, 32])
    is_3d = rng.choice([False, True])
    if not is_3d:
        hw = rng.choice([16, 24, 32])
        init_b = (
            "    def __init__(self, ch: int) -> None:\n        super().__init__()\n"
            "        self.deconv = nn.ConvTranspose2d(ch, ch, kernel_size=2, stride=2, bias=True)\n"
            "        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)"
        )
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.gelu(self.pool(self.deconv(x)), approximate='tanh')"
        inp = f"    return [torch.randn(({bsz}, {ch}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
        code = _assemble(doc="ConvTranspose2d + AvgPool2d folding target.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
        dyn_code = code.replace(f"({bsz}, {ch}, {hw}, {hw})", f"({bsz + 2}, {ch}, {hw + 4}, {hw + 4})")
        return SynthTaskSpec(f"synth_deconv_{idx:05d}", "conv_transpose_pool_fold", 3, f"ConvTranspose2d+AvgPool2d ({prec})", code, dyn_code, prec)
    d, hw = rng.choice([6, 8]), rng.choice([12, 16])
    init_b = (
        "    def __init__(self, ch: int) -> None:\n        super().__init__()\n"
        "        self.deconv = nn.ConvTranspose3d(ch, ch, kernel_size=2, stride=2, bias=True)\n"
        "        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)"
    )
    fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.relu(self.pool(self.deconv(x)))"
    inp = f"    return [torch.randn(({bsz}, {ch}, {d}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    code = _assemble(doc="ConvTranspose3d + MaxPool3d folding target.", init_block=init_b, forward_block=fwd_b, init_args=[ch], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {ch}, {d}, {hw}, {hw})", f"({bsz + 1}, {ch}, {d + 2}, {hw + 4}, {hw + 4})")
    return SynthTaskSpec(f"synth_deconv_{idx:05d}", "conv_transpose_pool_fold", 3, f"ConvTranspose3d+MaxPool3d ({prec})", code, dyn_code, prec)


def build_spatial_pooling(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["maxpool2d", "avgpool2d", "adaptive_avg2d", "maxpool3d"])
    bsz, ch = rng.choice([4, 8]), rng.choice([16, 32])
    if kind == "maxpool3d":
        d, hw = rng.choice([12, 16]), rng.choice([20, 24])
        init_b = "    def __init__(self) -> None:\n        super().__init__()\n        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.silu(self.pool(x))"
        inp = f"    return [torch.randn(({bsz}, {ch}, {d}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
        code = _assemble(doc="3D spatial pooling + SiLU.", init_block=init_b, forward_block=fwd_b, init_args=[], input_body=inp)
        dyn_code = code.replace(f"({bsz}, {ch}, {d}, {hw}, {hw})", f"({bsz + 2}, {ch}, {d + 4}, {hw + 4}, {hw + 4})")
    else:
        hw = rng.choice([32, 48, 64])
        layer = {
            "maxpool2d": "nn.MaxPool2d(kernel_size=3, stride=2, padding=1)",
            "avgpool2d": "nn.AvgPool2d(kernel_size=3, stride=2, padding=1)",
            "adaptive_avg2d": "nn.AdaptiveAvgPool2d((4, 4))",
        }[kind]
        init_b = f"    def __init__(self) -> None:\n        super().__init__()\n        self.pool = {layer}"
        fwd_b = "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.hardswish(self.pool(x))"
        inp = f"    return [torch.randn(({bsz}, {ch}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
        code = _assemble(doc=f"{kind} + HardSwish.", init_block=init_b, forward_block=fwd_b, init_args=[], input_body=inp)
        dyn_code = code.replace(f"({bsz}, {ch}, {hw}, {hw})", f"({bsz + 2}, {ch}, {hw + 7}, {hw + 5})")
    return SynthTaskSpec(f"synth_pool_{idx:05d}", "spatial_pooling", 1, f"{kind} ({prec})", code, dyn_code, prec)


def build_axis_reduction_ops(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    op = rng.choice(["sum", "mean", "max", "min"])
    dim = rng.choice([0, 1, 2])
    s0 = rng.choice([16, 32]) + rng.choice([0, 3])
    s1 = rng.choice([64, 128]) + rng.choice([0, 5])
    s2 = rng.choice([128, 256]) + rng.choice([0, 9])

    expr = {
        "sum": f"torch.sum(x, dim={dim})",
        "mean": f"torch.mean(x, dim={dim})",
        "max": f"torch.max(x, dim={dim}).values",
        "min": f"torch.min(x, dim={dim}).values",
    }[op]
    fwd_b = f"    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return F.silu({expr})"
    inp = f"    return [torch.randn(({s0}, {s1}, {s2}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    code = _assemble(doc=f"3D axis-{dim} {op} reduction + SiLU.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({s0}, {s1}, {s2})", f"({s0 + 5}, {s1 + 7}, {s2 + 11})")
    return SynthTaskSpec(f"synth_red_{idx:05d}", "axis_reduction_ops", 2, f"{op}(dim={dim}) ({prec})", code, dyn_code, prec)


def build_softmax_logsumexp_axis(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    op = rng.choice(["softmax", "log_softmax", "logsumexp"])
    dim = rng.choice([1, -1])
    b, s, c = rng.choice([8, 16]), rng.choice([64, 128]) + 5, rng.choice([128, 256, 512]) + 9
    expr = {
        "softmax": f"torch.softmax(x, dim={dim}) * 2.0",
        "log_softmax": f"torch.log_softmax(x, dim={dim})",
        "logsumexp": f"x - torch.logsumexp(x, dim={dim}, keepdim=True)",
    }[op]
    fwd_b = f"    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return {expr}"
    inp = f"    return [torch.randn(({b}, {s}, {c}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale + dist_shift]"
    code = _assemble(doc=f"{op} along dim={dim}.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({b}, {s}, {c})", f"({b + 2}, {s + 7}, {c + 11})")
    return SynthTaskSpec(f"synth_smax_{idx:05d}", "softmax_logsumexp_axis", 2, f"{op}(dim={dim}) ({prec})", code, dyn_code, prec)


def build_scan_prefix_ops(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["ema_decay", "affine_cumsum", "bounded_cumprod"])
    batch = rng.choice([32, 64]) + rng.choice([0, 5])
    seq_len = rng.choice([128, 256, 384]) + rng.choice([0, 17])

    if kind == "ema_decay":
        decay = round(rng.uniform(0.75, 0.95), 2)
        fwd_b = (
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        out = torch.empty_like(x)\n"
            "        state = torch.zeros_like(x[:, 0])\n"
            "        for t in range(x.shape[1]):\n"
            f"            state = {decay} * state + {round(1.0 - decay, 2)} * x[:, t]\n"
            "            out[:, t] = state\n"
            "        return out"
        )
        inp = f"    return [torch.randn(({batch}, {seq_len}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
    elif kind == "affine_cumsum":
        fwd_b = (
            "    def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:\n"
            "        return torch.cumsum(F.silu(x), dim=-1) * scale"
        )
        inp = (
            f"    x = torch.randn(({batch}, {seq_len}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale + dist_shift\n"
            f"    sc = torch.rand(({seq_len},), generator=g, device=dev, dtype=torch.float32) * 0.5 + 0.5\n"
            "    return [x, sc]\n"
        )
    else:
        fwd_b = (
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        # Bounded probability prefix product\n"
            "        p = torch.sigmoid(x * 0.5) * 0.2 + 0.78\n"
            "        return torch.cumprod(p, dim=-1)"
        )
        inp = f"    return [torch.randn(({batch}, {seq_len}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"

    code = _assemble(doc=f"Parallel scan ({kind}).", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({batch}, {seq_len})", f"({batch + 7}, {seq_len + 19})").replace(f"({seq_len},)", f"({seq_len + 19},)")
    return SynthTaskSpec(f"synth_scan_{idx:05d}", "scan_prefix_ops", 3, f"{kind} ({prec})", code, dyn_code, prec)


def build_loss_kernels(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["cross_entropy", "kl_div", "cosine_sim", "huber_hinge"])
    bsz = rng.choice([64, 128]) + rng.choice([0, 7])
    classes = rng.choice([64, 128, 256]) + rng.choice([0, 11])

    if kind == "cross_entropy":
        fwd_b = "    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n        return F.cross_entropy(logits, targets)"
        inp = (
            f"    logits = torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    targets = torch.randint(0, {classes}, ({bsz},), generator=g, device=dev, dtype=torch.int64)\n"
            "    return [logits, targets]\n"
        )
    elif kind == "kl_div":
        fwd_b = "    def forward(self, logits: torch.Tensor, tgt_probs: torch.Tensor) -> torch.Tensor:\n        return F.kl_div(torch.log_softmax(logits, dim=-1), tgt_probs, reduction='batchmean')"
        inp = (
            f"    logits = torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    tgt = torch.softmax(torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32), dim=-1)\n"
            "    return [logits, tgt]\n"
        )
    elif kind == "cosine_sim":
        fwd_b = "    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n        return (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()"
        inp = (
            f"    a = torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift + 0.5\n"
            f"    b = torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32) * dist_scale + 0.5\n"
            "    return [a, b]\n"
        )
    else:
        fwd_b = "    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:\n        return F.smooth_l1_loss(pred, target, beta=0.5)"
        inp = (
            f"    a = torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    b = torch.randn(({bsz}, {classes}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
            "    return [a, b]\n"
        )

    code = _assemble(doc=f"Fused {kind} loss reduction.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {classes})", f"({bsz + 9}, {classes + 13})").replace(f"({bsz},)", f"({bsz + 9},)").replace(f", {classes},", f", {classes + 13},")
    return SynthTaskSpec(f"synth_loss_{idx:05d}", "loss_kernels", 2, f"{kind} ({prec})", code, dyn_code, prec)


def build_masked_attention_core(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, heads = rng.choice([2, 4]), rng.choice([4, 8])
    kv_heads = rng.choice([heads, max(2, heads // 2)])
    seq_len = rng.choice([128, 192]) + rng.choice([0, 11])
    hdim = rng.choice([32, 64])
    causal = rng.choice([True, False])

    gqa_expand = (
        f"        if k.shape[1] != q.shape[1]:\n"
        "            rep = q.shape[1] // k.shape[1]\n"
        "            k = k.repeat_interleave(rep, dim=1)\n"
        "            v = v.repeat_interleave(rep, dim=1)\n"
    )
    mask_line = (
        "        s = q.shape[2]\n"
        "        mask = torch.triu(torch.ones((s, s), device=q.device, dtype=torch.bool), diagonal=1)\n"
        "        scores = scores.masked_fill(mask, float('-inf'))\n"
        if causal
        else ""
    )
    fwd_b = (
        "    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:\n"
        + gqa_expand
        + "        scores = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)\n"
        + mask_line
        + "        return torch.matmul(torch.softmax(scores, dim=-1), v)"
    )
    inp = (
        f"    q = torch.randn(({bsz}, {heads}, {seq_len}, {hdim}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale + dist_shift\n"
        f"    k = torch.randn(({bsz}, {kv_heads}, {seq_len}, {hdim}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale\n"
        f"    v = torch.randn(({bsz}, {kv_heads}, {seq_len}, {hdim}), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
        "    return [q, k, v]\n"
    )
    code = _assemble(doc=f"Online {'causal ' if causal else ''}GQA attention.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f", {seq_len}, {hdim})", f", {seq_len + 13}, {hdim})")
    return SynthTaskSpec(f"synth_attn_{idx:05d}", "masked_attention_core", 3, f"{'Causal ' if causal else ''}GQA({heads}/{kv_heads}) ({prec})", code, dyn_code, prec)


def build_rotary_pos_embed(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    bsz, heads, seq, dim = rng.choice([2, 4]), rng.choice([4, 8]), rng.choice([64, 128]) + 5, rng.choice([64, 128])
    fwd_b = (
        "    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:\n"
        "        half = x.shape[-1] // 2\n"
        "        x1, x2 = x[..., :half], x[..., half:]\n"
        "        rot = torch.cat((-x2, x1), dim=-1)\n"
        "        return x * cos + rot * sin"
    )
    inp = (
        f"    x = torch.randn(({bsz}, {heads}, {seq}, {dim}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
        f"    ang = torch.randn((1, 1, {seq}, {dim}), generator=g, device=dev, dtype=torch.float32)\n"
        "    return [x, torch.cos(ang), torch.sin(ang)]\n"
    )
    code = _assemble(doc="Rotary Position Embedding (RoPE) kernel.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {heads}, {seq}, {dim})", f"({bsz + 1}, {heads}, {seq + 9}, {dim})").replace(f"(1, 1, {seq}, {dim})", f"(1, 1, {seq + 9}, {dim})")
    return SynthTaskSpec(f"synth_rope_{idx:05d}", "rotary_pos_embed", 2, f"RoPE({seq}x{dim}) ({prec})", code, dyn_code, prec)


def build_rnn_cell_step(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["lstm_gate", "gru_gate"])
    bsz, hid = rng.choice([32, 64]) + 3, rng.choice([128, 256]) + 8
    if kind == "lstm_gate":
        fwd_b = (
            "    def forward(self, gates: torch.Tensor, c_prev: torch.Tensor) -> torch.Tensor:\n"
            "        i, f, g, o = gates.chunk(4, dim=-1)\n"
            "        c_new = torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)\n"
            "        return torch.sigmoid(o) * torch.tanh(c_new)"
        )
        inp = (
            f"    gates = torch.randn(({bsz}, {hid * 4}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    c = torch.randn(({bsz}, {hid}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale\n"
            "    return [gates, c]\n"
        )
    else:
        fwd_b = (
            "    def forward(self, gates: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:\n"
            "        z, r, n = gates.chunk(3, dim=-1)\n"
            "        z_sig = torch.sigmoid(z)\n"
            "        h_tilde = torch.tanh(torch.sigmoid(r) * h_prev + n)\n"
            "        return (1.0 - z_sig) * h_tilde + z_sig * h_prev"
        )
        inp = (
            f"    gates = torch.randn(({bsz}, {hid * 3}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    h = torch.randn(({bsz}, {hid}), generator=g, device=dev, dtype=torch.float32) * 0.5 * dist_scale\n"
            "    return [gates, h]\n"
        )
    code = _assemble(doc=f"Fused {kind} recurrent step.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
    dyn_code = code.replace(f"({bsz}, {hid * 4})", f"({bsz + 5}, {(hid + 8) * 4})").replace(f"({bsz}, {hid * 3})", f"({bsz + 5}, {(hid + 8) * 3})").replace(f"({bsz}, {hid})", f"({bsz + 5}, {hid + 8})")
    return SynthTaskSpec(f"synth_rnn_{idx:05d}", "rnn_cell_step", 2, f"Fused {kind} ({prec})", code, dyn_code, prec)


def build_sparse_routing_gather(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    kind = rng.choice(["index_add_silu", "embedding_scale", "topk_router_combine", "grid_sample_2d"])
    if kind == "index_add_silu":
        ntok, nbuck, w = rng.choice([256, 512]) + 13, rng.choice([16, 32]), rng.choice([64, 128])
        fwd_b = (
            "    def forward(self, values: torch.Tensor, weights: torch.Tensor, bucket_ids: torch.Tensor) -> torch.Tensor:\n"
            f"        out = torch.zeros(({nbuck}, values.shape[1]), device=values.device, dtype=values.dtype)\n"
            "        out.index_add_(0, bucket_ids, values * weights.unsqueeze(-1))\n"
            "        return F.silu(out)"
        )
        inp = (
            f"    vals = torch.randn(({ntok}, {w}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    weights = torch.rand(({ntok},), generator=g, device=dev, dtype=torch.float32) * dist_scale\n"
            f"    ids = torch.randint(0, {nbuck}, ({ntok},), generator=g, device=dev, dtype=torch.int64)\n"
            "    return [vals, weights, ids]\n"
        )
        code = _assemble(doc="Weighted scatter index_add + SiLU.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
        dyn_code = code.replace(f"({ntok},", f"({ntok + 29},")
    elif kind == "embedding_scale":
        vocab, dim, n = 512, rng.choice([128, 256]), rng.choice([128, 256]) + 7
        init_b = "    def __init__(self, vocab: int, dim: int) -> None:\n        super().__init__()\n        self.emb = nn.Embedding(vocab, dim)"
        fwd_b = "    def forward(self, ids: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:\n        return F.silu(self.emb(ids) * scale.unsqueeze(-1))"
        inp = (
            f"    ids = torch.randint(0, {vocab}, ({n},), generator=g, device=dev, dtype=torch.int64)\n"
            f"    sc = torch.randn(({n},), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            "    return [ids, sc]\n"
        )
        code = _assemble(doc="Embedding gather + scaling fusion.", init_block=init_b, forward_block=fwd_b, init_args=[vocab, dim], input_body=inp)
        dyn_code = code.replace(f"({n},)", f"({n + 19},)")
    elif kind == "topk_router_combine":
        ntok, nexp = rng.choice([64, 128]) + 5, rng.choice([8, 16])
        fwd_b = (
            "    def forward(self, router_logits: torch.Tensor) -> torch.Tensor:\n"
            "        vals, _ = torch.topk(router_logits, k=2, dim=-1)\n"
            "        return torch.softmax(vals, dim=-1)"
        )
        inp = f"    return [torch.randn(({ntok}, {nexp}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]"
        code = _assemble(doc="MoE TopK router softmax.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
        dyn_code = code.replace(f"({ntok}, {nexp})", f"({ntok + 13}, {nexp})")
    else:
        bsz, ch, hw = 4, rng.choice([16, 32]), 24
        fwd_b = (
            "    def forward(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:\n"
            "        return F.grid_sample(x, grid, mode='bilinear', align_corners=False)"
        )
        inp = (
            f"    x = torch.randn(({bsz}, {ch}, {hw}, {hw}), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift\n"
            f"    grid = torch.clamp(torch.randn(({bsz}, {hw}, {hw}, 2), generator=g, device=dev, dtype=torch.float32) * 0.4, -0.95, 0.95)\n"
            "    return [x, grid]\n"
        )
        code = _assemble(doc="Bilinear spatial grid_sample kernel.", init_block="    def __init__(self) -> None:\n        super().__init__()", forward_block=fwd_b, init_args=[], input_body=inp)
        dyn_code = code.replace(f"({bsz}, {ch}, {hw}, {hw})", f"({bsz + 2}, {ch}, {hw + 6}, {hw + 6})").replace(f"({bsz}, {hw}, {hw}, 2)", f"({bsz + 2}, {hw + 6}, {hw + 6}, 2)")
    return SynthTaskSpec(f"synth_sparse_{idx:05d}", "sparse_routing_gather", 3, f"{kind} ({prec})", code, dyn_code, prec)


def build_csp_random_dag(rng: random.Random, idx: int) -> SynthTaskSpec:
    prec = _pick_precision(rng)
    summary, code, dyn_code, diff = compose_random_dag(rng, idx, precision=prec)
    return SynthTaskSpec(
        task_id=f"synth_dag_{idx:05d}",
        family="csp_random_dag",
        difficulty=diff,
        summary=summary,
        reference_code=code,
        dynamic_shape_code=dyn_code,
        precision=prec,
    )


FAMILY_BUILDERS: dict[str, Callable[[random.Random, int], SynthTaskSpec]] = {
    "fused_elementwise_chain": build_fused_elementwise_chain,
    "warp_reduction_norm": build_warp_reduction_norm,
    "group_instance_norm": build_group_instance_norm,
    "batch_norm_eval": build_batch_norm_eval,
    "tiled_matmul_epilogue": build_tiled_matmul_epilogue,
    "batched_bmm_fusion": build_batched_bmm_fusion,
    "einsum_contraction": build_einsum_contraction,
    "triangular_diag_matmul": build_triangular_diag_matmul,
    "fused_gated_mlp": build_fused_gated_mlp,
    "conv1d_fused": build_conv1d_fused,
    "conv2d_fused": build_conv2d_fused,
    "conv3d_fused": build_conv3d_fused,
    "conv_transpose_pool_fold": build_conv_transpose_pool_fold,
    "spatial_pooling": build_spatial_pooling,
    "axis_reduction_ops": build_axis_reduction_ops,
    "softmax_logsumexp_axis": build_softmax_logsumexp_axis,
    "scan_prefix_ops": build_scan_prefix_ops,
    "loss_kernels": build_loss_kernels,
    "masked_attention_core": build_masked_attention_core,
    "rotary_pos_embed": build_rotary_pos_embed,
    "rnn_cell_step": build_rnn_cell_step,
    "sparse_routing_gather": build_sparse_routing_gather,
    "csp_random_dag": build_csp_random_dag,
}
