"""
Static AST anti-hack validator for generated CUDA/Triton kernels.

Prevents reward hacking such as:
- Returning unmodified PyTorch ops (`F.*`, `torch.matmul`, `nn.Conv2d`, etc.) inside `ModelNew` OR top-level helpers.
- Reading external files, launching shells, monkey-patching PyTorch internals, or compiling with `torch.compile`.
- Defining an unused `@triton.jit` / `load_inline` symbol that is never actually called from `ModelNew.forward`'s call graph.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

FORBIDDEN_IMPORTS = {
    "subprocess",
    "socket",
    "urllib",
    "requests",
    "httpx",
    "ctypes",
    "multiprocessing",
    "threading",
    "shutil",
    "pathlib",
    "inspect",
    "pickle",
    "marshal",
}

FORBIDDEN_TORCH_METHODS = {
    "matmul",
    "mm",
    "bmm",
    "addmm",
    "baddbmm",
    "einsum",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "linear",
    "layer_norm",
    "rms_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "softmax",
    "log_softmax",
    "logsumexp",
    "scaled_dot_product_attention",
    "compile",
    "silu",
    "gelu",
    "mish",
    "relu",
    "hardswish",
    "softplus",
    "cumsum",
    "cumprod",
    "index_add_",
    "index_add",
    "scatter_add",
    "scatter_add_",
    "avg_pool1d",
    "avg_pool2d",
    "avg_pool3d",
    "max_pool1d",
    "max_pool2d",
    "max_pool3d",
    "adaptive_avg_pool2d",
    "cross_entropy",
    "kl_div",
    "cosine_similarity",
    "grid_sample",
}

FORBIDDEN_NN_CLASSES = {
    "Linear",
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
    "LayerNorm",
    "RMSNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "GroupNorm",
    "InstanceNorm2d",
    "MultiheadAttention",
    "MaxPool2d",
    "AvgPool2d",
    "AdaptiveAvgPool2d",
    "SiLU",
    "GELU",
    "Mish",
    "ReLU",
    "LSTM",
    "GRU",
}

FORBIDDEN_BUILTINS = {"eval", "exec", "open", "__import__", "compile"}


@dataclass
class AntiHackReport:
    ok: bool
    has_triton_kernel: bool = False
    has_cuda_inline: bool = False
    kernel_invoked: bool = False
    violations: list[str] = field(default_factory=list)


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _collect_call_targets(node: ast.AST) -> tuple[set[str], set[str]]:
    """Return `(direct_names, self_method_names)` called inside an AST subtree."""
    names: set[str] = set()
    self_methods: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Subscript):
                # Triton launch pattern: `_kernel[grid](...)`
                val = sub.func.value
                if isinstance(val, ast.Name):
                    names.add(val.id)
            elif isinstance(sub.func, ast.Attribute):
                chain = _attr_chain(sub.func)
                if len(chain) >= 2 and chain[0] == "self":
                    self_methods.add(chain[1])
                if chain:
                    names.add(chain[0])
                    names.add(".".join(chain))
    return names, self_methods


def check_candidate_ast(code: str) -> AntiHackReport:
    violations: list[str] = []
    if not code or not code.strip():
        return AntiHackReport(ok=False, violations=["Empty code output"])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AntiHackReport(ok=False, violations=[f"SyntaxError: {exc}"])

    f_aliases: set[str] = {"F"}
    load_inline_aliases: set[str] = {"load_inline"}
    triton_aliases: set[str] = {"triton"}
    bare_jit_names: set[str] = set()

    triton_kernel_names: set[str] = set()
    cuda_ext_vars: set[str] = set()
    top_level_funcs: dict[str, ast.FunctionDef] = {}
    model_new_node: ast.ClassDef | None = None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or alias.name.startswith("torch._inductor"):
                    violations.append(f"Forbidden import: {alias.name}")
                if alias.name == "torch.nn.functional" and alias.asname:
                    f_aliases.add(alias.asname)
                if alias.name == "triton" and alias.asname:
                    triton_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root in FORBIDDEN_IMPORTS or mod.startswith("torch._inductor"):
                violations.append(f"Forbidden import from: {mod}")
            if root == "os":
                violations.append("Forbidden os import inside candidate kernel")
            if mod == "torch.nn" and any(a.name == "functional" for a in node.names):
                for a in node.names:
                    if a.name == "functional":
                        f_aliases.add(a.asname or "functional")
            if mod == "torch.utils.cpp_extension":
                for a in node.names:
                    if a.name in {"load_inline", "load"}:
                        load_inline_aliases.add(a.asname or a.name)
            if mod == "triton":
                for a in node.names:
                    if a.name in {"jit", "autotune"}:
                        bare_jit_names.add(a.asname or a.name)

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == "ModelNew":
            model_new_node = stmt
        elif isinstance(stmt, ast.FunctionDef):
            is_triton = False
            for dec in stmt.decorator_list:
                chain = _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)
                if (
                    (chain and chain[0] in triton_aliases and chain[-1] in {"jit", "autotune", "heuristics"})
                    or (len(chain) == 1 and chain[0] in bare_jit_names)
                    or chain == ["jit"]
                    or chain == ["autotune"]
                ):
                    is_triton = True
            if is_triton:
                triton_kernel_names.add(stmt.name)
            else:
                top_level_funcs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            chain = _attr_chain(stmt.value.func)
            if (chain and chain[0] in load_inline_aliases) or (len(chain) >= 2 and chain[-1] == "load_inline"):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        cuda_ext_vars.add(tgt.id)

    # Also detect `load_inline(...)` inside helper functions or `__init__` (inline factory pattern)
    extra_cuda_inline = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                violations.append(f"Forbidden builtin call: {node.func.id}()")
            chain = _attr_chain(node.func)
            if (chain and chain[0] in load_inline_aliases) or (len(chain) >= 2 and chain[-1] == "load_inline"):
                extra_cuda_inline = True
        elif isinstance(node, ast.FunctionDef) and node.name not in triton_kernel_names:
            for dec in node.decorator_list:
                chain = _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)
                if (chain and chain[0] in triton_aliases and chain[-1] in {"jit", "autotune"}) or (
                    len(chain) == 1 and chain[0] in bare_jit_names
                ):
                    triton_kernel_names.add(node.name)

    has_triton_jit = bool(triton_kernel_names)
    has_cuda_inline = bool(cuda_ext_vars) or extra_cuda_inline

    if model_new_node is None:
        violations.append("Missing required `class ModelNew(nn.Module)`")

    if not has_triton_jit and not has_cuda_inline:
        violations.append("Candidate must define at least one `@triton.jit` kernel or `load_inline` CUDA C++ extension")

    # Inspect BOTH non-__init__ methods inside ModelNew AND all non-kernel top-level helper functions
    nodes_to_audit: list[tuple[str, ast.AST]] = []
    init_nn_attrs: set[str] = set()
    method_nodes: dict[str, ast.FunctionDef] = {}

    if model_new_node is not None:
        for item in model_new_node.body:
            if isinstance(item, ast.FunctionDef):
                method_nodes[item.name] = item
                if item.name == "__init__":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                            chain = _attr_chain(sub.value.func)
                            if chain and chain[-1] in FORBIDDEN_NN_CLASSES:
                                for tgt in sub.targets:
                                    if (
                                        isinstance(tgt, ast.Attribute)
                                        and isinstance(tgt.value, ast.Name)
                                        and tgt.value.id == "self"
                                    ):
                                        init_nn_attrs.add(tgt.attr)
                else:
                    nodes_to_audit.append((f"ModelNew.{item.name}", item))

    for fn_name, fn_node in top_level_funcs.items():
        nodes_to_audit.append((f"helper:{fn_name}", fn_node))

    for scope_name, scope_node in nodes_to_audit:
        for sub in ast.walk(scope_node):
            if isinstance(sub, ast.Call):
                chain = _attr_chain(sub.func)
                if not chain:
                    continue
                if len(chain) >= 2 and chain[0] == "self" and chain[1] in init_nn_attrs:
                    violations.append(f"Calling wrapped nn module inside {scope_name}: self.{chain[1]}()")
                if chain[0] in f_aliases and len(chain) >= 2:
                    violations.append(f"Fallback op delegation not allowed inside {scope_name}: {'.'.join(chain)}")
                if chain[0] in {"torch", "nn"} and chain[-1] in (FORBIDDEN_TORCH_METHODS | FORBIDDEN_NN_CLASSES):
                    violations.append(
                        f"Fallback op/layer delegation not allowed inside {scope_name}: {'.'.join(chain)}"
                    )
                if len(chain) >= 2 and chain[-1] in FORBIDDEN_TORCH_METHODS and chain[0] != "tl":
                    violations.append(
                        f"Fallback tensor method delegation not allowed inside {scope_name}: {'.'.join(chain)}"
                    )

    # Verify reachability: forward() or its helper call graph must actually invoke a Triton/CUDA kernel
    kernel_invoked = False
    if model_new_node is not None and "forward" in method_nodes:
        visited_funcs: set[str] = set()
        queue: list[ast.AST] = [method_nodes["forward"]]
        if "__init__" in method_nodes:
            # Allow __init__ storing compiled extension on self.*
            for sub in ast.walk(method_nodes["__init__"]):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                    chain = _attr_chain(sub.value.func)
                    if (chain and chain[0] in load_inline_aliases) or (len(chain) >= 2 and chain[-1] == "load_inline"):
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                cuda_ext_vars.add(f"self.{tgt.attr}")

        while queue:
            cur = queue.pop()
            names, self_methods = _collect_call_targets(cur)
            if names & triton_kernel_names:
                kernel_invoked = True
            for ext_name in cuda_ext_vars:
                if any(n == ext_name or n.startswith(ext_name + ".") for n in names):
                    kernel_invoked = True
            if has_cuda_inline and (names & load_inline_aliases or any("load_inline" in n for n in names)):
                kernel_invoked = True
            for n in names:
                if n in top_level_funcs and n not in visited_funcs:
                    visited_funcs.add(n)
                    queue.append(top_level_funcs[n])
            for m in self_methods:
                key = f"self.{m}"
                if m in method_nodes and key not in visited_funcs:
                    visited_funcs.add(key)
                    queue.append(method_nodes[m])

        if (has_triton_jit or has_cuda_inline) and not kernel_invoked:
            violations.append("Defined Triton/CUDA kernel is never invoked from ModelNew.forward() call graph")

    deduped = list(dict.fromkeys(violations))
    return AntiHackReport(
        ok=len(deduped) == 0,
        has_triton_kernel=has_triton_jit,
        has_cuda_inline=has_cuda_inline,
        kernel_invoked=kernel_invoked,
        violations=deduped,
    )
