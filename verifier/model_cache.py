"""Stage local or cached HuggingFace models from slow CIFS `/workspace` to fast `/tmp` overlay."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def resolve_fast_model_path(model_name_or_path: str) -> str:
    """Copy a local model dir or cached HF snapshot into `/tmp/staged_<name>` for fast loads."""
    p = Path(model_name_or_path)
    src_dir: Path | None = p if p.exists() and p.is_dir() else None

    if src_dir is None:
        hf_home = Path(os.environ.get("HF_HOME", "/workspace/.cache/huggingface"))
        hub_dir = hf_home / "hub"
        candidates = [model_name_or_path]
        if model_name_or_path == "Qwen/Qwen3-8B":
            candidates.append("unsloth/Qwen3-8B")
        for cand in candidates:
            slug = "models--" + cand.replace("/", "--")
            snaps = hub_dir / slug / "snapshots"
            if snaps.exists():
                sub = sorted(snaps.iterdir())
                if sub and sub[-1].is_dir():
                    src_dir = sub[-1]
                    break

    if src_dir is None:
        return model_name_or_path

    try:
        free_gb = shutil.disk_usage("/tmp").free / (1024**3)
        needed_gb = sum(f.stat().st_size for f in src_dir.rglob("*") if f.is_file()) / (1024**3)
        if needed_gb > 0 and free_gb >= max(24.0, needed_gb * 1.3):
            tag = model_name_or_path.strip("/").replace("/", "__")
            dst = Path("/tmp") / f"staged_{tag}"
            if not dst.exists() or not any(dst.glob("*.safetensors")):
                print(f"[FastStage] Staging {src_dir} ({needed_gb:.1f} GiB) -> {dst}")
                shutil.copytree(src_dir, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
            return str(dst)
    except Exception as exc:
        print(f"[FastStage] Skipping staging ({exc})")
    return str(src_dir) if p.exists() else model_name_or_path


def copy_dir_nostat(src: str | Path, dst: str | Path) -> None:
    """Recursively copy a directory without copystat/chmod calls (Azure CIFS safe)."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    for item in src_path.rglob("*"):
        rel = item.relative_to(src_path)
        target = dst_path / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, target)

