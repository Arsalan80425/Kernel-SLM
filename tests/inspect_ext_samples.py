"""Quickly inspect container /tmp /dev/shm disk and first sample row format of external Parquet files."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def main() -> int:
    print("=== DISK SPACE ===")
    print(subprocess.check_output(["df", "-h", "/", "/tmp", "/dev/shm", "/workspace"], text=True))

    import pyarrow.parquet as pq

    files = [
        "/workspace/data/external/GPUMODE__KernelBook/dataset_permissive.parquet",
        "/workspace/data/external/ByteDance-Seed__cudaLLM-data/sft_cuda_llm_r1.parquet",
        "/workspace/data/external/ByteDance-Seed__cudaLLM-data/rl_cuda_llm_0424.parquet",
    ]
    out = {}
    for fp in files:
        p = Path(fp)
        if not p.exists():
            out[fp] = "MISSING"
            continue
        pf = pq.ParquetFile(str(p))
        row = pf.read_row_group(0).slice(0, 2).to_pylist()[0]
        preview = {}
        for k, v in row.items():
            s = json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v)
            preview[k] = {"type": type(v).__name__, "len": len(s), "head": s[:350]}
        out[p.name] = {"num_rows": pf.metadata.num_rows, "preview": preview}

    text = json.dumps(out, indent=2)
    print("=== SAMPLE PREVIEWS ===")
    print(text)
    Path("/workspace/data/external/schema_preview.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
