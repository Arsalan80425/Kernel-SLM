"""Print concise full-row examples of KernelBook and cudaLLM-data for zero-guesswork parser design."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    import pyarrow.parquet as pq

    samples = {}
    kb = pq.ParquetFile("/workspace/data/external/GPUMODE__KernelBook/dataset_permissive.parquet")
    samples["KernelBook_row0"] = kb.read_row_group(0).slice(0, 2).to_pylist()

    sft = pq.ParquetFile("/workspace/data/external/ByteDance-Seed__cudaLLM-data/sft_cuda_llm_r1.parquet")
    r_sft = sft.read_row_group(0).slice(0, 1).to_pylist()[0]
    samples["cudaLLM_sft_row0"] = {
        "prompts_tail": r_sft["prompts"][-1800:],
        "responses_head": r_sft["responses"][:1200],
        "responses_tail": r_sft["responses"][-1800:],
    }

    rl = pq.ParquetFile("/workspace/data/external/ByteDance-Seed__cudaLLM-data/rl_cuda_llm_0424.parquet")
    r_rl = rl.read_row_group(0).slice(0, 2).to_pylist()
    samples["cudaLLM_rl_rows"] = [{"ops": r["ops"], "level": r["level"], "py_code": r["py_code"]} for r in r_rl]

    out = json.dumps(samples, indent=2, default=str)
    Path("/workspace/data/external/schema_samples_full.json").write_text(out, encoding="utf-8")
    print(out[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
