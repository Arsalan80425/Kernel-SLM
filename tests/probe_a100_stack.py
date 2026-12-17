"""
Programmatic inspection of TRL/Unsloth/vLLM signatures, HuggingFace model candidates
(`Qwen/Qwen3-8B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3-14B`), and external dataset schemas
(`GPUMODE/KernelBook`, `ByteDance-Seed/cudaLLM-data`).

Strictly isolated from `eval/` to preserve zero data leakage.
"""

from __future__ import annotations

import gc
import inspect
import json
from pathlib import Path


def inspect_rl_apis() -> dict:
    from unsloth import FastLanguageModel, PatchFastRL

    PatchFastRL("GRPO", FastLanguageModel)
    import trl
    from trl import GRPOConfig, GRPOTrainer

    cfg_sig = inspect.signature(GRPOConfig.__init__)
    trainer_sig = inspect.signature(GRPOTrainer.__init__)
    flm_sig = inspect.signature(FastLanguageModel.from_pretrained)

    info = {
        "trl_version": getattr(trl, "__version__", "unknown"),
        "grpo_config_params": list(cfg_sig.parameters.keys()),
        "grpo_trainer_params": list(trainer_sig.parameters.keys()),
        "fast_lm_params": list(flm_sig.parameters.keys()),
    }
    print("=== API SIGNATURES ===")
    print(json.dumps(info, indent=2))
    return info


def inspect_external_datasets() -> dict:
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq

    ext_dir = Path("/workspace/data/external")
    ext_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for repo_id, wanted in [
        ("GPUMODE/KernelBook", ["dataset_permissive.parquet"]),
        ("ByteDance-Seed/cudaLLM-data", ["sft_cuda_llm_r1.parquet", "rl_cuda_llm_0424.parquet"]),
    ]:
        files = list_repo_files(repo_id=repo_id, repo_type="dataset")
        repo_info = {"available_files": files[:30], "downloaded": {}}
        for rel in wanted:
            matches = [f for f in files if f == rel or f.endswith("/" + rel)]
            if not matches:
                matches = [f for f in files if rel.replace(".parquet", "") in f and f.endswith(".parquet")]
            if matches:
                target = matches[0]
                local_path = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=target,
                        repo_type="dataset",
                        local_dir=str(ext_dir / repo_id.replace("/", "__")),
                    )
                )
                pf = pq.ParquetFile(str(local_path))
                first_row = pf.read_row_group(0).slice(0, 1).to_pylist()[0]
                repo_info["downloaded"][target] = {
                    "num_rows": pf.metadata.num_rows,
                    "columns": list(pf.schema.names),
                    "sample_lengths": {k: len(str(v)) for k, v in first_row.items()},
                    "local_path": str(local_path),
                }
        summary[repo_id] = repo_info

    print("=== EXTERNAL DATASETS ===")
    print(json.dumps(summary, indent=2))
    return summary


def probe_models() -> dict:
    import torch
    from unsloth import FastLanguageModel, PatchFastRL

    PatchFastRL("GRPO", FastLanguageModel)
    candidates = ["Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3-14B"]
    results = {}

    for model_name in candidates:
        print(f"\n--- Probing {model_name} ---")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=5632,
                load_in_4bit=False,
                fast_inference=True,
                max_lora_rank=32,
                gpu_memory_utilization=0.45 if "14B" not in model_name else 0.48,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=32,
                lora_alpha=64,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
            alloc_gb = torch.cuda.memory_allocated() / (1024**3)
            reserved_gb = torch.cuda.memory_reserved() / (1024**3)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            # Quick vLLM fast_generate sanity test
            from vllm import SamplingParams

            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": "Write a 3-line Triton vector add kernel in Python."}],
                tokenize=False,
                add_generation_prompt=True,
            )
            out = model.fast_generate([prompt], sampling_params=SamplingParams(max_tokens=128, temperature=0.0))
            gen_text = out[0].outputs[0].text
            results[model_name] = {
                "ok": True,
                "total_params_b": round(total_params / 1e9, 3),
                "trainable_params_m": round(trainable_params / 1e6, 2),
                "alloc_gb": round(alloc_gb, 2),
                "reserved_gb": round(reserved_gb, 2),
                "peak_gb": round(peak_gb, 2),
                "headroom_gb": round(80.0 - reserved_gb, 2),
                "fast_generate_ok": bool(gen_text.strip()),
                "chat_template_has_think": "<think>" in gen_text or "enable_thinking" in str(getattr(tokenizer, "chat_template", "")),
            }
            del model, tokenizer
        except Exception as exc:
            results[model_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        gc.collect()
        torch.cuda.empty_cache()

    print("=== MODEL PROBE RESULTS ===")
    print(json.dumps(results, indent=2))
    out_file = Path("/workspace/probe_env_and_data.json")
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> int:
    inspect_rl_apis()
    inspect_external_datasets()
    probe_models()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
