"""
Evaluate saved GRPO LoRA checkpoints on held-out `synth/val.jsonl` (`fp32` + `bf16`)
and merge the highest-scoring non-collapsed checkpoint into `/workspace/checkpoints/final_merged`.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

from train.eval_runner import evaluate_synth_val


def _merge_adapter_to_dir(base_model: str, adapter_dir: Path, merged_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from verifier.model_cache import resolve_fast_model_path

    if (adapter_dir / "model.safetensors").exists() or (adapter_dir / "model.safetensors.index.json").exists():
        # Already a full merged checkpoint
        return adapter_dir

    # Adapter-only PEFT checkpoint: merge onto staged base/sft model
    fast_base = resolve_fast_model_path(base_model)
    tokenizer = AutoTokenizer.from_pretrained(fast_base)
    base = AutoModelForCausalLM.from_pretrained(fast_base, torch_dtype=torch.bfloat16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    del merged, peft_model, base
    gc.collect()
    return merged_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Select & merge best GRPO checkpoint using synth/val")
    parser.add_argument("--base-model", default="/workspace/checkpoints/sft_merged")
    parser.add_argument("--grpo-dir", default="/workspace/checkpoints/grpo_run")
    parser.add_argument("--merged-dir", default="/workspace/checkpoints/final_merged")
    parser.add_argument("--val-jsonl", default="/workspace/data/curated/synth_val.jsonl")
    parser.add_argument("--max-tasks", type=int, default=60)
    args = parser.parse_args()

    grpo_p = Path(args.grpo_dir)
    ckpts = sorted(
        grpo_p.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    candidates: list[tuple[str, Path]] = []
    if Path(args.merged_dir).exists() and any(Path(args.merged_dir).glob("*.safetensors")):
        candidates.append(("final_merged_last", Path(args.merged_dir)))
    for ck in ckpts[-4:]:
        candidates.append((ck.name, ck))

    if not candidates:
        raise FileNotFoundError(f"No checkpoints found in {args.grpo_dir} or {args.merged_dir}")

    best_label = ""
    best_score = -1.0
    best_dir: Path | None = None
    scores_report = {}

    for label, path in candidates:
        stage_merged = Path("/tmp") / f"eval_merge_{label}"
        shutil.rmtree(stage_merged, ignore_errors=True)
        eval_model_dir = _merge_adapter_to_dir(args.base_model, path, stage_merged)
        rep_think = evaluate_synth_val(
            model_path=str(eval_model_dir),
            val_jsonl=args.val_jsonl,
            max_tasks=args.max_tasks,
            max_tokens=2560,
            temperature=0.6,
            output_json=f"/workspace/eval_runs/ckpt_select_{label}_think.json",
        )
        rep_direct = evaluate_synth_val(
            model_path=str(eval_model_dir),
            val_jsonl=args.val_jsonl,
            max_tasks=args.max_tasks,
            max_tokens=2560,
            temperature=0.0,
            output_json=f"/workspace/eval_runs/ckpt_select_{label}_direct.json",
        )
        mode_best, rep = (
            ("think", rep_think)
            if (rep_think["fast_p_rate"], rep_think["correct_rate"]) >= (rep_direct["fast_p_rate"], rep_direct["correct_rate"])
            else ("direct", rep_direct)
        )
        # Composite selection score: Verified Correctness + Fast_1.0 bonus + mean speedup
        score = rep["correct_rate"] * 1.0 + rep["fast_p_rate"] * 1.5 + 0.1 * rep["mean_speedup_correct"]
        scores_report[label] = {
            "best_mode": mode_best,
            "score": round(score, 4),
            "compiled_rate": rep["compiled_rate"],
            "correct_rate": rep["correct_rate"],
            "fast_p_rate": rep["fast_p_rate"],
            "mean_speedup_correct": rep["mean_speedup_correct"],
            "latency": rep.get("latency", {}),
        }
        print(f"[Select] {label}: score={score:.4f} | {scores_report[label]}")
        if score > best_score:
            if best_dir is not None and str(best_dir).startswith("/tmp/eval_merge_"):
                shutil.rmtree(best_dir, ignore_errors=True)
            best_score = score
            best_label = label
            best_dir = eval_model_dir if str(eval_model_dir) != str(args.merged_dir) else path
        elif str(eval_model_dir).startswith("/tmp/eval_merge_"):
            shutil.rmtree(eval_model_dir, ignore_errors=True)

    final_p = Path(args.merged_dir)
    if best_dir is not None and str(best_dir) != str(final_p):
        # Preserve original final_merged_last backup before replacing with winning checkpoint
        if final_p.exists():
            bak = final_p.parent / "final_merged_last"
            shutil.rmtree(bak, ignore_errors=True)
            shutil.move(str(final_p), str(bak))
        from verifier.model_cache import copy_dir_nostat
        copy_dir_nostat(best_dir, final_p)
    shutil.rmtree(Path("/tmp") / f"eval_merge_{best_label}", ignore_errors=True)

    summary_p = Path("/workspace/eval_runs/checkpoint_selection.json")
    summary_p.parent.mkdir(parents=True, exist_ok=True)
    summary_p.write_text(
        json.dumps({"best_checkpoint": best_label, "best_score": round(best_score, 4), "candidates": scores_report}, indent=2),
        encoding="utf-8",
    )
    print(f"[Select] Winner -> {best_label} (score={best_score:.4f}), copied to {final_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
