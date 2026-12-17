"""
Stage 1b: Supervised Fine-Tuning (SFT) warm-up on curated verified synthetic + real
decontaminated kernel trajectories (`LoRA r=64, alpha=128, bf16, max_seq_len=6144`).
"""

from __future__ import annotations

import argparse
import inspect
import shutil
from pathlib import Path


def _stage_local_model(model_path: str) -> str:
    src = Path(model_path)
    if not src.exists() or not src.is_dir():
        return model_path
    try:
        free_gb = shutil.disk_usage("/tmp").free / (1024**3)
        needed_gb = sum(f.stat().st_size for f in src.rglob("*") if f.is_file()) / (1024**3)
        if free_gb >= max(24.0, needed_gb * 1.3):
            dst = Path("/tmp") / f"staged_{src.name}"
            if not dst.exists():
                print(f"[Stage] Copying {src} ({needed_gb:.1f} GiB) -> {dst}")
                shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
            return str(dst)
    except Exception as exc:
        print(f"[Stage] Skipping local model staging ({exc})")
    return model_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Unsloth SFT warm-up for Kernel-SLM")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--sft-data",
        nargs="+",
        default=["/workspace/data/curated/sft_verified_all.jsonl"],
        help="One or more curated SFT JSONL files containing `messages` lists",
    )
    parser.add_argument("--output-dir", default="/workspace/checkpoints/sft_adapter")
    parser.add_argument("--merged-dir", default="/workspace/checkpoints/sft_merged")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--resume-from-checkpoint", default="auto", help="'auto', path, or 'none'")
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    from datasets import concatenate_datasets, load_dataset
    from trl import SFTConfig, SFTTrainer
    from verifier.model_cache import copy_dir_nostat, resolve_fast_model_path

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.merged_dir).mkdir(parents=True, exist_ok=True)

    parts = []
    for p in args.sft_data:
        if Path(p).exists() and Path(p).stat().st_size > 0:
            parts.append(load_dataset("json", data_files=p, split="train"))
    if not parts:
        raise FileNotFoundError(f"No non-empty SFT datasets found in {args.sft_data}")

    ds = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    ds = ds.shuffle(seed=42)
    print(f"[SFT] Loaded {len(ds)} curated verified trajectories from {len(parts)} source(s)")

    staged_model = resolve_fast_model_path(args.base_model)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=staged_model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    def format_row(example: dict) -> dict:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = ds.map(format_row, remove_columns=[c for c in ds.column_names if c != "text"])
    if args.val_ratio > 0 and len(ds) >= 40:
        split = ds.train_test_split(test_size=args.val_ratio, seed=42)
        train_ds, val_ds = split["train"], split["test"]
    else:
        train_ds, val_ds = ds, None

    est_steps = max(1, (len(train_ds) // max(1, args.batch_size * args.grad_accum)) * args.epochs)
    warmup_steps_int = max(2, int(round(est_steps * 0.05)))
    cfg_sig = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    cfg_kwargs: dict = {
        "output_dir": args.output_dir,
        "dataset_text_field": "text",
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "bf16": True,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "save_total_limit": 4,
        "optim": "adamw_8bit",
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps_int,
        "report_to": "none",
    }
    if "max_seq_length" in cfg_sig:
        cfg_kwargs["max_seq_length"] = args.max_seq_len
    elif "max_length" in cfg_sig:
        cfg_kwargs["max_length"] = args.max_seq_len
    if val_ds is not None:
        if "eval_strategy" in cfg_sig:
            cfg_kwargs["eval_strategy"] = "epoch"
        elif "evaluation_strategy" in cfg_sig:
            cfg_kwargs["evaluation_strategy"] = "epoch"
        cfg_kwargs["load_best_model_at_end"] = True
    filtered_cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_sig}

    trainer_sig = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    trainer_kwargs: dict = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": SFTConfig(**filtered_cfg_kwargs),
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    resume_arg: str | None = None
    if args.resume_from_checkpoint == "auto":
        ckpts = sorted(
            Path(args.output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
        )
        if ckpts:
            resume_arg = str(ckpts[-1])
            print(f"[SFT] Auto-resuming from {resume_arg}")
    elif args.resume_from_checkpoint and args.resume_from_checkpoint != "none":
        resume_arg = args.resume_from_checkpoint
    trainer.train(resume_from_checkpoint=resume_arg)

    model.save_pretrained(args.output_dir)
    tmp_merge = Path("/tmp/_sft_merged_export")
    shutil.rmtree(tmp_merge, ignore_errors=True)
    model.save_pretrained_merged(
        str(tmp_merge),
        tokenizer,
        save_method="merged_16bit",
    )
    copy_dir_nostat(tmp_merge, args.merged_dir)
    shutil.rmtree(tmp_merge, ignore_errors=True)
    print(f"Saved SFT adapter -> {args.output_dir} and merged 16-bit model -> {args.merged_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
