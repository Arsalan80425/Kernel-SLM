"""
Dataset generator producing out-of-distribution procedural PyTorch tasks for SFT and GRPO.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from synth.families import FAMILY_BUILDERS, SynthTaskSpec


def generate_task(seed: int, index: int, family: str | None = None) -> SynthTaskSpec:
    rng = random.Random(seed)
    names = sorted(FAMILY_BUILDERS.keys())
    chosen = family if family is not None else names[index % len(names)]
    if chosen not in FAMILY_BUILDERS:
        raise ValueError(f"Unknown family '{chosen}'. Expected one of {names}")
    return FAMILY_BUILDERS[chosen](rng, index)


def _validate_ast(code: str) -> None:
    tree = ast.parse(code)
    top_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    required = {"Model", "get_init_inputs", "get_inputs"}
    missing = required - top_names
    if missing:
        raise ValueError(f"Generated reference code missing required symbols: {missing}")


def generate_dataset(
    *,
    num_train: int = 4000,
    num_val: int = 300,
    seed: int = 20261215,
    output_dir: str | Path = "/workspace/data/synth",
) -> tuple[Path, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_path = out_path / "train.jsonl"
    val_path = out_path / "val.jsonl"

    seen_hashes: set[str] = set()
    families = sorted(FAMILY_BUILDERS.keys())

    def _emit_split(count: int, split_seed_offset: int, dest: Path) -> None:
        records: list[dict] = []
        attempt = 0
        while len(records) < count:
            fam = families[(len(records) + attempt) % len(families)]
            spec = generate_task(
                seed=seed + split_seed_offset + attempt * 131,
                index=split_seed_offset + len(records),
                family=fam,
            )
            attempt += 1
            digest = hashlib.sha256(spec.reference_code.encode("utf-8")).hexdigest()[:16]
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            _validate_ast(spec.reference_code)
            _validate_ast(spec.dynamic_shape_code)
            row = asdict(spec)
            row["code_sha256"] = digest
            records.append(row)

        # Curriculum sort: difficulty 1 -> 2 -> 3 while preserving within-bucket mix
        records.sort(key=lambda r: (r["difficulty"], r["task_id"]))
        with dest.open("w", encoding="utf-8") as fh:
            for row in records:
                fh.write(json.dumps(row) + "\n")

    _emit_split(num_train, 0, train_path)
    _emit_split(num_val, 100_000, val_path)
    return train_path, val_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate zero-leakage synthetic PyTorch kernel tasks")
    parser.add_argument("--num-train", type=int, default=4000)
    parser.add_argument("--num-val", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--output-dir", default="/workspace/data/synth")
    args = parser.parse_args()

    tr, va = generate_dataset(
        num_train=args.num_train,
        num_val=args.num_val,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Generated train={tr} ({args.num_train}), val={va} ({args.num_val})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
