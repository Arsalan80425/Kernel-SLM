"""Prepare a small, reproducible snapshot of the local evidence for Remotion."""

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def read(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def character_frames(source):
    # The picture and the Foley sample the same nonuniform typing clock.
    cues = json.loads((HERE / "src/cues.json").read_text(encoding="utf-8"))
    first, last = cues["code"]["typing"]
    elapsed = 0.0
    times = []
    for i, ch in enumerate(source):
        pause = {"\n": 6.2, ";": 4.6, ",": 2.3}.get(ch, 0.0)
        rate = 1 + math.sin(i * 0.12) * 0.26 + math.sin(i * 0.049) * 0.24
        seed = (math.sin(i * 121.37 + 31.17) * 8539.849) % 1
        elapsed += pause + (0.067 if ch == " " else rate * (0.51 + seed * 0.92))
        times.append(elapsed)
    return [math.ceil(first + (last - first) * (v / elapsed)) for v in times]


def measured_rates(name, run):
    """Round once from attempts and solved problems. Cross-check the summary."""
    n, k = run["num_problems"], run["num_samples"]
    standard = read(f"runs/{name}/eval_results.json")
    hidden = (
        read(f"runs/{name}/eval_results_hidden.json") if run["hidden_gated"] else {}
    )
    # These three degenerate L2 tasks are excluded by summarize_results.py.
    excluded = {23, 80, 83} if run["level"] == 2 else set()
    passed = []
    compiled = 0
    for key, sample in standard.items():
        pid = int(key.split("_")[0])
        if pid in excluded:
            continue
        compiled += int(sample["compiled"])
        if sample["correctness"] and hidden.get(key, {}).get("correctness"):
            passed.append(pid)
    best = len(set(passed)) / n
    single = len(passed) / (n * k)
    compile_rate = compiled / (n * k)
    assert round(best, 4) == run["best_of_n"]["correctness_rate"]
    assert round(single, 4) == run["pass_at_1"]["correctness_rate"]["mean"]
    assert round(compile_rate, 4) == run["pass_at_1"]["compiled_rate"]["mean"]
    return best, single, compile_rate


def prepare():
    summary = read("kb_summary.json")
    audit = read("../audit/leakage_audit_report.json")
    serving = read("serving_latency_bench.json")
    timings = read("timing/A100_80GB/baseline_time_torch_tf32.json")
    assert summary["hardware"] == "A100_80GB"
    data = {}
    for model in ("base", "sft", "rl_direct", "rl"):
        scores = {}
        for level in (1, 2):
            name = f"qwen3_8b_{model}_level{level}_test"
            run = summary["runs"][name]
            assert run["precision"] == "fp32"
            assert run["num_samples"] == (5 if model == "rl" else 1)
            if model != "base":
                assert run["hidden_gated"]
            best = run["best_of_n"]
            verified, pass1, compiled = measured_rates(name, run)
            scores[f"l{level}"] = {
                "verified": round(100 * verified, 1),
                "fast": f"{best['fast_p_1.0']:.1%}",
                "gmsr": f"{best['gmsr']:.2f}x",
                "compile": f"{compiled:.1%}",
                "pass1": f"{pass1:.1%}",
            }
        data[model] = scores
    # Training-source scan only. The audit lists RL prompt scans separately.
    external = audit["external_curation"]
    data["audit"] = {
        "scanned": external["KernelBook"]["scanned"]
        + external["cudaLLM_sft"]["scanned"],
        "clones": audit["ast_isomorphism_remaining"],
        "tasks": audit["eval_blacklist_files"],
        "threshold": f"{audit['ngram_threshold']:.2f}",
    }
    a, b = serving["baseline"], serving["speculative"]
    assert a["n_queries"] == b["n_queries"] and serving["speculative_error"] is None
    assert serving["speculative_config"]["method"] == "suffix"
    data["serving"] = {
        "suffix": serving["speculative_config"]["num_speculative_tokens"],
        "rate": [round(run["tok_per_s"], 1) for run in [a, b]],
        "time": [f"{run['mean_s']:.2f}s" for run in [a, b]],
        "gain": f"{b['speedup_vs_baseline']:.2f}x",
        "match": b["exact_text_match_rate"],
        "n": a["n_queries"],
    }
    source = (RESULTS / "showcase_kernels/l1_p88_s4.py").read_text(encoding="utf-8")
    data["kernel"] = re.search(
        r"^__global__ void gelu_kernel\(.*?^\}", source, re.MULTILINE | re.DOTALL
    )[0]
    (HERE / "src/typing.json").write_text(
        json.dumps(character_frames(data["kernel"])) + "\n", encoding="utf-8"
    )
    data["examples"] = []
    for level, name in [(1, "88_MinGPTNewGelu.py"), (2, "57_Conv2d_ReLU_HardSwish.py")]:
        key = name.split("_")[0] + "_4"
        trial = read(f"rl_l{level}_fp32.json")[key]
        hidden = read(f"rl_l{level}_fp32_hid.json")[key]
        assert trial["correctness"] and hidden["correctness"]
        assert (
            "4/4 hidden configs passed"
            in hidden["metadata"]["hidden_correctness_trials"]
        )
        t = trial["runtime"]
        ref = timings[f"level{level}"][name]["mean"]
        data["examples"].append(
            {
                "name": name,
                "time": f"{t:.3f}ms",
                "ref": f"{ref:.3f}ms",
                "gain": f"{ref / t:.2f}x",
            }
        )
    (HERE / "src/evidence.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    prepare()
