#!/usr/bin/env python3
"""
run_paradigm.py — 用五种任务分解范式驱动 SciCode 评测

用法：
  python run_paradigm.py --paradigm chain   --model ollama/qwen3:32b
  python run_paradigm.py --paradigm hier    --model ollama/qwen3:32b
  python run_paradigm.py --paradigm graph   --model ollama/qwen3:32b
  python run_paradigm.py --paradigm magent  --model ollama/qwen3:32b
  python run_paradigm.py --paradigm dynamic --model ollama/qwen3:32b

  # 快速 pilot（5 题）
  python run_paradigm.py --paradigm chain --model ollama/qwen3:8b --max-problems 5
"""

import argparse
import sys
import time
from pathlib import Path
from functools import partial

sys.path.insert(0, str(Path(__file__).parent / "src"))

from scicode.parse.parse import read_from_hf_dataset
from scicode.gen.models import extract_python_script

PARADIGM_MAP = {
    "baseline": (None,                         "BASELINE"),   # T0: no system prompt
    "baseline": (None,                         "BASELINE"),   # T0: no system prompt
    "chain":    ("T1_chain_system.txt",        "CHAIN"),
    "hier":     ("T2_hierarchical_system.txt", "HIERARCHICAL"),
    "graph":    ("T3_graph_system.txt",        "GRAPH"),
    "magent":   ("T4_multiagent_system.txt",   "MULTI_AGENT"),
    "dynamic":  ("T5_dynamic_system.txt",      "DYNAMIC"),
}

PROMPT_TEMPLATE = Path("eval", "data", "background_comment_template.txt").read_text()


def generate_ollama_response(prompt: str, *, model: str = "qwen3:32b",
                              temperature: float = 0.0,
                              system_prompt: str = "",
                              timeout: int = 900) -> str:
    """调用本地 Ollama OpenAI-compatible API"""
    import requests
    url = "http://localhost:11434/v1/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def load_system_prompt(paradigm: str) -> str:
    fname, _ = PARADIGM_MAP[paradigm]
    if fname is None:               # T0 baseline: no system prompt
        return ""
    if fname is None:               # T0 baseline: no system prompt
        return ""
    path = Path("paradigm_prompts") / fname
    if not path.exists():
        raise FileNotFoundError(
            f"System prompt file not found: {path}\n"
            f"Please create it following the guide."
        )
    return path.read_text(encoding="utf-8")


def generate_for_problem(prob_data: dict, paradigm: str, model: str,
                          output_dir: Path, temperature: float = 0.0,
                          timeout: int = 900) -> dict:
    """
    对单道题的所有 sub-steps 生成代码。
    返回 {prob_id, steps_total, steps_ok, steps_failed}
    """
    prob_id = prob_data["problem_id"]
    steps = len(prob_data["sub_steps"])
    system_prompt = load_system_prompt(paradigm)

    model_short = Path(model).parts[-1] if "/" in model else model
    out_subdir = output_dir / paradigm / model_short / "without_background"
    out_subdir.mkdir(parents=True, exist_ok=True)

    actual_model = model.removeprefix("ollama/") if model.startswith("ollama/") else model

    previous_code_list = []
    steps_ok = 0
    steps_failed = 0

    for step_idx in range(steps):
        num_steps = step_idx + 1
        out_file = out_subdir / f"{prob_id}.{num_steps}.py"

        if out_file.exists():
            print(f"    [SKIP] {prob_id}.{num_steps} (already exists)")
            existing = out_file.read_text(encoding="utf-8")
            # 从已有文件中提取当前 step 的函数代码（简单取最后一个函数块）
            previous_code_list.append(existing)
            steps_ok += 1
            continue

        # 构造 user prompt — 全链路 None 防护（数据集任何字段都可能为 None）
        def _s(v): return str(v) if v is not None else ""

        prev_parts = []
        for i, prev_sub in enumerate(prob_data["sub_steps"][:step_idx]):
            desc_i = _s(prev_sub.get("step_description_prompt"))
            if desc_i:
                prev_parts.append(desc_i)
            if i < len(previous_code_list):
                prev_parts.append(previous_code_list[i] if previous_code_list[i] is not None else "# (previous step failed)")
            prev_parts.append("------")

        problem_steps_str = "\n\n".join(prev_parts[:-1]) if len(prev_parts) > 1 else ""
        sub = prob_data["sub_steps"][step_idx]
        desc   = sub.get("step_description_prompt") or ""
        header = sub.get("function_header") or ""
        ret    = sub.get("return_line") or ""
        next_step_str = "\n\n".join(p for p in [desc, header, ret] if p)
        dependencies = prob_data.get("required_dependencies") or ""

        user_prompt = PROMPT_TEMPLATE.format(
            problem_steps_str=problem_steps_str,
            next_step_str=next_step_str,
            dependencies=dependencies,
        )

        print(f"    Generating {prob_id}.{num_steps}/{steps} ...", end="", flush=True)
        t0 = time.time()
        try:
            response = generate_ollama_response(
                user_prompt,
                model=actual_model,
                temperature=temperature,
                system_prompt=system_prompt,
                timeout=timeout,
            )
            code = extract_python_script(response)
            # Fix: filter None entries before joining
            safe_prev = [c for c in previous_code_list if c is not None]
            prev_code_str = "\n".join(safe_prev)
            full_content = f"{dependencies}\n{prev_code_str}\n{code}"
            out_file.write_text(full_content, encoding="utf-8")
            previous_code_list.append(code)
            elapsed = time.time() - t0
            print(f" OK ({elapsed:.1f}s)")
            steps_ok += 1
        except Exception as e:
            elapsed = time.time() - t0
            print(f" ERROR ({elapsed:.1f}s): {e}")
            previous_code_list.append(None)
            steps_failed += 1

    return {
        "prob_id": prob_id,
        "steps_total": steps,
        "steps_ok": steps_ok,
        "steps_failed": steps_failed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paradigm", choices=list(PARADIGM_MAP.keys()), required=True,
                        help="Decomposition paradigm (T1–T5)")
    parser.add_argument("--model", default="ollama/qwen3:32b",
                        help="Model identifier, e.g. ollama/qwen3:32b")
    parser.add_argument("--split", default="test", choices=["test", "validation"],
                        help="Dataset split")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("eval_results", "generated_code"),
                        help="Root output directory")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Generation temperature")
    parser.add_argument("--max-problems", type=int, default=None,
                        help="Limit problems for pilot runs (e.g. 5)")
    parser.add_argument("--timeout", type=int, default=900,
                        help="Per-request HTTP timeout in seconds (default: 900). "
                             "Increase for large models or complex steps.")
    args = parser.parse_args()

    _, tag = PARADIGM_MAP[args.paradigm]
    print(f"\n{'='*60}")
    print(f"  SciCode Experiment")
    print(f"  Paradigm : {args.paradigm.upper()} ({tag})")
    print(f"  Model    : {args.model}")
    print(f"  Split    : {args.split}")
    if args.max_problems:
        print(f"  Max prob : {args.max_problems} (pilot mode)")
    print(f"{'='*60}\n")

    # Verify system prompt exists before loading dataset
    load_system_prompt(args.paradigm)

    data = read_from_hf_dataset(args.split)
    total_ok, total_failed, total_steps = 0, 0, 0

    for i, problem in enumerate(data):
        if args.max_problems and i >= args.max_problems:
            break
        prob_id = problem["problem_id"]
        n_steps = len(problem["sub_steps"])
        print(f"[{i+1}] Problem {prob_id} ({n_steps} sub-steps)")
        result = generate_for_problem(
            problem, args.paradigm, args.model,
            args.output_dir, args.temperature, args.timeout
        )
        total_ok     += result["steps_ok"]
        total_failed += result["steps_failed"]
        total_steps  += result["steps_total"]

    scr = total_ok / total_steps if total_steps else 0.0
    print(f"\n{'='*60}")
    print(f"  Generation complete — Paradigm: {args.paradigm.upper()}")
    print(f"  SCR (Step Completion Rate): {scr:.4f}")
    print(f"  Steps OK / Total: {total_ok} / {total_steps}")
    print(f"  Steps Failed:     {total_failed}")
    print(f"{'='*60}")
    print(f"\nNext step: run eval/scripts/test_generated_code.py")
    print(f"  python eval/scripts/test_generated_code.py \\")
    print(f"      --model {args.paradigm}/{args.model.split('/')[-1]} \\")
    print(f"      --output-dir {args.output_dir} \\")
    print(f"      --result-dir eval_results/test_results \\")
    print(f"      --split {args.split}")


if __name__ == "__main__":
    main()