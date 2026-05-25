#!/usr/bin/env python3
"""
run_all_evals.py — 批量对五个范式执行 SciCode 官方评测脚本

目录结构假设（与 run_paradigm.py 生成一致）：
  generated_code/
    chain/qwen3:8b/without_background/*.py
    hier/qwen3:8b/without_background/*.py
    graph/qwen3:8b/without_background/*.py
    magent/qwen3:8b/without_background/*.py
    dynamic/qwen3:8b/without_background/*.py

运行方式：
  # 全量跑（test split）
  python run_all_evals.py --model qwen3:8b --split test

  # 只跑某几个范式
  python run_all_evals.py --model qwen3:8b --paradigms chain hier

  # validation split + with_background
  python run_all_evals.py --model qwen3:8b --split validation --with-background
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# ── 与 run_paradigm.py 保持一致 ──────────────────────────────────────────────
ALL_PARADIGMS = ["chain", "hier", "graph", "magent", "dynamic"]

BASE_DIR        = Path("/home/rtt/code/SciCode-main")
CODE_BASE       = BASE_DIR / "eval_results" / "generated_code"
LOG_BASE        = BASE_DIR / "eval_results" / "logs"
OUTPUT_BASE     = BASE_DIR / "eval_results" / "test_results"
EVAL_SCRIPT     = BASE_DIR / "eval" / "scripts" / "test_generated_code.py"


def run_eval_for_paradigm(paradigm: str, model: str, split: str,
                           with_background: bool, dry_run: bool) -> dict:
    """
    调用官方 test_generated_code.py，为单个范式执行评测。

    官方脚本内部会做：
      code_dir_ = code_dir / model_name / background_dir
    因此我们把 --code-dir 设为 CODE_BASE/paradigm，
    --model 设为 model（不含范式前缀），
    这样最终路径就是：
      CODE_BASE/paradigm/model/without_background/
    """
    paradigm_code_dir  = CODE_BASE / paradigm
    paradigm_log_dir   = LOG_BASE  / paradigm
    paradigm_output_dir = OUTPUT_BASE / paradigm

    cmd = [
        sys.executable,
        str(EVAL_SCRIPT),
        "--model",      model,
        "--split",      split,
        "--code-dir",   str(paradigm_code_dir),
        "--log-dir",    str(paradigm_log_dir),
        "--output-dir", str(paradigm_output_dir),
    ]
    if with_background:
        cmd.append("--with-background")

    bg_tag = "with_background" if with_background else "without_background"
    result_txt = paradigm_output_dir / f"{model}_{bg_tag}.txt"
    result_json = paradigm_output_dir / f"{model}_{bg_tag}.json"

    print(f"\n{'='*60}")
    print(f"  Paradigm : {paradigm.upper()}")
    print(f"  Model    : {model}")
    print(f"  Split    : {split}")
    print(f"  Code dir : {paradigm_code_dir / model / bg_tag}")
    print(f"{'='*60}")

    # 检查代码目录是否存在
    actual_code_path = paradigm_code_dir / model / bg_tag
    if not actual_code_path.exists():
        print(f"[SKIP] Code directory not found: {actual_code_path}")
        return {"paradigm": paradigm, "status": "skipped", "reason": "no code dir"}

    if dry_run:
        print(f"[DRY RUN] Would execute:\n  {' '.join(cmd)}")
        return {"paradigm": paradigm, "status": "dry_run"}

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(BASE_DIR), check=False,
                              capture_output=False, text=True)
        elapsed = time.time() - t0
        status = "success" if proc.returncode == 0 else f"exit_{proc.returncode}"
    except Exception as e:
        elapsed = time.time() - t0
        status = f"error: {e}"
        print(f"[ERROR] {e}")

    # 读取结果摘要（如果生成了）
    summary = ""
    if result_txt.exists():
        lines = result_txt.read_text().splitlines()
        summary = " | ".join(l for l in lines[:2] if l.strip())

    print(f"\n  → Status  : {status}")
    print(f"  → Elapsed : {elapsed:.1f}s")
    if summary:
        print(f"  → Result  : {summary}")

    return {
        "paradigm": paradigm,
        "status": status,
        "elapsed_sec": round(elapsed, 1),
        "summary": summary,
        "result_txt": str(result_txt) if result_txt.exists() else None,
        "result_json": str(result_json) if result_json.exists() else None,
    }


def print_final_table(results: list[dict], model: str) -> None:
    """打印汇总表，并提示如何运行 collect_metrics.py"""
    print(f"\n\n{'='*65}")
    print(f"  FINAL SUMMARY — Model: {model}")
    print(f"{'='*65}")
    print(f"{'Paradigm':<12}  {'Status':<18}  {'Time':>7}  Result")
    print("-" * 65)
    for r in results:
        elapsed = f"{r.get('elapsed_sec', 0):.1f}s" if "elapsed_sec" in r else "—"
        summary = r.get("summary", r.get("reason", ""))
        print(f"{r['paradigm']:<12}  {r['status']:<18}  {elapsed:>7}  {summary}")
    print(f"{'='*65}")

    # 指引下一步
    print("\nNext: aggregate metrics across paradigms:")
    print(f"  python collect_metrics.py --model {model}")
    print(f"\nOr read individual result files under:")
    print(f"  {OUTPUT_BASE}/<paradigm>/")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", default="qwen3:8b",
        help="Model short name (must match the folder name under each paradigm dir)"
    )
    parser.add_argument(
        "--split", default="test", choices=["test", "validation"],
        help="Dataset split"
    )
    parser.add_argument(
        "--paradigms", nargs="+", default=ALL_PARADIGMS,
        choices=ALL_PARADIGMS,
        help="Which paradigms to evaluate (default: all five)"
    )
    parser.add_argument(
        "--with-background", action="store_true",
        help="Use with_background variant"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing"
    )
    args = parser.parse_args()

    # 检查评测脚本存在
    if not EVAL_SCRIPT.exists():
        print(f"ERROR: Eval script not found: {EVAL_SCRIPT}")
        print("Make sure you are pointing to the correct SciCode-main directory.")
        sys.exit(1)

    print(f"\nSciCode Batch Evaluation")
    print(f"  Paradigms : {args.paradigms}")
    print(f"  Model     : {args.model}")
    print(f"  Split     : {args.split}")
    print(f"  Eval dir  : {OUTPUT_BASE}")

    all_results = []
    for paradigm in args.paradigms:
        result = run_eval_for_paradigm(
            paradigm=paradigm,
            model=args.model,
            split=args.split,
            with_background=args.with_background,
            dry_run=args.dry_run,
        )
        all_results.append(result)

    print_final_table(all_results, args.model)


if __name__ == "__main__":
    main()
