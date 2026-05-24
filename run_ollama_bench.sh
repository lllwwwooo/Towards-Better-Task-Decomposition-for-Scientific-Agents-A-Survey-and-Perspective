#!/usr/bin/env bash
# ============================================================
# OrchestrationBench × Ollama — 五范式全量测试脚本
# 使用方法（在 OrchestrationBench-main 目录下运行）:
#   bash config/ollama/run_ollama_bench.sh --pilot --model ollama_qwen3_30b --paradigm graph
#   bash config/ollama/run_ollama_bench.sh --pilot --model ollama_qwen3_30b
#   bash config/ollama/run_ollama_bench.sh --model ollama_qwen3_30b
#   bash config/ollama/run_ollama_bench.sh
# ============================================================
set -euo pipefail

detect_python() {
    if command -v python3 &>/dev/null; then echo "python3"
    elif command -v python &>/dev/null; then echo "python"
    else echo "找不到 python3/python，请先激活 conda 环境: conda activate orches" >&2; exit 1
    fi
}
PY=$(detect_python)
echo "Python: $($PY --version 2>&1)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="${BENCH_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
CONFIG_DIR="$BENCH_DIR/config"
DATA_EN="$BENCH_DIR/data/EN"
RESULTS_DIR="$BENCH_DIR/data/results"
MULTIAGENT_CFG="$CONFIG_DIR/base_config/multiagent_config.yaml"
INJECT_SCRIPT="$SCRIPT_DIR/inject_paradigm.py"

# judge 使用 Ollama 本地模型（无需 OpenAI key）
# 用体积较小的模型做 judge，节省显存，30B 模型做推理
JUDGE_MODEL="${JUDGE_MODEL:-qwen3:32b}"
JUDGE_URL="${JUDGE_URL:-http://localhost:11434/v1}"

echo "项目根目录: $BENCH_DIR"
echo "Judge 模型: $JUDGE_MODEL @ $JUDGE_URL"

if [[ ! -f "$INJECT_SCRIPT" ]]; then
    echo "找不到 inject_paradigm.py，请确认它和本脚本在同一目录: $SCRIPT_DIR"
    exit 1
fi

# ── 模型定义（alias → ollama模型名|API地址）─────────────────────────────────
declare -A MODEL_DEFS
MODEL_DEFS=(
    [ollama_qwen3_30b]="alibayram/Qwen3-30B-A3B-Instruct-2507:latest|http://localhost:11434/v1"
    # [ollama_qwen3_32b]="qwen3:32b|http://localhost:11434/v1"
    [ollama_qwen35_27b]="qwen3.5:27b|http://localhost:11434/v1"
    # [ollama_llama3_70b]="llama3:70b|http://localhost:11434/v1"
    [ollama_llama33_70b]="llama3.3:70b|http://localhost:11434/v1"
    [ollama_deepseek_r1_70b]="deepseek-r1:70b|http://localhost:11434/v1"
    # gpt-oss:120b = 65GB，单张 RTX 5090(32GB) 显存不足，Ollama 会自动 CPU offload
    # 速度极慢（每条场景约 5-15 分钟），建议只跑 --pilot 验证，或确认多卡环境后再全量
    # [ollama_gpt_oss_120b]="gpt-oss:120b|http://localhost:11434/v1"
)

MODELS_ALL=(ollama_qwen3_30b ollama_qwen3_32b ollama_qwen35_27b ollama_llama3_70b ollama_llama33_70b ollama_deepseek_r1_70b ollama_gpt_oss_120b)

# 各模型的 batch_size（120B 强制为 1）
declare -A MODEL_BATCH
MODEL_BATCH=(
    [ollama_qwen3_30b]=5
    [ollama_qwen3_32b]=5
    [ollama_qwen35_27b]=5
    [ollama_llama3_70b]=3
    [ollama_llama33_70b]=3
    [ollama_deepseek_r1_70b]=3
    [ollama_gpt_oss_120b]=1
)

PARADIGMS=(chain hierarchical graph multiagent dynamic)

PILOT_MODE=false
TARGET_MODEL=""
TARGET_PARADIGM=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pilot)    PILOT_MODE=true;      shift ;;
        --model)    TARGET_MODEL="$2";    shift 2 ;;
        --paradigm) TARGET_PARADIGM="$2"; shift 2 ;;
        --judge)    JUDGE_MODEL="$2";     shift 2 ;;
        -h|--help)  sed -n '2,8p' "$0" | sed 's/^# //'; exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

MAX_SCENARIOS_ARG=""
NUM_ITER=3
if $PILOT_MODE; then
    MAX_SCENARIOS_ARG="--max-scenarios 5"
    NUM_ITER=1
    echo "PILOT MODE: 每模型只跑 5 条场景，num_iter=1"
fi

if [[ -n "$TARGET_PARADIGM" ]]; then
    valid=false
    for p in "${PARADIGMS[@]}"; do [[ "$p" == "$TARGET_PARADIGM" ]] && valid=true; done
    if ! $valid; then
        echo "未知范式: $TARGET_PARADIGM  可选: ${PARADIGMS[*]}"; exit 1
    fi
fi

MODELS=("${MODELS_ALL[@]}")
[[ -n "$TARGET_MODEL" ]] && MODELS=("$TARGET_MODEL")

# ── 备份原始 multiagent_config ──────────────────────────────────────────────
BACKUP_CFG="${MULTIAGENT_CFG%.yaml}_BACKUP.yaml"
if [[ ! -f "$BACKUP_CFG" ]]; then
    cp "$MULTIAGENT_CFG" "$BACKUP_CFG"
    echo "已备份原始配置 → $BACKUP_CFG"
fi

restore_config() {
    $PY "$INJECT_SCRIPT" "$MULTIAGENT_CFG" restore 2>/dev/null || true
}
trap restore_config EXIT

# ── 生成指向 Ollama 的 eval_config（覆盖默认的 OpenAI judge）───────────────
OLLAMA_EVAL_CFG="$CONFIG_DIR/ollama/ollama_eval_config.yaml"
cat > "$OLLAMA_EVAL_CFG" << EVALCFG
# 自动生成 — 使用 Ollama 本地模型作为 judge，无需 OpenAI API key
judge:
  model:
    provider: opensource
    model: ${JUDGE_MODEL}
    base_url: ${JUDGE_URL}
    api_key: EMPTY
  generation_params:
    temperature: 0.3
    max_tokens: 12288
    top_p: 1.0
evaluation_params:
  agent_change_weight: 0.8
  status_change_weight: 0.2
EVALCFG
echo "已生成 Ollama judge 配置 → $OLLAMA_EVAL_CFG"

# ── 向 multiagent_config.yaml 的 llms 段注入模型条目 ────────────────────────
inject_llm_entry() {
    local alias="$1" model_name="$2" base_url="$3"
    $PY - "$MULTIAGENT_CFG" "$alias" "$model_name" "$base_url" << 'PYEOF'
import sys, re
cfg_path, alias, model_name, base_url = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
text = open(cfg_path, encoding="utf-8").read()
entry = (f"  {alias}:\n"
         f"    model: {model_name}\n"
         f"    base_url: {base_url}\n"
         f"    api_key: EMPTY\n"
         f"    provider: opensource\n")
text = re.sub(rf"  {re.escape(alias)}:\n(?:    [^\n]+\n)*", "", text)
text = re.sub(r"(llms:\n)", r"\1" + entry, text, count=1)
open(cfg_path, "w", encoding="utf-8").write(text)
print(f"llms 条目已注入: {alias} -> {model_name}")
PYEOF
}

# ── 主循环 ──────────────────────────────────────────────────────────────────
for model_alias in "${MODELS[@]}"; do
    if [[ -z "${MODEL_DEFS[$model_alias]+x}" ]]; then
        echo "未定义模型: $model_alias — 跳过"; continue
    fi

    IFS='|' read -r ollama_model base_url <<< "${MODEL_DEFS[$model_alias]}"
    batch_size="${MODEL_BATCH[$model_alias]:-3}"

    echo ""
    echo "════════════════════════════════════════════════"
    echo "模型: $model_alias  (batch_size=${batch_size})"
    echo "   Ollama模型: $ollama_model"
    echo "════════════════════════════════════════════════"

    inject_llm_entry "$model_alias" "$ollama_model" "$base_url"

    for paradigm in "${PARADIGMS[@]}"; do
        [[ -n "$TARGET_PARADIGM" && "$paradigm" != "$TARGET_PARADIGM" ]] && continue

        echo ""
        echo "  ┌─ 范式: $paradigm"
        RESULTS_PATH="$RESULTS_DIR/${model_alias}/${paradigm}"
        mkdir -p "$RESULTS_PATH"

        echo "  │ [inject] 注入 $paradigm 范式规则..."
        $PY "$INJECT_SCRIPT" "$MULTIAGENT_CFG" "$paradigm"

        echo "  │ [1/2] 场景处理..."
        ORCHESTRATION_BENCH_MODEL_ALIAS="$model_alias" \
        ORCHESTRATION_BENCH_MODEL="$ollama_model" \
        ORCHESTRATION_BENCH_BASE_URL="$base_url" \
        ORCHESTRATION_BENCH_API_KEY="EMPTY" \
        ORCHESTRATION_BENCH_PROVIDER="opensource" \
        ORCHESTRATION_BENCH_TEMPERATURE="0.2" \
        $PY "$BENCH_DIR/src/stepwise_scenario_processor.py" \
            --model "$model_alias" \
            --agent-cards "$DATA_EN/multiagent_cards" \
            --data-path "$DATA_EN/scenario_data/*.yaml" \
            --num-iter "$NUM_ITER" \
            --output-dir "$RESULTS_PATH/raw" \
            $MAX_SCENARIOS_ARG \
            2>&1 | tee "$RESULTS_PATH/step1_run.log"

        PROC_EXIT=${PIPESTATUS[0]}
        if [[ $PROC_EXIT -ne 0 ]]; then
            echo "  │ 场景处理失败 (exit $PROC_EXIT)，日志: $RESULTS_PATH/step1_run.log"
            restore_config; continue
        fi

        echo "  │ [2/2] 评测（judge: $JUDGE_MODEL）..."
        RAW_MODEL_DIR=$(ls -d "$RESULTS_PATH/raw/"*/ 2>/dev/null | head -1 || true)
        if [[ -n "$RAW_MODEL_DIR" ]]; then
            $PY "$BENCH_DIR/src/evaluation.py" \
                --input "$RAW_MODEL_DIR" \
                --agent-cards-path "$DATA_EN/multiagent_cards" \
                --eval-config "$OLLAMA_EVAL_CFG" \
                --output "$RESULTS_PATH/eval_output.json" \
                --sequential \
                --log-level INFO \
                2>&1 | tee "$RESULTS_PATH/step2_eval.log"
            echo "  └─ 完成 → $RESULTS_PATH/eval_output.json"
        else
            echo "  └─ 未找到 raw 输出目录，跳过 evaluation"
        fi

        restore_config
    done
done

trap - EXIT

# ── 汇总（读取 eval_output.json 的正确字段）─────────────────────────────────
echo ""
echo "════════════════════════════════════════════════"
echo "汇总结果"
echo "════════════════════════════════════════════════"
RESULTS_DIR="$RESULTS_DIR" $PY << 'PYEOF'
import json, os, glob

results_dir = os.environ.get("RESULTS_DIR", "data/results")
rows = []
for f in sorted(glob.glob(f"{results_dir}/*/*/eval_output.json")):
    parts = f.replace("\\", "/").split("/")
    model, paradigm = parts[-3], parts[-2]
    try:
        d = json.load(open(f))
        # 兼容两种字段命名：overall_statistics.key_metrics 或 average
        km = d.get("overall_statistics", {}).get("key_metrics") or d.get("average", {})
        rows.append({
            "model": model, "paradigm": paradigm,
            "avg":  round(km.get("Average",  km.get("total",                0)), 2),
            "plan": round(km.get("Plan",      km.get("plan_score",           0)), 2),
            "fc":   round(km.get("FC",        km.get("function_call_score",  0)), 2),
            "rej":  round(km.get("Call Rejection Classification Accuracy",
                                 km.get("call_rejection_score",              0)), 2),
        })
    except Exception as e:
        rows.append({"model": model, "paradigm": paradigm, "error": str(e)})

if not rows:
    print("  （暂无结果文件）")
else:
    print(f"{'Model':<30} {'Paradigm':<14} {'Avg':>6} {'Plan':>6} {'FC':>6} {'Rej':>6}")
    print("-" * 74)
    for r in rows:
        if "error" in r:
            print(f"{r['model']:<30} {r['paradigm']:<14}  ERROR: {r['error']}")
        else:
            print(f"{r['model']:<30} {r['paradigm']:<14} {r['avg']:>6} {r['plan']:>6} {r['fc']:>6} {r['rej']:>6}")
PYEOF

echo ""
echo "全部完成！结果保存在: $RESULTS_DIR"