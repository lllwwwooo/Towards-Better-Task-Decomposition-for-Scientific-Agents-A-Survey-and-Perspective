#!/bin/bash
# run_all_models.sh
# 直接对应你原有的 MODEL_DEFS Shell 字典
# 用法:
#   bash run_all_models.sh quick                    # 全部模型，100条/范式
#   bash run_all_models.sh full                     # 全部模型，500条/范式
#   bash run_all_models.sh full ollama_qwen3_32b    # 只跑指定模型（精确别名）
#   bash run_all_models.sh quick qwen               # 关键词过滤，匹配含 qwen 的别名
#   bash run_all_models.sh quick ollama_qwen3_30b   # 单独跑 30B 模型
# ════════════════════════════════════════════════════════════════════

# 注意：不使用 set -e，避免 pipefail 在预检失败时中断整个脚本
set -uo pipefail

MODE=${1:-quick}
FILTER=${2:-all}

# ── 模型定义（uncomment 需要使用的模型）──────────────────────────────
declare -A MODEL_DEFS=(
    [ollama_qwen3_30b]="alibayram/Qwen3-30B-A3B-Instruct-2507:latest|http://localhost:11434/v1"
    [ollama_qwen3_32b]="qwen3:32b|http://localhost:11434/v1"
    [ollama_qwen35_27b]="qwen3.5:27b|http://localhost:11434/v1"
    [ollama_llama3_70b]="llama3:70b|http://localhost:11434/v1"
    [ollama_llama33_70b]="llama3.3:70b|http://localhost:11434/v1"
    [ollama_deepseek_r1_70b]="deepseek-r1:70b|http://localhost:11434/v1"
    # gpt-oss:120b = 65GB，单卡 RTX 5090(32GB) 会 CPU offload，速度极慢
    # [ollama_gpt_oss_120b]="gpt-oss:120b|http://localhost:11434/v1"
)

# 模型运行顺序（从显存占用小到大）
MODEL_ORDER=(
    ollama_qwen3_30b
    ollama_qwen3_32b
    ollama_qwen35_27b
    ollama_llama3_70b
    ollama_llama33_70b
    ollama_deepseek_r1_70b
    # ollama_gpt_oss_120b
)

# ── 样本数 ────────────────────────────────────────────────────────────
case "$MODE" in
  quick)  N=100 ;;
  full)   N=500 ;;
  *)      echo "Usage: $0 [quick|full] [filter_keyword_or_alias]"; exit 1 ;;
esac

# ── 工具函数 ──────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] $*"; }

matches_filter() {
    local alias=$1
    [[ "$FILTER" == "all" ]] && return 0
    [[ "$alias" == "$FILTER" ]] && return 0      # 精确别名匹配
    [[ "$alias" == *"$FILTER"* ]] && return 0    # 关键词模糊匹配
    return 1
}

# 预检：带重试的 Ollama 健康检查
# 70B 模型首次加载需要 2-5 分钟，最多等待 5 分钟
check_ollama() {
    local model=$1
    local max_wait=300   # 最长等待秒数
    local interval=15    # 重试间隔
    local elapsed=0

    while [ $elapsed -lt $max_wait ]; do
        # 用 /api/tags 先确认 ollama 服务本身在线（不触发模型加载）
        if ! curl -sf --max-time 5 http://localhost:11434/api/tags > /dev/null 2>&1; then
            echo "OLLAMA_DOWN"
            return 1
        fi

        # 发推理请求；超时设 60s（单次请求，不是整体等待）
        local resp
        resp=$(curl -s --max-time 60 http://localhost:11434/v1/chat/completions \
            -H "Content-Type: application/json" \
            -d "{\"model\":\"${model}\",\"messages\":[{\"role\":\"user\",\"content\":\"1+1=\"}],\"max_tokens\":8}" \
            2>/dev/null) || true

        # 检查响应是否含有效 choices
        if echo "$resp" | python3 -c \
            "import sys,json; d=json.load(sys.stdin); print(d['choices'][0]['message']['content'][:30])" \
            2>/dev/null; then
            return 0   # 成功
        fi

        # 检查是否是"模型不存在"错误（没必要再等）
        if echo "$resp" | grep -q '"error"'; then
            local errmsg
            errmsg=$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin).get('error',{}).get('message','unknown'))" 2>/dev/null || echo "$resp")
            echo "API_ERROR: $errmsg"
            return 1
        fi

        elapsed=$((elapsed + interval))
        echo -n "  (等待模型加载 ${elapsed}s/${max_wait}s...)" >&2
        sleep $interval
    done

    echo "TIMEOUT"
    return 1
}

# ── 输出头部 ──────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   TaskBench 五范式 × 多模型批量评测                           ║"
echo "╠══════════════════════════════════════════════════════════════╣"
printf "║  模式: %-8s 过滤: %-20s 样本: %d 条/范式  ║\n" "$MODE" "$FILTER" "$N"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

log "预检 Ollama 服务（首次加载大模型可能需要 1-5 分钟）..."
AVAILABLE=()

for alias in "${MODEL_ORDER[@]}"; do
    # 跳过未定义的别名（注释掉的模型）
    if [[ -z "${MODEL_DEFS[$alias]+_}" ]]; then continue; fi
    # 跳过不匹配过滤器的
    if ! matches_filter "$alias"; then continue; fi

    IFS='|' read -r model_name base_url <<< "${MODEL_DEFS[$alias]}"

    printf "  %-28s %-42s → " "$alias" "$model_name"
    result=$(check_ollama "$model_name" 2>/dev/null)
    exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "✓  reply: '$result'"
        AVAILABLE+=("$alias")
    else
        echo "✗  $result"
        log "  跳过 $alias（原因: $result）"
    fi
done

echo ""
if [ ${#AVAILABLE[@]} -eq 0 ]; then
    log "没有可用模型，退出。请确认 ollama serve 正在运行且模型已拉取"
    log "  检查: ollama list"
    log "  检查: curl http://localhost:11434/api/tags"
    exit 1
fi

log "可用模型 (${#AVAILABLE[@]}个): ${AVAILABLE[*]}"

echo ""
log "可用模型: ${AVAILABLE[*]}"

mkdir -p logs

# ── 逐模型运行五范式 ──────────────────────────────────────────────────
TOTAL_MODELS=${#AVAILABLE[@]}
MODEL_IDX=0

for alias in "${AVAILABLE[@]}"; do
    ((MODEL_IDX++))
    IFS='|' read -r model_name base_url <<< "${MODEL_DEFS[$alias]}"
    SAFE_MODEL=$(echo "$model_name" | tr ':/' '--')

    # 根据模型大小设置并发数
    SAMPLES=$N
    if [[ "$alias" == *"70b"* ]]; then
        WORKERS=2
    else
        WORKERS=3
    fi

    echo ""
    echo "══════════════════════════════════════════════════════════════"
    echo "  模型 [$MODEL_IDX/$TOTAL_MODELS]: $alias"
    echo "  模型名: $model_name"
    echo "  Workers: $WORKERS | 样本: $SAMPLES 条/范式"
    echo "══════════════════════════════════════════════════════════════"

    # 五个范式依次运行（复用 inference_5paradigms_ollama.py）
    run_paradigm() {
        local PARADIGM=$1
        local DATA_DIR=$2
        local DTYPE=$3
        local DEP=$4

        log "  ── [$alias] $PARADIGM ──"
        python inference_5paradigms_ollama.py \
            --paradigm        "$PARADIGM" \
            --model           "$model_name" \
            --ollama_host     "localhost" \
            --ollama_port     11434 \
            --data_dir        "$DATA_DIR" \
            --data_type       "$DTYPE" \
            --dependency_type "$DEP" \
            --n_samples       "$SAMPLES" \
            --multiworker     "$WORKERS" \
            --temperature     0.2 \
            --top_p           0.1 \
            --use_demos       2 \
            --tag             True \
            2>&1 | tee "logs/infer_${alias}_${PARADIGM}.log"
    }

    run_paradigm chain        data_huggingface chain  resource
    run_paradigm hierarchical data_huggingface chain  resource
    run_paradigm graph        data_huggingface dag    resource
    run_paradigm multi_agent  data_multimedia  dag    resource
    run_paradigm dynamic      data_huggingface chain  resource

    # 评测五个范式
    log "  评测 [$alias] 五范式..."
    declare -A PARADIGM_SPLITS=(
        [chain]="chain"
        [hierarchical]="chain"
        [graph]="dag"
        [multi_agent]="all"
        [dynamic]="chain"
    )
    declare -A PARADIGM_DATA=(
        [chain]="data_huggingface"
        [hierarchical]="data_huggingface"
        [graph]="data_huggingface"
        [multi_agent]="data_multimedia"
        [dynamic]="data_huggingface"
    )
    declare -A PARADIGM_DEP=(
        [chain]="resource"
        [hierarchical]="resource"
        [graph]="resource"
        [multi_agent]="resource"
        [dynamic]="resource"
    )

    for PARADIGM in chain hierarchical graph multi_agent dynamic; do
        DATA_DIR_P="${PARADIGM_DATA[$PARADIGM]}"
        # evaluate.py 内部构造: {data_dir}/{prediction_dir}/{llm}.json
        # 所以 --prediction_dir 只传相对于 data_dir 的子目录名，不带 data_dir 前缀
        REL_PRED_DIR="predictions_${PARADIGM}_demos2"
        ABS_PRED_DIR="${DATA_DIR_P}/${REL_PRED_DIR}"
 
        log "  评测: $PARADIGM → ${ABS_PRED_DIR}/${SAFE_MODEL}.json"
 
        if [ ! -f "${ABS_PRED_DIR}/${SAFE_MODEL}.json" ]; then
            log "  ⚠ 预测文件不存在，跳过: ${ABS_PRED_DIR}/${SAFE_MODEL}.json"
            continue
        fi

        python evaluate.py \
            --data_dir        "$DATA_DIR_P" \
            --prediction_dir  "$REL_PRED_DIR" \
            --llm             "$SAFE_MODEL" \
            --splits          "${PARADIGM_SPLITS[$PARADIGM]}" \
            --n_tools         all \
            --mode            add \
            --dependency_type "${PARADIGM_DEP[$PARADIGM]}" \
            -m                all \
            2>&1 | tee "logs/eval_${alias}_${PARADIGM}.log"
    done

    log "  [$alias] 全部完成"
done

# ── 汇总所有模型结果 ──────────────────────────────────────────────────
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  最终汇总"
echo "══════════════════════════════════════════════════════════════"

python3 - << 'PYEOF'
import json, glob, os

MODEL_DEFS = {
    "ollama_qwen3_30b":       "alibayram/Qwen3-30B-A3B-Instruct-2507:latest",
    "ollama_qwen3_32b":       "qwen3:32b",
    "ollama_qwen35_27b":      "qwen3.5:27b",
    "ollama_llama3_70b":      "llama3:70b",
    "ollama_llama33_70b":     "llama3.3:70b",
    "ollama_deepseek_r1_70b": "deepseek-r1:70b",
    # "ollama_gpt_oss_120b":  "gpt-oss:120b",  # 已注释：GPU 0 被占用，显存不足
}

PARADIGM_MATRIX = [
    ("chain",        "data_huggingface"),
    ("hierarchical", "data_huggingface"),
    ("graph",        "data_huggingface"),
    ("multi_agent",  "data_multimedia"),
    ("dynamic",      "data_huggingface"),
]

def safe_model(name):
    return name.replace(":", "-").replace("/", "-")

def get_metric(metrics_dir, sm, *keys):
    files = glob.glob(f"{metrics_dir}/metrics/*.json") + glob.glob(f"{metrics_dir}/*.metrics.json")
    if not files:
        return {k: "N/A" for k in ["n_F1","e_F1","t_F1","v_F1","BsF"]}
    d = json.load(open(sorted(files)[-1]))
    def g(*ks):
        for k in ks:
            if k in d:
                v = float(d[k])
                return round(v*100 if v<=1.0 else v, 1)
        return "—"
    return {
        "n_F1": g("n-F1","node_f1"),
        "e_F1": g("e-F1","edge_f1"),
        "t_F1": g("t-F1","type_f1"),
        "v_F1": g("v-F1","value_f1"),
        "BsF":  g("BsF","bert_score_f1"),
    }

print()
for paradigm, data_dir in PARADIGM_MATRIX:
    pred_dir_base = f"{data_dir}/predictions_{paradigm}_demos2"
    print(f"\n  ── {paradigm.upper()} ({data_dir}) ──")
    print(f"  {'模型':<26} {'n-F1':>7} {'e-F1':>7} {'t-F1':>7} {'v-F1':>7} {'BsF':>7}")
    print("  " + "─"*60)
    for alias, model_name in MODEL_DEFS.items():
        sm = safe_model(model_name)
        m = get_metric(pred_dir_base, sm)
        row = f"  {alias:<26}"
        for k in ["n_F1","e_F1","t_F1","v_F1","BsF"]:
            row += f" {str(m[k]):>7}"
        print(row)

print("\n  日志路径: logs/")
PYEOF

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  所有模型评测完成！"
echo "═══════════════════════════════════════════════════════════════"