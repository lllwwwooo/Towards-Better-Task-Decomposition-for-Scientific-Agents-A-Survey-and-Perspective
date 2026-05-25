#!/usr/bin/env bash
# run_all_paradigms.sh — 串行跑五个范式，共用同一个模型
#
# 用法：
#   bash run_all_paradigms.sh --model qwen3:32b
#   bash run_all_paradigms.sh --model qwen3:8b --split validation
#   bash run_all_paradigms.sh --model qwen3:32b --max-problems 5   # pilot
#   bash run_all_paradigms.sh --model qwen3:32b --paradigms "chain hier"

set -euo pipefail

# ── 默认值 ────────────────────────────────────────────────────────────────
MODEL=""
SPLIT="test"
MAX_PROBLEMS=""
PARADIGMS="baseline chain hier graph magent dynamic"
SCICODE_DIR="/home/rtt/code/SciCode-main"
LOG_DIR="${SCICODE_DIR}/logs"

# ── 参数解析 ──────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)         MODEL="$2";        shift 2 ;;
    --split)         SPLIT="$2";        shift 2 ;;
    --max-problems)  MAX_PROBLEMS="$2"; shift 2 ;;
    --paradigms)     PARADIGMS="$2";    shift 2 ;;
    --scicode-dir)   SCICODE_DIR="$2";  shift 2 ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: bash $0 --model <model_name> [--split test|validation]"
      echo "              [--max-problems N] [--paradigms \"chain hier ...\"]"
      exit 1 ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "ERROR: --model is required"
  echo "Example: bash $0 --model qwen3:32b"
  exit 1
fi

# ── 准备 ──────────────────────────────────────────────────────────────────
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY_LOG="${LOG_DIR}/summary_${MODEL//[:\/]/_}_${TIMESTAMP}.log"

cd "$SCICODE_DIR"

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "  SciCode — 六条件批量推理（Baseline + 五范式）"
echo "  Model    : $MODEL"
echo "  Split    : $SPLIT"
echo "  Paradigms: $PARADIGMS"
[[ -n "$MAX_PROBLEMS" ]] && echo "  Max probs: $MAX_PROBLEMS  (pilot mode)"
echo "  Log dir  : $LOG_DIR"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# ── 逐范式运行 ────────────────────────────────────────────────────────────
declare -A STATUS
declare -A ELAPSED

for PARADIGM in $PARADIGMS; do
  LOG_FILE="${LOG_DIR}/${PARADIGM}_${MODEL//[:\/]/_}_${TIMESTAMP}.log"

  echo "┌─────────────────────────────────────────────────────────"
  echo "│  Starting: ${PARADIGM^^}"
  echo "│  Log: $LOG_FILE"
  echo "└─────────────────────────────────────────────────────────"

  CMD="python run_paradigm.py --paradigm ${PARADIGM} --model ollama/${MODEL} --split ${SPLIT}"
  [[ -n "$MAX_PROBLEMS" ]] && CMD="${CMD} --max-problems ${MAX_PROBLEMS}"

  echo "  $ $CMD"
  echo ""

  T_START=$(date +%s)

  if $CMD 2>&1 | tee "$LOG_FILE"; then
    STATUS[$PARADIGM]="✓ OK"
  else
    STATUS[$PARADIGM]="✗ FAILED"
  fi

  T_END=$(date +%s)
  ELAPSED[$PARADIGM]=$(( T_END - T_START ))

  echo ""
  echo "  Finished ${PARADIGM^^} in ${ELAPSED[$PARADIGM]}s — ${STATUS[$PARADIGM]}"
  echo ""
done

# ── 汇总 ─────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "  SUMMARY — Model: $MODEL"
echo "╠══════════════════════════════════════════════════════════╣"
printf "  %-10s  %-10s  %s\n" "Paradigm" "Time" "Status"
echo "  ──────────────────────────────────────────────────────"

TOTAL_TIME=0
ALL_OK=true
for PARADIGM in $PARADIGMS; do
  T=${ELAPSED[$PARADIGM]:-0}
  TOTAL_TIME=$(( TOTAL_TIME + T ))
  printf "  %-10s  %-10s  %s\n" "$PARADIGM" "${T}s" "${STATUS[$PARADIGM]}"
  [[ "${STATUS[$PARADIGM]}" != "✓ OK" ]] && ALL_OK=false
done

echo "  ──────────────────────────────────────────────────────"
printf "  %-10s  %-10s\n" "TOTAL" "${TOTAL_TIME}s"
echo "╚══════════════════════════════════════════════════════════╝"

# 写入汇总日志
{
  echo "model=${MODEL} split=${SPLIT} timestamp=${TIMESTAMP}"
  for PARADIGM in $PARADIGMS; do
    echo "${PARADIGM}: ${STATUS[$PARADIGM]:-N/A} (${ELAPSED[$PARADIGM]:-0}s)"
  done
} > "$SUMMARY_LOG"
echo ""
echo "Summary saved → $SUMMARY_LOG"

# ── 提示下一步 ────────────────────────────────────────────────────────────
echo ""
if $ALL_OK; then
  echo "All paradigms completed. Next steps:"
  echo ""
  echo "  1. Run evaluation (needs eval/data/test_data.h5):"
  echo "     python run_all_evals.py --model \"${MODEL}\""
  echo ""
  echo "  2. Collect metrics:"
  echo "     python collect_metrics.py --model \"${MODEL}\""
else
  echo "Some paradigms failed. Check logs in: $LOG_DIR"
  echo "Re-run failed paradigms individually, e.g.:"
  for PARADIGM in $PARADIGMS; do
    [[ "${STATUS[$PARADIGM]}" != "✓ OK" ]] && \
      echo "  bash $0 --model ${MODEL} --paradigms \"${PARADIGM}\""
  done
fi
echo ""