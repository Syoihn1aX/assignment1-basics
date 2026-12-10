#!/usr/bin/env bash
# 深度扫描：2 / 6 / 8 层（d_model 512）+ 8 层 × 384（参数量对齐基线）
# 顺序执行，失败不中断，可重复运行（已完成的会跳过）
set -uo pipefail
cd "$HOME/lab5_official"

RUNS=(
  "21_depth_2l|2|512|16|1344"
  "22_depth_6l|6|512|16|1344"
  "23_depth_8l|8|512|16|1344"
  "24_depth8_d384|8|384|12|1024"
)

log() { echo "[depth $(date '+%H:%M:%S')] $*"; }

mkdir -p experiments
SUMMARY="experiments/depth_sweep_summary.txt"
touch "$SUMMARY"

for spec in "${RUNS[@]}"; do
  IFS='|' read -r name layers d_model heads d_ff <<< "$spec"
  logdir="experiments/$name"
  ckpt="out/$name"
  logfile="$logdir/train.log"

  mkdir -p "$logdir" "$ckpt"

  if [ -f "$logfile" ] && grep -q "Training complete" "$logfile"; then
    log "$name 已完成，跳过"
    continue
  fi

  log "开始 $name（layers=$layers d_model=$d_model heads=$heads d_ff=$d_ff）"
  start=$(date +%s)

  uv run --no-sync python train.py \
    --train-data data/train_tokens.npy \
    --valid-data data/valid_tokens.npy \
    --vocab-size 10000 --context-length 256 \
    --d-model "$d_model" --num-layers "$layers" --num-heads "$heads" --d-ff "$d_ff" \
    --batch-size 32 --num-steps 40000 \
    --eval-interval 1000 --eval-iters 20 --save-interval 40000 \
    --learning-rate 1e-3 --min-learning-rate 1e-4 --warmup-iters 1000 \
    --weight-decay 0.01 --max-grad-norm 1.0 \
    --checkpoint-dir "$ckpt" --log-file "$logfile"

  status=$?
  end=$(date +%s)
  dur=$(( end - start ))

  if [ "$status" -ne 0 ]; then
    log "$name 失败（exit $status），耗时 ${dur}s"
  else
    log "$name 完成，耗时 ${dur}s"
  fi
  echo "$name $status $dur" >> "$SUMMARY"
done

log "全部结束，汇总见 $SUMMARY"
