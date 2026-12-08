#!/usr/bin/env bash
# 等 prepare_owt.py 结束 → 训练 OWT → 生成样例
set -uo pipefail
cd "$HOME/lab5_official"

log() { echo "[pipeline $(date '+%H:%M:%S')] $*"; }

# ---------- 1. 等编码结束 ----------
log "waiting for prepare_owt.py ..."
for _ in $(seq 1 360); do
  pgrep -f "prepare_owt.py" > /dev/null || break
  sleep 30
done

if pgrep -f "prepare_owt.py" > /dev/null; then
  log "prepare_owt.py still running after 3h, abort"
  exit 1
fi

for f in data/owt_train_tokens.npy data/owt_valid_tokens.npy; do
  if [ ! -f "$f" ]; then
    log "missing $f, abort"
    exit 1
  fi
done
log "encoding done"

# ---------- 2. 训练 ----------
log "start training"
uv run --no-sync python train.py \
  --train-data data/owt_train_tokens.npy \
  --valid-data data/owt_valid_tokens.npy \
  --vocab-size 32000 --context-length 256 \
  --d-model 512 --num-layers 4 --num-heads 16 --d-ff 1344 \
  --batch-size 32 --num-steps 40000 \
  --eval-interval 1000 --eval-iters 20 --save-interval 2000 \
  --learning-rate 1e-3 --min-learning-rate 1e-4 --warmup-iters 1000 \
  --weight-decay 0.01 --max-grad-norm 1.0 \
  --checkpoint-dir out/ckpt_owt --log-file out/train_owt.log

status=$?
if [ "$status" -ne 0 ]; then
  log "training failed with exit $status"
  exit "$status"
fi
log "training done"

# ---------- 3. 生成 ----------
log "generating sample"
uv run --no-sync python generate_owt.py || log "generation failed"

log "all done"
