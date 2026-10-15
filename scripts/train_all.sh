#!/usr/bin/env bash
# Full training: 2 models x 3 domains, 35 epochs each, seed 0. YOLO11n first (headline model).
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-35}
for m in yolo11n yolo11s; do
  for d in taco uavvaste zerowaste; do
    echo "$(date '+%F %T') start $m $d" >> results/logs/train_all.log
    .venv/Scripts/python src/train.py --model $m --domain $d --epochs $EPOCHS > results/logs/train_${m}_${d}.log 2>&1
    echo "$(date '+%F %T') end $m $d exit=$? $(tail -1 results/logs/train_${m}_${d}.log)" >> results/logs/train_all.log
  done
done
echo "$(date '+%F %T') ALL DONE" >> results/logs/train_all.log
