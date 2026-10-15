#!/usr/bin/env bash
# Extra training seeds for the headline model (YOLO11n), run after the main evaluation and cost measurement (eval_all.sh) finish.
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-35}
until grep -q "EVAL DONE" results/logs/eval_all.log 2>/dev/null; do sleep 30; done
for seed in 1 2; do
  for d in taco uavvaste zerowaste; do
    echo "$(date '+%F %T') start yolo11n seed$seed $d" >> results/logs/train_seeds.log
    .venv/Scripts/python src/train.py --model yolo11n --domain $d --epochs $EPOCHS --seed $seed > results/logs/train_yolo11n-seed${seed}_${d}.log 2>&1
    echo "$(date '+%F %T') end yolo11n seed$seed $d exit=$? $(tail -1 results/logs/train_yolo11n-seed${seed}_${d}.log)" >> results/logs/train_seeds.log
  done
done
echo "$(date '+%F %T') ALL DONE" >> results/logs/train_seeds.log
