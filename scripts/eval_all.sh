#!/usr/bin/env bash
# After main training: evaluate all pairs, then measure cost on an otherwise idle GPU.
cd "$(dirname "$0")/.."
until grep -q "ALL DONE" results/logs/train_all.log; do sleep 30; done
cd src
echo "$(date '+%F %T') evaluate start" >> ../results/logs/eval_all.log
../.venv/Scripts/python evaluate.py --tag full --models yolo11n yolo11s > ../results/logs/eval_full.log 2>&1
echo "$(date '+%F %T') evaluate exit=$?" >> ../results/logs/eval_all.log
../.venv/Scripts/python cost.py --tag full --models yolo11n yolo11s > ../results/logs/cost_full.log 2>&1
echo "$(date '+%F %T') cost exit=$?" >> ../results/logs/eval_all.log
../.venv/Scripts/python make_tables.py > ../results/logs/make_tables.log 2>&1
../.venv/Scripts/python make_figures.py > ../results/logs/make_figures.log 2>&1
echo "$(date '+%F %T') EVAL DONE" >> ../results/logs/eval_all.log
