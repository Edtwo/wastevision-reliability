# Accurate Is Not Reliable: calibration and alert-threshold transfer of edge waste detectors

Code for a WasteVision 2027 workshop submission. It fine-tunes YOLO11n/YOLO11s on three waste
domains (TACO street litter, UAVVaste aerial, ZeroWaste-f sorting conveyor), merged into one
class-agnostic "waste" class, and measures accuracy, detection calibration (D-ECE), and how an
alert threshold chosen for 90% precision on one domain behaves on the others.

Every number in the paper comes from `results/results.json`. `src/make_tables.py` writes all LaTeX
tables and `paper/tables/numbers.tex` (macros for every number cited in the text);
`src/make_figures.py` writes all figures. `scripts/check_numbers.py` verifies that the tables match
`results.json` and that the prose contains no hand-typed result numbers.

## Environment
- Windows 11, Python 3.14, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.177, netcal 1.4.0, pycocotools.
- One NVIDIA GeForce RTX 5080 (16 GB). LaTeX: MiKTeX (latexmk, pdflatex, pdfinfo, pdffonts).

```bash
python -m venv --system-site-packages .venv   # reuses a CUDA build of torch
.venv/Scripts/python -m pip install ultralytics netcal pycocotools thop
```

## 1. Data (about 11 GB of downloads)
```bash
git clone --depth 1 https://github.com/pedropro/TACO.git data/raw/taco_repo
git clone --depth 1 https://github.com/UAVVaste/UAVVaste.git data/raw/uavvaste_repo
# TACO images from Flickr (640-px rendition when available; full-size requests are rate-limited)
.venv/Scripts/python src/download_images.py data/raw/taco_repo/data/annotations.json data/raw/taco/images 8 --prefer-640
# UAVVaste and ZeroWaste-f from Zenodo (segmented parallel download)
.venv/Scripts/python scripts/seg_download.py "https://zenodo.org/api/records/8214061/files/UAVVasteDataset.zip/content" data/raw/uavvaste/UAVVasteDataset.zip 16
.venv/Scripts/python scripts/seg_download.py "https://zenodo.org/api/records/6412647/files/zerowaste-f-final.zip/content" data/raw/zerowaste/zerowaste-f-final.zip 24
unzip -q data/raw/uavvaste/UAVVasteDataset.zip -d data/raw/uavvaste/extracted
unzip -q data/raw/zerowaste/zerowaste-f-final.zip -d data/raw/zerowaste/extracted
# Resize to 640 px, merge classes, write YOLO labels, COCO ground truth, splits (configs/splits/)
.venv/Scripts/python src/prepare_data.py
```
Splits: official for ZeroWaste-f and UAVVaste; TACO 70/10/20 with seed 0. The split files used
in the paper are committed in `configs/splits/`.

## 2. Training (about 1.5 GPU hours for the six main runs)
```bash
bash scripts/train_all.sh       # YOLO11n and YOLO11s x 3 domains, 35 epochs, seed 0
bash scripts/train_seeds.sh     # optional: YOLO11n seeds 1 and 2 (seed-variation analysis)
```

## 3. Evaluation, tables, figures
```bash
cd src
../.venv/Scripts/python evaluate.py --tag full --models yolo11n yolo11s       # results/results.json
../.venv/Scripts/python cost.py --tag full --models yolo11n yolo11s           # adds "cost"
../.venv/Scripts/python evaluate.py --tag full --results-tag seeds --models yolo11n yolo11n-seed1 yolo11n-seed2
../.venv/Scripts/python seed_summary.py                                       # adds "seed_variation"
../.venv/Scripts/python target_size.py                                        # adds "target_size" (25/50/100 target images)
../.venv/Scripts/python finetune_target.py                                    # adds "fewshot" (fine-tune vs recalibrate, ~5 min GPU)
../.venv/Scripts/python make_tables.py                                         # paper/tables/*.tex
../.venv/Scripts/python make_figures.py                                        # figures/*.pdf
cd ../paper && latexmk -pdf main.tex
cd .. && bash scripts/check_submission.sh
```
`evaluate.py` caches raw predictions in `results/preds/full/`, so metrics can be recomputed
without a GPU. A smoke test of the whole pipeline (50 images per split, 1 epoch):
```bash
.venv/Scripts/python src/prepare_data.py --limit 50 --out data/yolo_smoke
.venv/Scripts/python src/train.py --model yolo11n --domain taco --epochs 1 --smoke   # per domain/model
cd src && ../.venv/Scripts/python evaluate.py --tag smoke --boot 100
```

## Layout
| Path | Contents |
|---|---|
| `src/prepare_data.py` | class merging, resizing, splits, YOLO + COCO files |
| `src/train.py` | fine-tuning (Ultralytics) |
| `src/matching.py` | IoU-0.5 matching and COCO-style AP@50 (verified against pycocotools) |
| `src/calibrate.py` | D-ECE (netcal), temperature scaling, box-logistic calibration |
| `src/threshold_transfer.py` | 90%-precision threshold selection and transfer metrics |
| `src/bootstrap.py` | percentile bootstrap over test images |
| `src/evaluate.py` | runs everything above for every train/test pair |
| `src/target_size.py`, `src/finetune_target.py` | target sample-size sweep; fine-tuning vs recalibration baseline |
| `src/cost.py` | latency, throughput, memory, params, FLOPs |
| `src/make_tables.py`, `src/make_figures.py` | paper tables, number macros, figures |
| `scripts/check_submission.sh` | page limit, anonymization, references, numbers, fonts |

## Licenses
Code in this repository: to be released under an open license after review. Data: UAVVaste and
ZeroWaste are CC BY 4.0 (Zenodo records 8214061 and 6412647). TACO code is MIT; TACO images carry
per-image licenses listed in its annotation file. YOLO11 weights are AGPL-3.0 (Ultralytics).
