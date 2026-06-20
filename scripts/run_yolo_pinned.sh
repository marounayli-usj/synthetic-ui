#!/usr/bin/env bash
# Pinned YOLO26n baseline on out/dataset10k, scored through OUR shared
# evaluator (guidet/eval.py) - the like-for-like control the reviewers
# require (the existing .966 row was trained on an older 60,417-box build).
#
# Trains both recipes the fair-comparison protocol calls for:
#   stock    - Ultralytics defaults (flip/mosaic/etc. on)
#   guisane  - our invariants honored: NO flip, NO rotation, NO mosaic/mixup
#
# Then predicts on val with a low conf floor (keep the AP tail) and max_det
# matched to the evaluator, and scores with guidet/eval.py at --max-det 400.
#
# Usage:
#   scripts/run_yolo_pinned.sh stock    [EPOCHS] [SEED]
#   scripts/run_yolo_pinned.sh guisane  [EPOCHS] [SEED]
#   FRACTION=0.02 EPOCHS=1 scripts/run_yolo_pinned.sh guisane   # quick smoke
set -euo pipefail

PY=/home/maroun/miniconda3/envs/RL/bin/python
YOLO=/home/maroun/miniconda3/envs/RL/bin/yolo
ROOT=/home/maroun/tinygui/tiny-gui-detector

# torch 2.11+cu130's nvrtc dlopens libnvrtc-builtins.so.13.0 by bare name; the
# file ships in the cu13 wheel but its dir is not on the loader path, so YOLO's
# AMP/val JIT crashes without this. (Our own trainer never hits nvrtc.)
export LD_LIBRARY_PATH="/home/maroun/miniconda3/envs/RL/lib/python3.13/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
DATA=$ROOT/out/dataset10k
RECIPE=${1:-guisane}
EPOCHS=${EPOCHS:-${2:-60}}
SEED=${3:-0}
FRACTION=${FRACTION:-1.0}
IMGSZ=1280
BATCH=${BATCH:-8}
NAME="pinned_${RECIPE}_e${EPOCHS}_s${SEED}"
PROJ=$ROOT/runs/yolo_pinned

cd "$ROOT"
if [ "$RECIPE" = "guisane" ]; then
  AUG="fliplr=0.0 flipud=0.0 mosaic=0.0 mixup=0.0 copy_paste=0.0 degrees=0.0 shear=0.0 perspective=0.0 scale=0.1 translate=0.05 erasing=0.0"
else
  AUG=""   # Ultralytics stock defaults
fi

echo "== TRAIN ($RECIPE, $EPOCHS ep, frac=$FRACTION, seed=$SEED) =="
$YOLO detect train \
    model=yolo26n.pt data="$DATA/data.yaml" \
    epochs="$EPOCHS" imgsz=$IMGSZ batch=$BATCH workers=4 device=0 \
    fraction=$FRACTION seed=$SEED patience=15 plots=False \
    project="$PROJ" name="$NAME" exist_ok=True $AUG

WTS="$PROJ/$NAME/weights/best.pt"
echo "== PREDICT on val (conf=0.001, keep AP tail) =="
$YOLO detect predict \
    model="$WTS" source="$DATA/images/val" \
    imgsz=$IMGSZ conf=0.001 iou=0.7 max_det=400 device=0 \
    save=False save_txt=True save_conf=True \
    project="$PROJ" name="${NAME}_pred" exist_ok=True

# Ultralytics predict mode may write under runs/detect/... regardless of
# project=, so locate the labels dir defensively instead of assuming it.
PREDS=$(find "$ROOT/runs" -type d -path "*${NAME}_pred/labels" 2>/dev/null | head -1)
[ -z "$PREDS" ] && { echo "ERROR: predict labels dir not found"; exit 1; }
echo "predictions: $PREDS ($(ls "$PREDS" | wc -l) files)"
echo "== EVAL through the shared evaluator (max-det 400) =="
$PY -m guidet.eval --data "$DATA" --split val \
    --pred-dir "$PREDS" --max-det 400 \
    --out "$ROOT/out/eval_yolo_pinned_${RECIPE}_s${SEED}.json"
echo "== DONE: out/eval_yolo_pinned_${RECIPE}_s${SEED}.json =="
