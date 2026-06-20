#!/usr/bin/env bash
# WebUI retrain 2x2: {ours, YOLO} x {real-only, synthetic-pretrain->finetune}.
# Same real train set (out/webui, 4460 desktop screens @1280x720), same eval
# (webui val, our evaluator, class-agnostic AP is the robust headline since
# real labels are role-mapped). Tests whether synthetic pretraining lifts
# real-web detection, for our prior-built detector and for YOLO.
set -uo pipefail   # NOT -e: continue past a failed arm
PY=/home/maroun/miniconda3/envs/RL/bin/python
YOLO=/home/maroun/miniconda3/envs/RL/bin/yolo
ROOT=/home/maroun/tinygui/tiny-gui-detector
export LD_LIBRARY_PATH="/home/maroun/miniconda3/envs/RL/lib/python3.13/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
cd "$ROOT"
DATA=out/webui
STEPS=${STEPS:-3000}
EP=${EP:-25}

ev_ours () { $PY -m guidet.eval --data $DATA --split val --ckpt "$1" --max-det 400 \
    --device cuda --out out/eval_webui_$2.json 2>&1 | grep -E 'images|AP@0|agnostic'; }
ev_yolo () {
  $YOLO detect predict model="$1" source=$DATA/images/val imgsz=1280 conf=0.001 \
    iou=0.7 max_det=400 device=0 save=False save_txt=True save_conf=True \
    project=runs/webui_yolo name=${2}_pred exist_ok=True >/dev/null 2>&1
  P=$(find runs -type d -path "*${2}_pred/labels" | head -1)
  $PY -m guidet.eval --data $DATA --split val --pred-dir "$P" --max-det 400 \
    --out out/eval_webui_$2.json 2>&1 | grep -E 'images|AP@0|agnostic'; }

echo "##### 1/4 OURS real-only (random init, $STEPS steps) #####"
$PY -m guidet.train --data-dir $DATA --stage dense --arch w1 --steps $STEPS \
  --batch 4 --width 1280 --height 720 --no-nuisance \
  --out runs/webui_ours_real.pt --device cuda 2>&1 | tail -2
ev_ours runs/webui_ours_real.pt ours_real

echo "##### 2/4 OURS synthetic-pretrain -> finetune ($STEPS steps) #####"
$PY -m guidet.train --data-dir $DATA --stage dense --arch w1 --steps $STEPS \
  --batch 4 --width 1280 --height 720 --no-nuisance \
  --init runs/headline3_dense.pt \
  --out runs/webui_ours_ft.pt --device cuda 2>&1 | tail -2
ev_ours runs/webui_ours_ft.pt ours_ft

echo "##### 3/4 YOLO real-only (COCO init, $EP ep) #####"
$YOLO detect train model=yolo26n.pt data=$DATA/data.yaml epochs=$EP imgsz=1280 \
  batch=8 workers=4 device=0 patience=8 plots=False amp=True \
  fliplr=0.0 flipud=0.0 mosaic=0.0 mixup=0.0 \
  project=runs/webui_yolo name=real exist_ok=True 2>&1 | tail -2
ev_yolo runs/webui_yolo/real/weights/best.pt yolo_real

echo "##### 4/4 YOLO synthetic-pretrain -> finetune ($EP ep) #####"
$YOLO detect train model=runs/yolo_pinned/pinned_guisane_e100_s0/weights/best.pt \
  data=$DATA/data.yaml epochs=$EP imgsz=1280 batch=8 workers=4 device=0 patience=8 \
  plots=False amp=True fliplr=0.0 flipud=0.0 mosaic=0.0 mixup=0.0 \
  project=runs/webui_yolo name=synthft exist_ok=True 2>&1 | tail -2
ev_yolo runs/webui_yolo/synthft/weights/best.pt yolo_synthft

echo "##### SUMMARY (WebUI val, class-agnostic AP) #####"
for t in ours_real ours_ft yolo_real yolo_synthft; do
  $PY -c "import json;d=json.load(open('out/eval_webui_$t.json'));print('  %-14s AP50agn=%.3f  AP75agn=%.3f  mAP50=%.3f'%('$t',d['AP50_agnostic'],d['AP75_agnostic'],d.get('mAP50',0)))" 2>/dev/null || echo "  $t: eval missing"
done
echo "DONE"
