#!/usr/bin/env bash
# Synthetic-only (zero-shot) cross-domain transfer cells for Table 7 of the Data
# Descriptor: each detector is trained ONLY on the synthetic data and applied to
# the real WebUI validation split with no adaptation. Complements the real-only
# and synthetic->finetune cells produced by run_webui_2x2.sh / run_webui_ours_fair.sh.
# Eval set: out/webui val (811 pages, 20810 DOM boxes), shared evaluator, max-det 400.
set -uo pipefail
PY=/home/maroun/miniconda3/envs/RL/bin/python
YOLO=/home/maroun/miniconda3/envs/RL/bin/yolo
ROOT=/home/maroun/tinygui/tiny-gui-detector
export LD_LIBRARY_PATH="/home/maroun/miniconda3/envs/RL/lib/python3.13/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
cd "$ROOT"
DATA=out/webui

echo "##### OURS synthetic-only (zero-shot: synthetic detector + synthetic verifier, 0.05 gate) #####"
$PY -m guidet.eval --data $DATA --split val \
  --ckpt runs/headline3_dense.pt --verifier runs/headline4_verifier.pt \
  --obj-thresh 0.05 --max-det 400 --device cuda \
  --out out/eval_webui_ours_synthonly.json 2>&1 | grep -E 'images|AP@0|agnostic|recall'

echo "##### YOLO synthetic-only (zero-shot: pinned gui-sane synthetic checkpoint) #####"
$YOLO detect predict model=runs/yolo_pinned/pinned_guisane_e100_s0/weights/best.pt \
  source=$DATA/images/val imgsz=1280 conf=0.001 iou=0.7 max_det=400 device=0 \
  save=False save_txt=True save_conf=True \
  project=runs/webui_yolo name=synthonly_pred exist_ok=True >/dev/null 2>&1
P=$(find runs -type d -path "*synthonly_pred/labels" | head -1)
$PY -m guidet.eval --data $DATA --split val --pred-dir "$P" --max-det 400 \
  --out out/eval_webui_yolo_synthonly.json 2>&1 | grep -E 'images|AP@0|agnostic'

echo "##### SUMMARY (WebUI val, class-agnostic AP) #####"
for t in ours_synthonly yolo_synthonly; do
  $PY -c "import json;d=json.load(open('out/eval_webui_$t.json'));print('  %-16s AP50agn=%.3f AP75agn=%.3f AP90agn=%.3f cc=%.3f'%('$t',d['AP50_agnostic'],d['AP75_agnostic'],d['AP90_agnostic'],d.get('center_click_acc',0)))" 2>/dev/null || echo "  $t missing"
done
echo "DONE"
