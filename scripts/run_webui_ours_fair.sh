#!/usr/bin/env bash
# Fair ours-on-WebUI: train the detector to a comparable budget (8k steps @
# batch 8 = 64k image-views, vs the earlier 12k) AND add a WebUI-trained
# verifier, so it is the full two-stage system rather than raw decode. Both
# arms (real-only, synthetic-pretrain->finetune) re-run, then re-eval on
# WebUI val through our evaluator.
set -uo pipefail
PY=/home/maroun/miniconda3/envs/RL/bin/python
ROOT=/home/maroun/tinygui/tiny-gui-detector
cd "$ROOT"
DATA=out/webui
STEPS=${STEPS:-8000}
VSTEPS=${VSTEPS:-1500}

train_eval () {   # $1=tag  $2=init-flag
  echo "--- detector ($1, $STEPS steps) ---"
  $PY -m guidet.train --data-dir $DATA --stage dense --arch w1 --steps $STEPS \
    --batch 8 --width 1280 --height 720 --no-nuisance $2 \
    --out runs/webui_ours_$1.pt --device cuda 2>&1 | tail -2
  echo "--- verifier ($1, $VSTEPS steps) ---"
  $PY -m guidet.train --data-dir $DATA --stage verifier \
    --ckpt runs/webui_ours_$1.pt --steps $VSTEPS --width 1280 --height 720 \
    --out-verifier runs/webui_ours_${1}_ver.pt --device cuda 2>&1 | tail -2
  echo "--- eval ($1, full system, 0.05 gate) ---"
  $PY -m guidet.eval --data $DATA --split val --ckpt runs/webui_ours_$1.pt \
    --verifier runs/webui_ours_${1}_ver.pt --obj-thresh 0.05 --max-det 400 \
    --device cuda --out out/eval_webui_${1}.json 2>&1 | grep -E 'images|AP@0|agnostic'
}

echo "##### OURS real-only FAIR (detector + verifier) #####"
train_eval real_fair ""
echo "##### OURS synth-pretrain->finetune FAIR (detector + verifier) #####"
train_eval ft_fair "--init runs/headline3_dense.pt"

echo "##### SUMMARY (WebUI val, full system) #####"
for t in real_fair ft_fair; do
  $PY -c "import json;d=json.load(open('out/eval_webui_${t}.json'));print('  %-10s AP50agn=%.3f AP75agn=%.3f mAP50=%.3f cc=%.3f'%('$t',d['AP50_agnostic'],d['AP75_agnostic'],d.get('mAP50',0),d.get('center_click_acc',0)))" 2>/dev/null || echo "  $t missing"
done
echo "(compare: YOLO synth->ft AP50agn=0.495, real-only=0.456)"
echo "DONE"
