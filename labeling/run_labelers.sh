#!/usr/bin/env bash
# Raw auto-labelling at LOW thresholds: keep nearly everything, the fusion step (fuse.py) decides.
# YOLO11x+SAHI runs on all frames; OWLv2 (~13 s/frame on an M-series Mac) only on the eval clip,
# where label quality matters most. Run from the repo root: bash labeling/run_labelers.sh yolo|owl
set -e
PY=${PY:-.venv/bin/python}
EVAL=frames_eval/13722965_2160_3840_30fps

case "$1" in
  yolo)
    for d in frames/*/ "$EVAL/"; do
      c=$(basename "$d")
      $PY labeling/yolo_label.py --frames "$d" --out "labels_raw/yolo/$c" --weights yolo11x.pt --conf 0.1
    done ;;
  owl)
    # 1) calibration sample on TRAINING clips (every 15th frame, ~19 frames): used only to pick fusion
    #    thresholds, so that no threshold is chosen by looking at the eval clip
    for d in frames/*/; do
      c=$(basename "$d")
      $PY labeling/label.py --frames "$d" --out "labels_raw/owl_calib/$c" --threshold 0.1 --every 15
    done
    # 2) the eval clip, all frames
    $PY labeling/label.py --frames "$EVAL" --out "labels_raw/owl/$(basename $EVAL)" --threshold 0.1 ;;
  *) echo "usage: $0 yolo|owl"; exit 1 ;;
esac
