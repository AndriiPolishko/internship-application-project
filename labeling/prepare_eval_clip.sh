#!/usr/bin/env bash
# Add an extra EVAL clip (rule 4: the main eval clip has no vehicles at 200-400 m).
# Extracts 1 frame every 4/3 s (same spacing as the main eval review), pre-labels with YOLO11x+SAHI and OWLv2,
# fuses with the frozen fusion_config.json, prints boxes per distance band, and builds a CVAT package.
# Run from the repo root:  bash labeling/prepare_eval_clip.sh videos/eval/<new clip>.mp4
set -e
PY=${PY:-.venv/bin/python}
VIDEO="$1"
[ -f "$VIDEO" ] || { echo "usage: $0 videos/eval/<clip>.mp4"; exit 1; }
CLIP=$(basename "${VIDEO%.*}")

$PY frames_extraction/extract_frames.py --videos "$VIDEO" --out frames_eval --every-sec 1.3333
$PY labeling/yolo_label.py --frames "frames_eval/$CLIP" --out "labels_raw/yolo/$CLIP" --weights yolo11x.pt --conf 0.1
$PY labeling/label.py --frames "frames_eval/$CLIP" --out "labels_raw/owl/$CLIP" --threshold 0.1
$PY labeling/fuse.py fuse --clips "$CLIP"
$PY detector/distance.py | grep -E "clip|$CLIP"
$PY make_cvat_zip.py --frames frames_eval --labels labels_fused --names vehicle candidate --videos "$CLIP" \
    --upload-dir "cvat_upload/eval_$CLIP" --out "cvat_eval_$CLIP.zip"
