# Small aerial vehicle tracker model project

## Part#1. Data preparation
To prepare given 4 videos to be used for segmentation for further training, I needed to decide how to extract frames from them. When choosing the FPS for extraction, I needed to balance between enough training data and keeping it small enough to be able to review it in a limited time given, and to avoid duplicated frames in the data. I've decided to use 3 FPS, resulting in 277 labeled frames. Ideally I would like to experiment with it and definetly use different FPS for each of these videos, cause they are different in terms of dynamics.

## Part#2. Labeling
### Labeling with a model
As said in task description, I used one label `vehicle` that groups cars, vans, trucks, buses. I've decided to leave out motorcycles and smaller vehicles, cause they are very different visually and I assume that they would damage how well model performs on the main target of the task- cars. Ideally, I would like to run experiment to test it.

For quicker labeling I used two models:
- **YOLO11x** (COCO weights) with SAHI on 640 px tiles, keeping the COCO classes car/truck/bus (COCO has no van);
- **OWLv2-base** (open-vocabulary) on 960 px tiles plus one full-frame pass, prompted with car/truck/bus/van.

All of these classes are merged into `vehicle`. OWLv2 is slow (about 13 s per frame on my Mac), so I ran both models only where label quality matters most: the two eval clips, and a 20-frame calibration sample from the training clips (every 15th frame). **The training clips were labeled by YOLO11x + SAHI alone.**

Where both models ran, their boxes are fused (`labeling/fuse.py`):
1. boxes below each model's low threshold are dropped (YOLO 0.10, OWLv2 0.30);
2. YOLO and OWLv2 boxes are matched one to one at IoU ≥ 0.4; a matched pair becomes one `vehicle` box, the average of the two;
3. a box the other model did not find is `vehicle` if its score is at or above the model's high threshold (YOLO 0.25, OWLv2 0.50), otherwise `candidate`, a "check me" label for the review.

On the training clips this comes down to: YOLO score ≥ 0.25 → `vehicle`, 0.10–0.25 → `candidate`. I picked the thresholds on the calibration sample, from how often the other model confirmed a box at each score, and froze them before looking at any eval frame (`labeling/fusion_config.json`).
### Hand labeling in CVAT
After getting the model labels, I started fixing them in CVAT. In 15 minutes I got through just 14 frames, so fixing all 277 was not an option in the given time. I reviewed the hardest clip, the dense urban intersection (3405804-uhd_3840_2160_30fps): its first 14 frames, about 4.5 seconds.

Then I compared the model labels on these 14 frames with my corrected ones. These are YOLO-only labels, the same kind the training set is built from:
- only 7% of `candidate` boxes (9 of 127) were real vehicles, so candidates were dropped from training completely;
- `vehicle` boxes had precision 0.58 and recall 0.90: on this clip, about 4 in 10 of them were not vehicles. This was measured on one clip only, the hardest one, so it may not hold for the other three.

### Labeling the eval videos

For evaluation I've took 23 frames of a given video and 8 frames of a new one eval video. Since the given video doesn't have footage of cars at 200-400m, I've took first 10 seconds of this video https://www.pexels.com/video/a-drone-footage-of-moving-cars-on-the-road-8177433/.

### Review counts (rule 2)
How many model boxes I kept, fixed, removed or added in CVAT (`labeling/compare_review.py`, model pre-labels vs. reviewed labels):

| Set | Frames reviewed | Model boxes | Boxes after review | Kept | Fixed | Removed | Added |
|---|---|---|---|---|---|---|---|
| Train, clip 3405804 (used as val) | 14 | 288 | 103 | 97 | 5 | 186 | 1 |
| Eval, given clip (13722965) | 23 | 87 | 60 | 52 | 7 | 28 | 1 |
| Eval, extra clip (eval_3_trimmed) | 8 | 299 | 242 | 232 | 8 | 59 | 2 |
| **Total** | **45** | **674** | **405** | **381** | **20** | **273** | **4** |

- Kept: the box was left as it was. Fixed: it was moved or resized (IoU with the final box below 0.9). Removed: no final box matches it at IoU 0.3 or more. Added: I drew it by hand.
- The other 263 training frames were not reviewed. Their model labels were used as they are, with `candidate` boxes dropped.

## Part#3 Training the tracker model and evaluating

For detector I've took yolo11-p34-tiny 2.6M parameters. I cut it to 491,178 parameters (3.4 GFLOPs at 640) by:
- removing the P5 / stride-32 level (vehicles here are small, and those layers hold most of the weights)
- removing the C2PSA attention block. It is located at P5 that we removed.
- using reg_max=1 (no DFL, as in YOLO26);
- halving the P4 head block to 64 channels;
- setting nc = 1. Cause we are tracking just one class- vehicles.

### Data
(detector/build_dataset.py): 257 training frames with 4,152 auto-labelled boxes. Validation is the 14 hand-reviewed frames, plus a 2-second buffer of left-out frames around them so near-duplicates do not leak in.

### Run
(detector/train.py): starts from COCO-pretrained `yolo11n.pt` (132 of 272 weight tensors fit the cut model: the stem, P3 and P4 layers), imgsz 1280, batch 8, Apple MPS. One training run: 20 minutes, 51 epochs.

### Rule 1: what was decided without the eval clips
Every choice below was made on training frames, before any eval number existed. The detector was trained once, and nothing was changed after the eval run.

| Decision | How it was made | Data used |
|---|---|---|
| Labeling thresholds (`labeling/fusion_config.json`) | How often the other labeler confirmed a box at each score. Frozen before any eval frame was reviewed | 20 calibration frames from the training clips |
| Training length | A 20-minute time budget, set before training (51 epochs). The learning-rate schedule follows the budget; no early stopping | — |
| Shipped checkpoint | `best.pt`, the epoch with the best val mAP50-95 (epoch 40: mAP50-95 0.48, mAP50 0.74) | val |
| Confidence threshold 0.40 | Max F1 at IoU 0.5 over thresholds 0.05–0.90 (val F1 0.685; `detector/evaluate.py threshold`, saved in `detector/threshold.json`) | val |

Val is the 14 hand-reviewed frames of training clip 3405804. It has no vehicles beyond about 170 m (every box is at least 64 px long at 4K), so the checkpoint and threshold were chosen without any far-band data.

## Part#4 Evaluation set up
The small script for approximating distance was used `detector/distance.py`

Distance measuring assumptions:
1. an 84° diagonal FOV, typical for DJI Mavic/Air-class drones (the clips have no metadata);
2. a car is 4.5 m long;
3. the long side of the box is the car's length.

At 4K this means 200 m ≈ 55 px and 400 m ≈ 28 px. Trucks and buses come out closer than they are, and foreshortened cars come out farther.

Rule 4: the 200–400 m band. The given eval clip has no vehicle beyond 200 m: all 60 of its ground-truth boxes are in the near band.

So I added a second eval clip, eval_3_trimmed, a highway shot. Its 8 labelled frames hold 73 vehicles at 200–400 m (and 95 at 0–200 m)

## Part#5 Metrics

Both eval clips together: 31 hand-labelled frames, 228 vehicles within 400 m, threshold 0.40 (chosen on val, see Rule 1). A further 74 labelled
vehicles are estimated beyond 400 m and left out.

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate TP/(TP+FN) | **0.59** (92/155) | **0.36** (26/73) |
| Precision TP/(TP+FP) | **0.64** (92/143) | **0.68** (26/38) |
| False alarms / min (FP × 60 / N_frames) | 99 | 23 |
| Time to first detection, mean | **0.16 s** (14 of 155 not detected within 3 s) | **0.34 s** (18 of 73 not detected within 3 s) |
| AP@0.5 | 0.65 | 0.47 |

AP@0.5 over both bands together: **0.59**.

### Demo videos
The shipped detector (threshold 0.40) on every frame of both eval clips, at half resolution. Red boxes are predictions with their confidence. Click a preview to open its video.

| Given eval clip: 30 s, vehicles at 0–200 m only | Extra eval clip: 10 s, vehicles at 0–400 m and beyond |
|---|---|
| <a href="results/eval_video_13722965_2160_3840_30fps.mp4"><img src="results/frames/13722965_2160_3840_30fps_000200.jpg" height="320" alt="Detector on the given eval clip"></a> | <a href="results/eval_video_eval_3_trimmed.mp4"><img src="results/frames/eval_3_trimmed_000064.jpg" height="320" alt="Detector on the extra eval clip"></a> |
| [`results/eval_video_13722965_2160_3840_30fps.mp4`](results/eval_video_13722965_2160_3840_30fps.mp4) | [`results/eval_video_eval_3_trimmed.mp4`](results/eval_video_eval_3_trimmed.mp4) |

The previews are labelled eval frames from `results/frames/`: green = ground truth, red = prediction.

The first, given, clip produces a lot of false positives, while the second one has almost 5x less. And when it does have it, is not something random, but a redundant box for a car, while on first clip we are getting everything marked as vehicle. I assume this is due to difference between training and test videos, and lack of straight top-down training data.

I've checked 'time to first detection' like this: for each ground-truth box, an OpenCV tracker follows the vehicle frame by frame through the full-frame-rate video until the detector fires on it. The delay is 0 if it is detected immediately. This measures delay from a random moment the vehicle is visible, not from when it enters the frame, so it is optimistic.

Outputs:
- `results/metrics.json`
- `results/frames/`: 4 frames per clip, green = ground truth, red = prediction
- `results/eval_video_*.mp4`: the detector on every frame of both eval clips (H.264)
- weights: `detector/runs/p34tiny/weights/best.pt` (1.2 MB)


## What could be done to improve the results
1. Better training data. It would be nice to experiment with diffent FPS for training sets. Also to build a set up with less falsy labels
2. More training sets
3. At this scale it would be interesting to experiment with having separate small models for each vehicle type, cause their signature is pretty diffrent

## AI ussage
I've used Claude code for planning and for writting code.

## How to run
Run every command from the repo root. Tested on an Apple M-series Mac with Python 3.14, torch 2.15, ultralytics 8.4.226, sahi 0.14.1 and transformers 5.25.1.

### 1. Set up
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg   # optional, for browser-playable demo videos (Linux: apt install ffmpeg)
```
Pretrained weights (`yolo11x.pt`, `detector/yolo11n.pt`, OWLv2) download automatically the first time they are needed. `detector/train.py` uses `device="mps"` (Apple silicon); on other machines change it to `0` (NVIDIA GPU) or `"cpu"`.

### 2. Get the videos
The videos are not in the repo. Download them from Pexels at the resolution shown and save them under these exact names: frame and label files are named after them.

| Role | Pexels page | Save as |
|---|---|---|
| train A | pexels.com/video/8968356 (1920×1080) | `videos/train/8968356-hd_1920_1080_30fps.mp4` |
| train B | pexels.com/video/5382494 (4K) | `videos/train/5382494-uhd_3840_2160_24fps.mp4` |
| train C | pexels.com/video/8457857 (4K) | `videos/train/8457857-uhd_3840_2160_24fps.mp4` |
| train D | pexels.com/video/3405804 (4K) | `videos/train/3405804-uhd_3840_2160_30fps.mp4` |
| eval | pexels.com/video/32179597 (4K, portrait) | `videos/eval/13722965_2160_3840_30fps.mp4` |
| extra eval (rule 4) | pexels.com/video/8177433 (4K), first 10 s | `videos/eval/eval_3_trimmed.mp4` |

To cut the extra eval clip: `ffmpeg -i <downloaded file>.mp4 -t 10 -c copy videos/eval/eval_3_trimmed.mp4`

### 3. Extract frames
```bash
python frames_extraction/extract_frames.py    # training clips, 3 fps -> frames/ (277 frames)
python frames_extraction/extract_frames.py --videos videos/eval/13722965_2160_3840_30fps.mp4 --out frames_eval
python frames_extraction/extract_frames.py --videos videos/eval/eval_3_trimmed.mp4 --out frames_eval --every-sec 1.3333
```

### 4. Reproduce the metrics with the shipped detector
The weights, the threshold and the reviewed ground truth are in the repo, so one command reproduces the metrics table:
```bash
python detector/evaluate.py eval
```
It writes `results/metrics.json`, `results/frames/` and `results/eval_video_*.mp4`.

### 5. Retrain the detector from the committed labels
`train.py` overwrites `detector/runs/p34tiny/`, so copy the shipped weights first if you want to keep them.
```bash
python detector/build_dataset.py        # detector/data/: 257 train frames (auto-labels) + 14 val frames (hand-reviewed)
python detector/train.py                # 20-minute budget -> detector/runs/p34tiny/weights/best.pt
python detector/evaluate.py threshold   # picks the confidence threshold on val -> detector/threshold.json
python detector/evaluate.py eval
```
The budget is wall-clock time, so a different machine trains a different number of epochs and the numbers will move a little.

### 6. Redo the labeling from scratch (optional)
The repo already holds the raw model outputs (`labels_raw/`), the fused labels (`labels_fused/`) and my reviewed labels (`labels_reviewed/`, `labels_gt/`). Redo these steps only to check the labeling itself. Timings are for an M-series Mac.

1. Label with both models and fuse. YOLO11x + SAHI takes about 3.5 s per 4K frame (about 20 min in total). OWLv2 takes about 11 s per frame (about 20 min for the eval clip and the calibration sample).
   ```bash
   bash labeling/run_labelers.sh yolo   # all training frames + the eval clip -> labels_raw/yolo/
   bash labeling/run_labelers.sh owl    # 20 calibration training frames + the eval clip -> labels_raw/owl_calib/, labels_raw/owl/
   python labeling/fuse.py report       # agreement table the thresholds were picked from (frozen in labeling/fusion_config.json)
   python labeling/fuse.py fuse --clips 3405804-uhd_3840_2160_30fps 5382494-uhd_3840_2160_24fps \
       8457857-uhd_3840_2160_24fps 8968356-hd_1920_1080_30fps 13722965_2160_3840_30fps   # -> labels_fused/
   bash labeling/prepare_eval_clip.sh videos/eval/eval_3_trimmed.mp4   # extra eval clip: label, fuse, CVAT package
   ```
   The shell scripts call `.venv/bin/python`; set `PY=...` to use another interpreter.
2. Package the fused labels for CVAT:
   ```bash
   python make_cvat_zip.py --frames frames --labels labels_fused --names vehicle candidate --upload-dir cvat_upload/train --out cvat_train.zip
   python make_cvat_zip.py --frames frames_eval --labels labels_fused --names vehicle candidate --videos 13722965_2160_3840_30fps --every 4 --upload-dir cvat_upload/eval --out cvat_eval.zip
   ```
3. In CVAT, create one task per package with the labels `vehicle` and `candidate`. Upload the images from the `cvat_upload/` folder, then import the zip as "YOLO 1.1". Delete wrong boxes of either label, including motorcycles and bicycles, and draw missed vehicles as `vehicle`. Export as "YOLO 1.1" and unzip into `labels_reviewed/cvat_partial/` (train), `labels_reviewed/cvat_eval/` (eval) and `labels_reviewed/cvat_eval_3/` (extra eval). The main eval clip's ground truth is read from `labels_gt/`; to use a new review, change its path in `EVAL_CLIPS` at the top of `detector/evaluate.py`.
4. Count the review changes (the rule 2 table) and save the list of reviewed frames that `build_dataset.py` uses as val:
   ```bash
   python labeling/compare_review.py labels_reviewed/cvat_partial
   python labeling/compare_review.py labels_reviewed/cvat_eval
   python labeling/compare_review.py labels_reviewed/cvat_eval_3
   ```
5. Continue with step 5.
