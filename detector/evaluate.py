"""
Evaluate the shipped detector on the held-out eval clip(s), per distance band.

  python detector/evaluate.py threshold   # pick the confidence threshold on VAL (training frames), rule 1
  python detector/evaluate.py eval        # metrics + example frames + demo video, writes results/

Eval clips and their hand-reviewed ground truth are listed in EVAL_CLIPS. To add a clip (e.g. one with vehicles at
200-400 m, rule 4): prepare it with labeling/prepare_eval_clip.sh, review it in CVAT, export, add one line, re-run.

Metrics, per band (band of a vehicle = distance from its box size, detector/distance.py):
  detection rate  TP / (TP + FN)         ground-truth box in the band, matched by a prediction at IoU >= 0.5
  precision       TP / (TP + FP)         an unmatched prediction is a FP of the band of its own box size
  false alarms/min FP * 60 / N_frames    the task's formula, N_frames = evaluated (labelled) frames
  time to first detection  see ttfd() below
  AP@0.5          all predictions, VOC all-point interpolation; also over both bands together
Boxes estimated beyond 400 m are left out of every number (and reported as a count).
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "labeling"))
from distance import BANDS, band_of, distance_m  # noqa: E402
from fuse import greedy_match, iou_matrix          # noqa: E402
from compare_review import load_reviewed           # noqa: E402

EVAL_CLIPS = {  # clip name -> reviewed ground truth (CVAT XML or unzipped YOLO 1.1 export)
    # hand-reviewed in CVAT (labels_reviewed/cvat_eval, not in git: CVAT metadata has personal info), saved as YOLO txt
    "13722965_2160_3840_30fps": ROOT / "labels_gt/13722965_2160_3840_30fps",
    # rule 4: the clip above has no vehicles beyond 200 m. Added oblique highway clip (Pexels), YOLO 1.1 export
    "eval_3_trimmed": ROOT / "labels_reviewed/cvat_eval_3",
}
WEIGHTS = HERE / "runs/p34tiny/weights/best.pt"
THRESHOLD_FILE = HERE / "threshold.json"
OUT = ROOT / "results"
IMGSZ, MATCH_IOU = 1280, 0.5
TTFD_MAX_S, TTFD_TRACK_IOU = 3.0, 0.3
NB = len(BANDS)


# ---------- prediction ----------
_model = None
def predict(img, conf):
    """img: BGR array or path. Returns (N,5) x1,y1,x2,y2,score."""
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(WEIGHTS))
    r = _model.predict(img, imgsz=IMGSZ, conf=conf, iou=0.6, max_det=300, verbose=False)[0]
    b = r.boxes
    return np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]]) if len(b) else np.zeros((0, 5))


def frame_idx(name):
    return int(Path(name).stem.rsplit("_", 1)[1])


# ---------- threshold on val ----------
def cmd_threshold():
    val = HERE / "data/images/val"
    gts, preds = [], []
    for img in sorted(val.glob("*.jpg")):
        H, W = cv2.imread(str(img)).shape[:2]
        rows = [list(map(float, l.split()[1:])) for l in (HERE / "data/labels/val" / (img.stem + ".txt")).read_text().split("\n") if l.strip()]
        gts.append(np.array([[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H] for cx, cy, w, h in rows]).reshape(-1, 4))
        preds.append(predict(str(img), 0.01))
    best = (0, 0)
    print("thr   prec  rec   F1")
    for t in np.arange(0.05, 0.91, 0.05):
        tp = fp = fn = 0
        for g, p in zip(gts, preds):
            p = p[p[:, 4] >= t]
            m = len(greedy_match(p[:, :4], g, MATCH_IOU)); tp += m; fp += len(p) - m; fn += len(g) - m
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        print(f"{t:.2f}  {pr:.2f}  {rc:.2f}  {f1:.2f}")
        if f1 > best[0]:
            best = (f1, round(float(t), 2))
    THRESHOLD_FILE.write_text(json.dumps({"conf": best[1], "val_f1": round(best[0], 3), "chosen_on": "val (hand-reviewed TRAINING frames), max F1 at IoU 0.5"}, indent=1))
    print(f"chosen threshold {best[1]} (val F1 {best[0]:.2f}) -> {THRESHOLD_FILE.relative_to(ROOT)}")


# ---------- AP ----------
def average_precision(frames, band):
    """frames: list of (gt boxes, gt bands, preds, W, H). band None = both bands together."""
    in_band = lambda b: (b is not None) if band is None else (b == band)
    n_gt, dets = 0, []
    for fi, (g, gb, p, W, H) in enumerate(frames):
        n_gt += sum(in_band(b) for b in gb)
        for k in range(len(p)):
            dets.append((p[k, 4], fi, k))
    dets.sort(key=lambda d: -d[0])
    used = [np.zeros(len(f[0]), bool) for f in frames]
    tp, fp = [], []
    for s, fi, k in dets:
        g, gb, p, W, H = frames[fi]
        ious = iou_matrix(p[k:k + 1, :4], g)[0] if len(g) else np.zeros(0)
        j = int(np.argmax(ious)) if len(ious) else -1
        if j >= 0 and ious[j] >= MATCH_IOU and not used[fi][j]:
            used[fi][j] = True
            if in_band(gb[j]):
                tp.append(1); fp.append(0)
        elif in_band(band_of(distance_m(p[k, :4], W, H))):
            tp.append(0); fp.append(1)
    if n_gt == 0:
        return None
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


# ---------- time to first detection ----------
def ttfd(video, gt_by_frame, video_preds, fps):
    """No vehicle IDs in the ground truth (frames are 1.3 s apart), so: for every ground-truth box at a labelled frame,
    the time until the detector first reports it, following the vehicle frame by frame with an OpenCV MIL tracker
    started on the ground-truth box. 0 if detected in that frame. Not detected within TTFD_MAX_S (or tracker lost)
    = censored. Returns {band: [delays, n_censored]}. Approximation of 'time from appearance to first detection':
    it measures from a random visible moment, not from the vehicle's entry into the frame."""
    out = {b: [[], 0] for b in range(NB)}
    cap = cv2.VideoCapture(str(video))
    for f, (gt, gb, missed) in gt_by_frame.items():
        for j in range(len(gt)):
            if gb[j] is None:
                continue
            if j not in missed:
                out[gb[j]][0].append(0.0)
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            s = 0.5
            x1, y1, x2, y2 = gt[j]
            tr = cv2.TrackerMIL_create()
            tr.init(cv2.resize(frame, None, fx=s, fy=s), (int(x1 * s), int(y1 * s), max(2, int((x2 - x1) * s)), max(2, int((y2 - y1) * s))))
            hit = None
            for k in range(1, int(TTFD_MAX_S * fps) + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                ok, (bx, by, bw, bh) = tr.update(cv2.resize(frame, None, fx=s, fy=s))
                if not ok:
                    break
                box = np.array([[bx / s, by / s, (bx + bw) / s, (by + bh) / s]])
                p = video_preds.get(f + k, np.zeros((0, 5)))
                if len(p) and iou_matrix(box, p[:, :4]).max() >= TTFD_TRACK_IOU:
                    hit = k / fps
                    break
            if hit is None:
                out[gb[j]][1] += 1
            else:
                out[gb[j]][0].append(hit)
    return out


# ---------- main evaluation ----------
def run_video(clip, thr, write_video=True):
    """Detector on every frame of the clip's video: predictions for TTFD + the demo video (half resolution)."""
    video = ROOT / "videos/eval" / f"{clip}.mp4"
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(OUT / f"eval_video_{clip}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W // 2, H // 2)) if write_video else None
    preds, i = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        p = predict(frame, thr); preds[i] = p
        if writer:
            small = cv2.resize(frame, (W // 2, H // 2))
            for x1, y1, x2, y2, s in p:
                cv2.rectangle(small, (int(x1 / 2), int(y1 / 2)), (int(x2 / 2), int(y2 / 2)), (0, 0, 255), 2)
                cv2.putText(small, f"{s:.2f}", (int(x1 / 2), int(y1 / 2) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(small, f"{clip}  frame {i}  detector p34-tiny (491k params)  conf>={thr}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(small)
        i += 1
    if writer:
        writer.release()
        to_h264(OUT / f"eval_video_{clip}.mp4")
    return video, preds, fps


def to_h264(path):
    """OpenCV writes MPEG-4 Part 2, which browsers (and GitHub) cannot play. Re-encode with ffmpeg if available."""
    import shutil, subprocess
    if not shutil.which("ffmpeg"):
        print(f"ffmpeg not found, {path.name} stays MPEG-4 Part 2")
        return
    tmp = path.with_suffix(".h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-crf", "26",
                    "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(path)


def cmd_eval():
    thr = json.loads(THRESHOLD_FILE.read_text())["conf"]
    OUT.mkdir(exist_ok=True); (OUT / "frames").mkdir(exist_ok=True)
    stats = {b: dict(tp=0, fn=0, fp=0, n_gt=0) for b in range(NB)}
    beyond, n_frames, ap_frames, ttfd_all, per_clip = 0, 0, [], {b: [[], 0] for b in range(NB)}, {}
    for clip, gt_src in EVAL_CLIPS.items():
        gt_all = {k: v for k, v in load_reviewed(gt_src).items() if k.startswith(clip)}
        (ROOT / "labels_gt" / clip).mkdir(parents=True, exist_ok=True)  # clean copy of the ground truth (no CVAT metadata)
        video, video_preds, fps = run_video(clip, thr)
        gt_by_frame = {}
        names = sorted(gt_all)
        for name in names:
            img = cv2.imread(str(ROOT / "frames_eval" / clip / name)); H, W = img.shape[:2]
            g = gt_all[name]
            (ROOT / "labels_gt" / clip / (Path(name).stem + ".txt")).write_text("".join(
                f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}\n" for a, b, c, d in g))
            gb = [band_of(distance_m(x, W, H)) for x in g]
            beyond += sum(b is None for b in gb)
            p_all = predict(img, 0.001)
            ap_frames.append((g, gb, p_all, W, H))
            p = p_all[p_all[:, 4] >= thr]
            pairs = greedy_match(p[:, :4], g, MATCH_IOU)
            matched_g, matched_p = {j for _, j in pairs}, {i for i, _ in pairs}
            for j, b in enumerate(gb):
                if b is not None:
                    stats[b]["n_gt"] += 1; stats[b]["tp" if j in matched_g else "fn"] += 1
            for i in range(len(p)):
                if i not in matched_p:
                    b = band_of(distance_m(p[i, :4], W, H))
                    if b is not None:
                        stats[b]["fp"] += 1
            gt_by_frame[frame_idx(name)] = (g, gb, {j for j in range(len(g)) if j not in matched_g})
            n_frames += 1
        for b, (d, c) in ttfd(video, gt_by_frame, video_preds, fps).items():
            ttfd_all[b][0] += d; ttfd_all[b][1] += c
        per_clip[clip] = dict(frames=len(names), gt_boxes=int(sum(len(v) for v in gt_all.values())))
        for name in names[:: max(1, len(names) // 4)][:4]:  # example frames: ground truth green, predictions red
            img = cv2.imread(str(ROOT / "frames_eval" / clip / name)); H, W = img.shape[:2]
            for x1, y1, x2, y2 in gt_all[name]:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 6)
            for x1, y1, x2, y2, s in predict(img, thr):
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
                cv2.putText(img, f"{s:.2f}", (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imwrite(str(OUT / "frames" / name), cv2.resize(img, (W // 2, H // 2)), [cv2.IMWRITE_JPEG_QUALITY, 85])

    res = {"threshold": thr, "n_frames": n_frames, "gt_boxes_beyond_400m": beyond, "clips": per_clip, "bands": {}}
    for b, (lo, hi) in enumerate(BANDS):
        s = stats[b]; d, cens = ttfd_all[b]
        res["bands"][f"{lo}-{hi} m"] = dict(
            gt_boxes=s["n_gt"], tp=s["tp"], fn=s["fn"], fp=s["fp"],
            detection_rate=round(s["tp"] / (s["tp"] + s["fn"]), 3) if s["n_gt"] else None,
            precision=round(s["tp"] / (s["tp"] + s["fp"]), 3) if s["tp"] + s["fp"] else None,
            false_alarms_per_min=round(s["fp"] * 60 / max(n_frames, 1), 2),
            ttfd_mean_s=round(float(np.mean(d)), 2) if d else None,
            ttfd_not_detected_within_3s=cens,
            ap50=(round(a, 3) if (a := average_precision(ap_frames, b)) is not None else None))
    a = average_precision(ap_frames, None)
    res["ap50_both_bands"] = round(a, 3) if a is not None else None
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"threshold": cmd_threshold, "eval": cmd_eval}[sys.argv[1]]()
