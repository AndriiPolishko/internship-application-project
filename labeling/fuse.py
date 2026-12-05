"""
Fuse raw detections of YOLO11x+SAHI and OWLv2 into pre-labels for review in CVAT.

Both models were run at a LOW threshold (labeling/run_labelers.sh) and logged every box with its score in
scores.jsonl. This script decides what to keep. Per frame:
  1. drop boxes below each model's `low` threshold
  2. match YOLO and OWLv2 boxes 1:1 (greedy, highest IoU first, IoU >= match_iou)
  3. matched pair -> average of the two boxes, label `vehicle` (two different models agree)
     unmatched    -> `vehicle` if its score >= that model's `high` threshold, else `candidate`
Clips without OWLv2 output (the training clips, OWLv2 is too slow to run on all of them) use YOLO alone.

`candidate` only changes how a box is shown in CVAT (different colour = "look at me"). During review: delete
wrong boxes of either label, add missed ones as `vehicle`. Every box left after review counts as a vehicle.

Thresholds live in labeling/fusion_config.json. They are picked with `report` on a calibration sample of
TRAINING frames and frozen before any eval frame is reviewed.

  python labeling/fuse.py report     # agreement table per score bin on the training calibration sample
  python labeling/fuse.py fuse       # write labels_fused/<clip>/
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FRAME_ROOTS = [ROOT / "frames", ROOT / "frames_eval"]
CONFIG = Path(__file__).resolve().parent / "fusion_config.json"
CLASSES = ["vehicle", "candidate"]


# ---------- io ----------
def load_scores(clip_dir, classes=None):
    """{frame name: (N,5) array x1,y1,x2,y2,score}. scores.jsonl is appended to, so the LAST entry per frame wins.
    classes: keep only boxes of these COCO classes (YOLO logs a "cls" list; OWLv2 has none)."""
    out = {}
    f = Path(clip_dir) / "scores.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            d = np.array(r["dets"], dtype=float).reshape(-1, 5)
            if classes is not None and "cls" in r:
                d = d[np.array([c in classes for c in r["cls"]], dtype=bool).reshape(-1)]
            out[r["frame"]] = d
    return out


def frame_path(clip, name):
    for r in FRAME_ROOTS:
        p = r / clip / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{clip}/{name}")


# ---------- matching ----------
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-6)


def greedy_match(a, b, thr):
    """1:1 pairs (i, j) by descending IoU, IoU >= thr."""
    m = iou_matrix(a, b)
    pairs, used_a, used_b = [], set(), set()
    for k in np.argsort(-m, axis=None):
        i, j = np.unravel_index(k, m.shape)
        if m[i, j] < thr:
            break
        if i not in used_a and j not in used_b:
            pairs.append((int(i), int(j))); used_a.add(i); used_b.add(j)
    return pairs


# ---------- fusion ----------
def fuse_frame(yolo, owl, cfg):
    """Returns list of dicts: box (x1,y1,x2,y2), label, source, scores."""
    y = yolo[yolo[:, 4] >= cfg["yolo"]["low"]]
    o = owl[owl[:, 4] >= cfg["owl"]["low"]] if owl is not None else np.zeros((0, 5))
    pairs = greedy_match(y[:, :4], o[:, :4], cfg["match_iou"])
    out = []
    for i, j in pairs:
        out.append(dict(box=((y[i, :4] + o[j, :4]) / 2).tolist(), label="vehicle", source="both",
                        yolo=round(y[i, 4], 3), owl=round(o[j, 4], 3)))
    paired_y, paired_o = {i for i, _ in pairs}, {j for _, j in pairs}
    for name, dets, skip in (("yolo", y, paired_y), ("owl", o, paired_o)):
        for k in range(len(dets)):
            if k in skip:
                continue
            s = dets[k, 4]
            out.append(dict(box=dets[k, :4].tolist(), source=name, **{name: round(s, 3)},
                            label="vehicle" if s >= cfg[name]["high"] else "candidate"))
    return out


def write_yolo_txt(path, boxes, W, H):
    with open(path, "w") as f:
        for b in boxes:
            x1, y1, x2, y2 = b["box"]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            f.write(f"{CLASSES.index(b['label'])} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                    f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")


def cmd_fuse(args):
    cfg = json.loads(CONFIG.read_text())
    for clip_dir in sorted(Path(args.yolo).iterdir()):
        if not clip_dir.is_dir():
            continue
        clip = clip_dir.name
        if args.clips and clip not in args.clips:
            continue
        n_frames = len(list(frame_path(clip, "").glob("*.jpg")))
        yolo = load_scores(clip_dir, cfg["yolo_classes"])
        owl = load_scores(Path(args.owl) / clip) if (Path(args.owl) / clip).exists() else None
        if len(yolo) < n_frames or (owl is not None and len(owl) < n_frames):
            print(f"{clip}: SKIPPED, still labelling (yolo {len(yolo)}, owl {len(owl) if owl else '-'} of {n_frames} frames)")
            continue
        out = Path(args.out) / clip
        out.mkdir(parents=True, exist_ok=True)
        counts = {"vehicle": 0, "candidate": 0}
        with open(out / "fused.jsonl", "w") as log:
            for name in sorted(yolo):
                boxes = fuse_frame(yolo[name], owl[name] if owl else None, cfg)
                W, H = Image.open(frame_path(clip, name)).size
                write_yolo_txt(out / (Path(name).stem + ".txt"), boxes, W, H)
                log.write(json.dumps({"frame": name, "W": W, "H": H, "boxes": boxes}) + "\n")
                for b in boxes:
                    counts[b["label"]] += 1
        n = len(yolo)
        print(f"{clip}: {n} frames, models={'yolo+owl' if owl else 'yolo'}, "
              f"vehicle {counts['vehicle']} ({counts['vehicle'] / n:.1f}/frame), "
              f"candidate {counts['candidate']} ({counts['candidate'] / n:.1f}/frame)")


# ---------- calibration report ----------
def cmd_report(args):
    """For each model and score bin: how many boxes, and what fraction the OTHER model also found (any score >= 0.1).
    Agreement is a proxy for precision: it under-rates real small vehicles both models can miss."""
    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {"match_iou": 0.4}
    bins = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 1.01]
    stats = {m: np.zeros((len(bins) - 1, 2)) for m in ("yolo", "owl")}  # [n, n_matched]
    sizes = {m: [[] for _ in range(len(bins) - 1)] for m in ("yolo", "owl")}
    n_frames = 0
    for clip_dir in sorted(Path(args.calib).iterdir()):
        if not clip_dir.is_dir():
            continue
        owl, yolo = load_scores(clip_dir), load_scores(Path(args.yolo) / clip_dir.name, cfg.get("yolo_classes"))
        for name in owl:
            if name not in yolo:
                continue
            n_frames += 1
            y, o = yolo[name], owl[name]
            pairs = greedy_match(y[:, :4], o[:, :4], cfg["match_iou"])
            for m, dets, matched in (("yolo", y, {i for i, _ in pairs}), ("owl", o, {j for _, j in pairs})):
                for k, d in enumerate(dets):
                    b = np.searchsorted(bins, d[4], side="right") - 1
                    if 0 <= b < len(bins) - 1:
                        stats[m][b] += (1, k in matched)
                        sizes[m][b].append(max(d[2] - d[0], d[3] - d[1]))
    print(f"calibration frames with both models: {n_frames}\n")
    for m in ("yolo", "owl"):
        print(f"{m}: score bin | boxes/frame | % also found by the other model | median box side px")
        for b in range(len(bins) - 1):
            n, k = stats[m][b]
            med = np.median(sizes[m][b]) if sizes[m][b] else 0
            print(f"  [{bins[b]:.2f}, {min(bins[b + 1], 1):.2f})  {n / max(n_frames, 1):6.1f}  "
                  f"{100 * k / max(n, 1):5.0f}%  {med:6.0f}")
        print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fuse", "report"])
    p.add_argument("--yolo", default=str(ROOT / "labels_raw/yolo"))
    p.add_argument("--owl", default=str(ROOT / "labels_raw/owl"))
    p.add_argument("--calib", default=str(ROOT / "labels_raw/owl_calib"))
    p.add_argument("--out", default=str(ROOT / "labels_fused"))
    p.add_argument("--clips", nargs="*", help="only these clip folder names (default: all finished clips)")
    args = p.parse_args()
    cmd_fuse(args) if args.cmd == "fuse" else cmd_report(args)
