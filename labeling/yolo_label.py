"""
Auto-label frames with a COCO-pretrained YOLO + SAHI sliced inference.
Same output as label.py: one YOLO .txt per frame, class 0 = vehicle.

Setup:   pip install ultralytics sahi
Usage:   python label_yolo.py --frames frames/trainA --out labels_test/yolo --limit 5 --vis vis/yolo
         add --random (and optionally --seed 0) to pick 5 random frames instead of the first 5
"""
import argparse, json, random, time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# COCO class names we treat as "vehicle"
VEHICLE = {"car", "truck", "bus"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default="yolo11x.pt", help="downloaded automatically on first use")
    p.add_argument("--conf", type=float, default=0.2)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--random", action="store_true", help="pick frames at random instead of in order")
    p.add_argument("--seed", type=int, default=None, help="seed for --random (same seed = same frames)")
    p.add_argument("--vis", default="")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=args.weights,
        confidence_threshold=args.conf, device=device)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("vehicle\n")
    if args.vis:
        Path(args.vis).mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(args.frames).glob("*.jpg"))
    if args.random:
        frames = random.Random(args.seed).sample(frames, len(frames))  # shuffled copy
    frames = frames[: args.limit or None]
    log = open(out / "scores.jsonl", "a")

    for n, fp in enumerate(frames, 1):
        txt = out / (fp.stem + ".txt")
        if txt.exists() and not args.vis:
            continue
        t0 = time.time()
        img = Image.open(fp).convert("RGB")
        W, H = img.size
        # SAHI: slices the frame, runs YOLO per tile + full frame, shifts boxes back, merges duplicates
        res = get_sliced_prediction(
            img, model,
            slice_height=args.tile, slice_width=args.tile,
            overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
            perform_standard_pred=True,                       # full-frame pass for big close vehicles
            # NMS, not GREEDYNMM: GREEDYNMM replaces overlapping boxes by their UNION, which grew neighbouring
            # parked cars into one group box. NMS on IoS keeps the best box and drops ones mostly inside it.
            postprocess_type="NMS", postprocess_match_metric="IOS",
            postprocess_match_threshold=0.6, verbose=0)

        dets, cls = [], []
        for o in res.object_prediction_list:
            if o.category.name in VEHICLE:
                b = o.bbox
                dets.append(tuple(float(v) for v in (b.minx, b.miny, b.maxx, b.maxy, o.score.value)))
                cls.append(o.category.name)  # logged so fuse.py can include/exclude 

        with open(txt, "w") as f:
            for x1, y1, x2, y2, _ in dets:
                f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        log.write(json.dumps({"frame": fp.name, "dets": [[round(v, 2) for v in d] for d in dets], "cls": cls}) + "\n"); log.flush()

        if args.vis:
            d = ImageDraw.Draw(img)
            for x1, y1, x2, y2, s in dets:
                d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
                d.text((x1, max(0, y1 - 10)), f"{s:.2f}", fill=(255, 255, 0))
            img.save(Path(args.vis) / fp.name, quality=90)
        print(f"[{n}/{len(frames)}] {fp.name}: {len(dets)} boxes, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

# python3 yolo_label.py --frames frames/5382494-uhd_3840_2160_24fps --out labels_test/yolo --limit 20 --random --seed 0 --vis vis/yolo
# python3 yolo_label.py --frames frames/3405804-uhd_3840_2160_30fps --out labels_test/yolo --limit 20 --random --seed 0 --vis vis/yolo
# python3 yolo_label.py --frames frames/8457857-uhd_3840_2160_24fps --out labels_test/yolo --limit 20 --random --seed 0 --vis vis/yolo
# python3 yolo_label.py --frames frames/8968356-hd_1920_1080_30fps --out labels_test/yolo --limit 20 --random --seed 0 --vis vis/yolo
