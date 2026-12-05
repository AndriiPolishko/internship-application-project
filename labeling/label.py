"""
Auto-label extracted frames with OWLv2 (open-vocabulary detector).

Pipeline per frame:
  1. cut frame into overlapping square tiles (+ one full-frame pass)
  2. run OWLv2 on every tile with text prompts ("car", "truck", ...)
  3. shift tile boxes back into frame coordinates
  4. merge duplicates from overlapping tiles (greedy merge, SAHI-style)
  5. map every prompt to class 0 = vehicle, write one YOLO .txt per frame

Usage:
  # quick test on 5 frames of one clip, with pictures to inspect
  python label.py --frames frames/trainA --out labels_raw/trainA --limit 5 --vis vis/trainA

  # full run
  python label.py --frames frames/trainA --out labels_raw/trainA
"""
import argparse, json, os, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported mps ops fall back to CPU

import torch
from PIL import Image, ImageDraw
from transformers import Owlv2Processor, Owlv2ForObjectDetection

PROMPTS = ["a photo of a car", "a photo of a truck", "a photo of a bus", "a photo of a van"]
MODELS = {
    "base": "google/owlv2-base-patch16-ensemble",
    "large": "google/owlv2-large-patch14-ensemble",
}


# ---------- tiling ----------
def tile_starts(length, tile, overlap):
    """Start positions so tiles cover [0, length) with the given overlap; last tile aligned to the edge."""
    if length <= tile:
        return [0]
    stride = int(tile * (1 - overlap))
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return starts


def make_tiles(img, tile, overlap):
    W, H = img.size
    tiles = []
    for y in tile_starts(H, tile, overlap):
        for x in tile_starts(W, tile, overlap):
            tiles.append((img.crop((x, y, x + tile, y + tile)), x, y))
    return tiles


# ---------- merging duplicates ----------
# An earlier version merged overlapping boxes into their union (SAHI's GREEDYNMM). With OWLv2 that is harmful:
# it sometimes outputs one box around a whole row of cars, and every car box inside it got grown to that size.
# Now: (1) drop tile boxes cut by an inner tile edge -- with overlap, the whole vehicle is seen by a
# neighbouring tile or by the full-frame pass; (2) plain IoU NMS, keeping the highest-scoring box.
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, union)


def nms(dets, thr):
    """dets: list of (x1,y1,x2,y2,score). Keep the highest-scoring box, drop boxes with IoU > thr to a kept one."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(iou(d, k) <= thr for k in kept):
            kept.append(d)
    return kept


def cut_by_inner_edge(box, ox, oy, tile, W, H, margin=2):
    """True if a tile-local box touches a tile edge that is inside the frame (so the object is probably truncated)."""
    x1, y1, x2, y2 = box
    return ((ox > 0 and x1 <= margin) or (oy > 0 and y1 <= margin)
            or (ox + tile < W and x2 >= tile - margin) or (oy + tile < H and y2 >= tile - margin))


# ---------- model ----------
def run_owl(model, processor, images, sizes, threshold, device):
    """images: list of PIL images; sizes: square side used for each image's box coords."""
    inputs = processor(text=[PROMPTS] * len(images), images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target = torch.tensor([[s, s] for s in sizes], device=device)
    post = getattr(processor, "post_process_grounded_object_detection", None) or processor.post_process_object_detection
    results = post(outputs=outputs, threshold=threshold, target_sizes=target)
    return [(r["boxes"].cpu().tolist(), r["scores"].cpu().tolist()) for r in results]


def label_frame(img, model, processor, args, device):
    W, H = img.size
    dets = []
    tiles = make_tiles(img, args.tile, args.overlap)
    for i in range(0, len(tiles), args.batch):
        chunk = tiles[i : i + args.batch]
        res = run_owl(model, processor, [t[0] for t in chunk], [args.tile] * len(chunk), args.threshold, device)
        for (boxes, scores), (_, ox, oy) in zip(res, chunk):
            dets += [(b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy, s) for b, s in zip(boxes, scores)
                     if not cut_by_inner_edge(b, ox, oy, args.tile, W, H)]
    if not args.no_full:  # full-frame pass catches big close vehicles split across tiles
        (boxes, scores), = run_owl(model, processor, [img], [max(W, H)], args.threshold, device)
        dets += [(*b, s) for b, s in zip(boxes, scores)]

    # clip to frame, drop degenerate and absurdly large boxes (road, whole lanes, ...)
    clean = []
    for x1, y1, x2, y2, s in dets:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        if (x2 - x1) * (y2 - y1) > args.max_area * W * H:
            continue
        clean.append((x1, y1, x2, y2, s))
    return nms(clean, args.nms_iou)


def write_yolo(path, dets, W, H):
    with open(path, "w") as f:
        for x1, y1, x2, y2, _ in dets:
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            f.write(f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")


def draw(img, dets, path):
    im = img.copy()
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2, s in dets:
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        d.text((x1, max(0, y1 - 10)), f"{s:.2f}", fill=(255, 255, 0))
    im.save(path, quality=90)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True, help="folder with .jpg frames of one clip")
    p.add_argument("--out", required=True, help="folder for YOLO .txt labels")
    p.add_argument("--model", choices=MODELS, default="base")
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument("--tile", type=int, default=960, help="square tile side in px (OWLv2 input is 960)")
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--batch", type=int, default=4, help="tiles per forward pass")
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--max-area", type=float, default=0.15, help="drop boxes bigger than this fraction of the frame")
    p.add_argument("--no-full", action="store_true", help="skip the full-frame pass")
    p.add_argument("--limit", type=int, default=0, help="only first N frames (for testing)")
    p.add_argument("--every", type=int, default=1, help="take every N-th frame (spread a small sample over the clip)")
    p.add_argument("--vis", default="", help="folder to save frames with drawn boxes")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={MODELS[args.model]}")
    processor = Owlv2Processor.from_pretrained(MODELS[args.model])
    model = Owlv2ForObjectDetection.from_pretrained(MODELS[args.model]).to(device).eval()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("vehicle\n")
    if args.vis:
        Path(args.vis).mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(args.frames).glob("*.jpg"))
    frames = frames[:: args.every]
    if args.limit:
        frames = frames[: args.limit]

    log = open(out / "scores.jsonl", "a")  # raw boxes + scores, for later analysis
    for n, fp in enumerate(frames, 1):
        txt = out / (fp.stem + ".txt")
        if txt.exists() and not args.vis:  # resume after a crash
            continue
        t0 = time.time()
        img = Image.open(fp).convert("RGB")
        dets = label_frame(img, model, processor, args, device)
        write_yolo(txt, dets, *img.size)
        log.write(json.dumps({"frame": fp.name, "dets": [[round(v, 2) for v in d] for d in dets]}) + "\n"); log.flush()
        if args.vis:
            draw(img, dets, Path(args.vis) / fp.name)
        print(f"[{n}/{len(frames)}] {fp.name}: {len(dets)} boxes, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

# main("frames/3405804-uhd_3840_2160_30fps", "labels_raw/train_test", limit=5, vis="vis/train_test")
# python3 labeling/label.py --frames ../frames/8968356-hd_1920_1080_30fps --out labels_raw/train_test --threshold 0.4 --vis "vis/train_test" --limit 5
# python3 yolo_label.py --frames frames/5382494-uhd_3840_2160_24fps --out labels_test/yolo --limit 5 --vis vis/yolo
