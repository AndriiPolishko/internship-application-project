"""
Compare reviewed labels (CVAT XML export) with the fused pre-labels they started from.

Gives: which frames were reviewed (any box changed), how many boxes were kept / removed / fixed / added
(rule 2 of the task), and how good the pre-labels were on those frames, split by fusion label and box size.

  python labeling/compare_review.py labels_reviewed/cvat_partial               # YOLO 1.1 export, unzipped
  python labeling/compare_review.py labels_reviewed/x/annotations.xml          # or CVAT XML export
"""
import json, sys, xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse import greedy_match, iou_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MATCH_IOU, SAME_IOU = 0.3, 0.9   # matched below SAME_IOU = box was moved/resized ("fixed")
SIZE_BINS = [0, 32, 64, 128, 1e9]  # long side of the box in px, 4K-equivalent


def load_cvat_xml(path):
    """{frame name: (N,4) array of boxes}. Every remaining box counts as a vehicle, whatever its label."""
    out = {}
    for img in ET.parse(path).getroot().iter("image"):
        b = [[float(x.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")] for x in img.iter("box")]
        out[img.get("name")] = np.array(b).reshape(-1, 4)
    return out


def load_yolo_dir(d):
    """CVAT 'YOLO 1.1' export: obj_train_data/<frame>.txt, normalised cx cy w h. Image size from the frame itself."""
    from fuse import frame_path
    from PIL import Image
    out = {}
    files = sorted(Path(d).glob("obj_train_data/*.txt")) or sorted(Path(d).glob("*.txt"))  # CVAT export or plain dir
    for t in files:
        name = t.stem + ".jpg"
        clip = t.stem.rsplit("_", 1)[0]
        W, H = Image.open(frame_path(clip, name)).size
        rows = [list(map(float, l.split()[1:])) for l in t.read_text().splitlines() if l.strip()]
        out[name] = np.array([[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                              for cx, cy, w, h in rows]).reshape(-1, 4)
    return out


def load_reviewed(path):
    path = Path(path)
    return load_cvat_xml(path) if path.suffix == ".xml" else load_yolo_dir(path)


def load_fused():
    out = {}
    for f in (ROOT / "labels_fused").glob("*/fused.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[r["frame"]] = r
    return out


def size_bin(box, W):
    side = max(box[2] - box[0], box[3] - box[1]) * 3840 / max(W, 1)  # 1080p clip -> 4K-equivalent px
    return int(np.searchsorted(SIZE_BINS, side, side="right") - 1)


def compare(reviewed, fused):
    per_frame, frames = {}, []
    for name, gt in reviewed.items():
        if name not in fused:
            continue
        r = fused[name]
        pre = np.array([b["box"] for b in r["boxes"]]).reshape(-1, 4)
        pairs = greedy_match(pre, gt, MATCH_IOU)
        m = iou_matrix(pre, gt)
        fixed = sum(m[i, j] < SAME_IOU for i, j in pairs)
        kept_pre = {i for i, _ in pairs}
        res = dict(n_pre=len(pre), n_gt=len(gt), kept=len(pairs) - fixed, fixed=fixed,
                   removed=len(pre) - len(pairs), added=len(gt) - len(pairs), pairs=pairs, kept_pre=kept_pre)
        per_frame[name] = res
        if res["fixed"] or res["removed"] or res["added"]:
            frames.append(name)
    return per_frame, sorted(frames)


def main(xml_path):
    reviewed, fused = load_reviewed(xml_path), load_fused()
    per_frame, frames = compare(reviewed, fused)
    print(f"frames in export: {len(reviewed)}, reviewed (any change): {len(frames)}")
    print("  " + ", ".join(frames))
    tot = defaultdict(int)
    by_label = defaultdict(lambda: [0, 0])                  # fusion label -> [boxes, kept]
    by_size = defaultdict(lambda: [0, 0, 0])                # size bin -> [pre boxes, pre kept, gt boxes]
    by_src = defaultdict(lambda: [0, 0])
    for name in frames:
        res, r = per_frame[name], fused[name]
        for k in ("n_pre", "n_gt", "kept", "fixed", "removed", "added"):
            tot[k] += res[k]
        for i, b in enumerate(r["boxes"]):
            ok = i in res["kept_pre"]
            by_label[b["label"]][0] += 1; by_label[b["label"]][1] += ok
            s = b.get("yolo", b.get("owl", 0)); src = f'{b["source"]} {"<0.25" if s < 0.25 else ">=0.25"}'
            by_src[src][0] += 1; by_src[src][1] += ok
            sb = size_bin(b["box"], r["W"]); by_size[sb][0] += 1; by_size[sb][1] += ok
        gt = reviewed[name]
        for g in gt:
            by_size[size_bin(g, r["W"])][2] += 1
    n = len(frames)
    print(f"\nrule-2 counts on {n} reviewed frames: pre-label boxes {tot['n_pre']}, after review {tot['n_gt']}")
    print(f"  kept unchanged {tot['kept']}, fixed {tot['fixed']}, removed {tot['removed']}, added {tot['added']}")
    print(f"\npre-label precision (all boxes)     : {(tot['kept'] + tot['fixed']) / max(tot['n_pre'], 1):.2f}")
    print(f"pre-label recall    (all boxes)     : {(tot['kept'] + tot['fixed']) / max(tot['n_gt'], 1):.2f}")
    v = by_label["vehicle"]
    print(f"pre-label precision (vehicle only)  : {v[1] / max(v[0], 1):.2f}")
    print(f"pre-label recall    (vehicle only)  : {v[1] / max(tot['n_gt'], 1):.2f}")
    print("\nkept rate by fusion label:")
    for k, (a, b) in sorted(by_label.items()):
        print(f"  {k:10s} {b:4d}/{a:4d} = {b / max(a, 1):.2f}")
    print("kept rate by source and score:")
    for k, (a, b) in sorted(by_src.items()):
        print(f"  {k:12s} {b:4d}/{a:4d} = {b / max(a, 1):.2f}")
    print("by box size (long side, 4K-equivalent px): pre-label precision | recall | reviewed boxes")
    for k in sorted(by_size):
        a, b, g = by_size[k]
        print(f"  {SIZE_BINS[k]:>4.0f}-{SIZE_BINS[k + 1]:<5.0f} {b / max(a, 1):.2f} | {b / max(g, 1):.2f} | {g}")
    src = Path(xml_path)
    out = (src.parent if src.suffix == ".xml" else src) / "reviewed_frames.json"  # next to the export it describes
    out.write_text(json.dumps({"source": str(xml_path), "frames": frames}, indent=1))
    print(f"\nreviewed frame list -> {out.resolve().relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "labels_reviewed/cvat_partial")
