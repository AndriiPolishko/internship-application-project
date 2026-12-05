"""
Build the YOLO training set from the 4 training clips. The eval clip is never used here.

  val   = frames reviewed by hand (labels_reviewed/reviewed_frames.json, labels from the CVAT export)
  train = all other training frames, with auto-labels: fused `vehicle` boxes only. `candidate` boxes are dropped:
          only 7% of them survived the hand review (labeling/compare_review.py).
  Frames within BUFFER of a val frame in the same clip are left out, so near-duplicates do not leak into val.

  python detector/build_dataset.py
"""
import json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "detector" / "data"
REVIEWED = ROOT / "labels_reviewed" / "cvat_partial" / "obj_train_data"
BUFFER = 6  # frames at 3 fps = 2 s


def main():
    val = set(json.loads((ROOT / "labels_reviewed/cvat_partial/reviewed_frames.json").read_text())["frames"])
    shutil.rmtree(OUT, ignore_errors=True)
    for s in ("train", "val"):
        (OUT / "images" / s).mkdir(parents=True); (OUT / "labels" / s).mkdir(parents=True)
    counts = {"train": [0, 0], "val": [0, 0], "skipped": [0, 0]}
    for clip_dir in sorted((ROOT / "frames").iterdir()):
        if not clip_dir.is_dir():
            continue
        frames = sorted(clip_dir.glob("*.jpg"))
        val_idx = [i for i, f in enumerate(frames) if f.name in val]
        for i, f in enumerate(frames):
            if f.name in val:
                split, lines = "val", [l for l in (REVIEWED / (f.stem + ".txt")).read_text().splitlines() if l.strip()]
            elif any(abs(i - j) <= BUFFER for j in val_idx):
                counts["skipped"][0] += 1
                continue
            else:
                split = "train"
                lines = [l for l in (ROOT / "labels_fused" / clip_dir.name / (f.stem + ".txt")).read_text().splitlines()
                         if l.startswith("0 ")]                       # class 0 = vehicle, drop 1 = candidate
            lines = ["0 " + l.split(maxsplit=1)[1] for l in lines]  # every reviewed box is a vehicle
            (OUT / "images" / split / f.name).symlink_to(f)
            (OUT / "labels" / split / (f.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[split][0] += 1; counts[split][1] += len(lines)
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    for k, (n, b) in counts.items():
        print(f"{k:8s} {n:4d} frames" + (f", {b} boxes" if k != "skipped" else " (buffer around val)"))


if __name__ == "__main__":
    main()
