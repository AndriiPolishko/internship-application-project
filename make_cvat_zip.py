"""
Package YOLO labels from per-video folders into a CVAT "YOLO 1.1" import zip,
and copy the matching frames into one flat folder for uploading to CVAT.

Expected layout (one folder per video, same folder names under both roots):
  frames/<video>/<video>_000744.jpg
  labels_raw/yolo/<video>/<video>_000744.txt

Only frames that HAVE a label file are included (e.g. your 80 seed frames).

Usage:
  python make_cvat_zip.py --frames frames --labels labels_raw/yolo --upload-dir cvat_upload --out cvat_import.zip
  # optional: only some videos
  python make_cvat_zip.py ... --videos 3405804-uhd_3840_2160_30fps 5382494-uhd_3840_2160_24fps
"""
import argparse, shutil, zipfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--frames", default="frames", help="root with one folder of .jpg frames per video")
p.add_argument("--labels", default="labels_raw/yolo", help="root with one folder of .txt labels per video")
p.add_argument("--upload-dir", default="cvat_upload", help="flat folder of images to upload to CVAT")
p.add_argument("--out", default="cvat_import.zip")
p.add_argument("--videos", nargs="*", help="video folder names to include (default: all)")
p.add_argument("--every", type=int, default=1, help="only every N-th labelled frame per video (thinner review set)")
p.add_argument("--names", nargs="+", default=["vehicle"], help="class names in class-id order; the CVAT task needs the same labels")
args = p.parse_args()

frames_root, labels_root, upload = Path(args.frames), Path(args.labels), Path(args.upload_dir)
upload.mkdir(parents=True, exist_ok=True)
videos = args.videos or sorted(d.name for d in frames_root.iterdir() if d.is_dir())

train, seen = [], set()
with zipfile.ZipFile(args.out, "w") as z:
    z.writestr("obj.names", "\n".join(args.names) + "\n")
    z.writestr("obj.data", f"classes = {len(args.names)}\nnames = obj.names\ntrain = train.txt\n")
    for video in videos:
        n = 0
        for img in sorted((frames_root / video).glob("*.jpg"))[:: args.every]:
            txt = labels_root / video / (img.stem + ".txt")
            if not txt.exists():
                continue
            if img.name in seen:  # CVAT matches labels to images by file name only
                raise SystemExit(f"duplicate frame name across videos: {img.name}")
            seen.add(img.name)
            z.writestr(f"obj_train_data/{img.stem}.txt", txt.read_text())
            train.append(f"obj_train_data/{img.name}")
            shutil.copy2(img, upload / img.name)
            n += 1
        print(f"{video}: {n} frames")
    z.writestr("train.txt", "\n".join(train) + "\n")

print(f"total {len(train)} frames -> upload '{upload}/' to CVAT, then import '{args.out}' as YOLO 1.1")


# fused pre-labels (vehicle + candidate), train and eval as separate CVAT tasks:
# python make_cvat_zip.py --frames frames      --labels labels_fused --names vehicle candidate --upload-dir cvat_upload/train --out cvat_train.zip
# python make_cvat_zip.py --frames frames_eval --labels labels_fused --names vehicle candidate --upload-dir cvat_upload/eval  --out cvat_eval.zip
