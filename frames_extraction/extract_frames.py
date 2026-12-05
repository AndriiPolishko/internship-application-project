"""
Extract frames from videos at a fixed rate.

Usage:
  python frames_extraction/extract_frames.py                                  # train clips -> frames/
  python frames_extraction/extract_frames.py --videos videos/eval/*.mp4 --out frames_eval
"""
import argparse, os

import cv2

TRAIN_VIDEOS = [
    'videos/train/3405804-uhd_3840_2160_30fps.mp4',
    'videos/train/5382494-uhd_3840_2160_24fps.mp4',
    'videos/train/8457857-uhd_3840_2160_24fps.mp4',
    'videos/train/8968356-hd_1920_1080_30fps.mp4',
]


def extract(video: str, out_dir: str, every_sec=1/3):
    '''
    Extract frames from a video every `every_sec` seconds and save them to `out_dir`.
    video: path to the video file
    out_dir: path to the output directory
    every_sec: interval in seconds between frames to extract. E.g. 1/2 gives 2 frames per second, 1/3 gives 3 frames per second, etc.
    '''
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps * every_sec))
    i = saved = 0
    name = os.path.splitext(os.path.basename(video))[0]

    while True:
        ok, frame = cap.read()

        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(f"{out_dir}/{name}_{i:06d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1

        i += 1

    print(name, "fps:", fps, "frames:", i, "saved:", saved, "step:", step)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="*", default=TRAIN_VIDEOS)
    p.add_argument("--out", default="frames", help="one sub-folder per video is created here")
    p.add_argument("--every-sec", type=float, default=1/3)
    args = p.parse_args()

    for video in args.videos:
        # Video name without extension to use as folder name
        video_name = os.path.splitext(os.path.basename(video))[0]
        extract(video, os.path.join(args.out, video_name), args.every_sec)
