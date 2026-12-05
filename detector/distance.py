"""
Distance to a vehicle from its box size (pinhole camera).

  distance_m = CAR_LENGTH_M * f_px / box_long_side_px
  f_px       = (image diagonal in px / 2) / tan(DIAG_FOV / 2)

Assumptions (README):
  - CAR_LENGTH_M = 4.5: a typical car. Trucks/buses are longer, so they come out closer than they are.
  - DIAG_FOV = 84 deg: typical DJI drone camera (Mavic/Air class quote ~82-84 deg diagonal). The clips have no metadata.
  - The long side of the box is the car's length. In an oblique view a car pointing away from the camera is
    foreshortened, its box is shorter, so its distance is over-estimated.
  - The FOV covers the full frame at any resolution (no crop), so f_px scales with the frame size.

  python detector/distance.py            # boxes per distance band, per clip, from the fused pre-labels
"""
import json, math
from pathlib import Path

CAR_LENGTH_M = 4.5
DIAG_FOV_DEG = 84.0
BANDS = [(0, 200), (200, 400)]


def focal_px(W, H):
    return math.hypot(W, H) / 2 / math.tan(math.radians(DIAG_FOV_DEG) / 2)


def distance_m(box, W, H):
    side = max(box[2] - box[0], box[3] - box[1])
    return CAR_LENGTH_M * focal_px(W, H) / max(side, 1e-6)


def band_of(d):
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= d < hi:
            return i
    return None  # beyond 400 m


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print(f"f_px at 3840x2160: {focal_px(3840, 2160):.0f}  -> 200 m = {CAR_LENGTH_M * focal_px(3840, 2160) / 200:.0f} px, "
          f"400 m = {CAR_LENGTH_M * focal_px(3840, 2160) / 400:.0f} px box length")
    print(f"{'clip':32s} {'which boxes':22s} {'0-200':>7s} {'200-400':>8s} {'>400':>6s}  per frame 200-400")
    for f in sorted(root.glob("labels_fused/*/fused.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        for name, keep in (("vehicle only", lambda b: b["label"] == "vehicle"), ("vehicle + candidate", lambda b: True)):
            c = [0, 0, 0]
            for r in rows:
                for b in r["boxes"]:
                    if keep(b):
                        k = band_of(distance_m(b["box"], r["W"], r["H"]))
                        c[2 if k is None else k] += 1
            print(f"{f.parent.name:32s} {name:22s} {c[0]:7d} {c[1]:8d} {c[2]:6d}  {c[1] / len(rows):.1f}")
