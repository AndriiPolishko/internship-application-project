"""
Train the <500k-parameter detector (detector/yolo11-p34-tiny.yaml, 491,178 params).

Fixed BEFORE looking at any eval number (rule 1): a 20-minute training budget, imgsz 1280, and the checkpoint
with the best val mAP50-95 (ultralytics best.pt). Val = hand-reviewed training frames, see build_dataset.py.

  python detector/train.py
"""
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    model = YOLO(str(HERE / "yolo11-p34-tiny.yaml"))
    model.load(str(HERE / "yolo11n.pt"))   # COCO-pretrained: 132/272 tensors match (stem, P3, P4 layers)
    model.info()
    model.train(
        data=str(HERE / "data" / "data.yaml"),
        imgsz=1280,          # 4K frames are shrunk 3x; a 4.5 m car at ~400 m is then ~8 px
        epochs=300, time=1 / 3,  # time budget in hours, overrides epochs; LR schedule follows the budget
        batch=8, device="mps", workers=2, cache="ram",
        single_cls=True, patience=300,
        project=str(HERE / "runs"), name="p34tiny", exist_ok=True,
        plots=True, verbose=False,
    )
