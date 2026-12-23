from pathlib import Path
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "data.yaml"

EXPERIMENTS = [
    ("yolo11n (imgsz=640)", PROJECT_ROOT / "runs/detect/digits_yolo11n_640/weights/best.pt", 640),
    ("yolo11n (imgsz=960)", PROJECT_ROOT / "runs/detect/digits_yolo11n_960/weights/best.pt", 960),
    ("yolo11s (imgsz=960)", PROJECT_ROOT / "runs/detect/digits_yolo11s_960/weights/best.pt", 960),
]

if __name__ == "__main__":
    rows = []
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for label, weight_path, imgsz in EXPERIMENTS:
        if not weight_path.exists():
            print(f"未找到权重: {weight_path}")
            continue
        model = YOLO(str(weight_path))
        for _ in range(3):
            model.predict(dummy, imgsz=imgsz, device=0, verbose=False)

        metrics = model.val(
            data=str(DATA_YAML),
            split="val",
            imgsz=imgsz,
            batch=1,
            device=0,
            project=str(PROJECT_ROOT / "runs" / "val"),
            name="compare_tmp",
            exist_ok=True,
            verbose=False,
        )
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        infer_ms = float(metrics.speed.get("inference", 0.0))
        rows.append((label, imgsz, p, r, map50, map50_95, infer_ms))

    print("\n| 实验组 | 输入尺寸 imgsz | Precision | Recall | mAP50 | mAP50-95 | 单帧耗时 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, imgsz, p, r, m50, m95, ms in rows:
        print(f"| {label} | {imgsz} | {p:.4f} | {r:.4f} | {m50:.4f} | {m95:.4f} | {ms:.2f} |")
