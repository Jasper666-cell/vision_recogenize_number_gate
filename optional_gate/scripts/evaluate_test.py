import argparse
from pathlib import Path
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

GATE_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = GATE_ROOT / "data.yaml"
TEST_IMG_DIR = GATE_ROOT / "datasets" / "gates" / "images" / "test"
TEST_LBL_DIR = GATE_ROOT / "datasets" / "gates" / "labels" / "test"
FIG_DIR = GATE_ROOT / "results" / "figures"


def imread_safe(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def calc_iou(box1, box2) -> float:
    ix1, iy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    ix2, iy2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    a2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


def load_gt_boxes(lbl_path: Path, W: int, H: int):
    if not lbl_path.exists():
        return []
    boxes = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        _, xc, yc, bw, bh = map(float, parts)
        boxes.append([(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H])
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(GATE_ROOT / "weights/best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=args.imgsz,
        device=0,
        plots=True,
        project=str(GATE_ROOT / "runs" / "val"),
        name="test_eval",
        exist_ok=True,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_dir = Path(metrics.save_dir)
    for fn in ["confusion_matrix.svg", "BoxPR_curve.svg", "confusion_matrix.png", "BoxPR_curve.png"]:
        src = save_dir / fn
        if src.exists():
            shutil.copy2(src, FIG_DIR / f"test_{fn}")

    gt_total = 0
    tp_total = 0
    fn_total = 0
    fp_total = 0

    for img_path in sorted(TEST_IMG_DIR.glob("*.jpg")):
        img = imread_safe(img_path)
        H, W = img.shape[:2]
        gts = load_gt_boxes(TEST_LBL_DIR / f"{img_path.stem}.txt", W, H)
        gt_total += len(gts)

        res = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=0.5, device=0, verbose=False)[0]
        preds = res.boxes.xyxy.cpu().numpy().tolist() if (res.boxes is not None and len(res.boxes) > 0) else []

        pairs = []
        for gi, gb in enumerate(gts):
            for pi, pb in enumerate(preds):
                v = calc_iou(gb, pb)
                if v >= args.iou:
                    pairs.append((v, gi, pi))
        pairs.sort(key=lambda x: x[0], reverse=True)

        mg, mp = set(), set()
        for _, gi, pi in pairs:
            if gi in mg or pi in mp:
                continue
            mg.add(gi)
            mp.add(pi)
            tp_total += 1

        fn_total += len(gts) - len(mg)
        fp_total += len(preds) - len(mp)

    print(f"Precision={metrics.box.mp:.4f}")
    print(f"Recall={metrics.box.mr:.4f}")
    print(f"mAP50={metrics.box.map50:.4f}")
    print(f"mAP50-95={metrics.box.map:.4f}")
    print(f"GT={gt_total}, TP={tp_total}, FN={fn_total}, FP={fp_total}")


if __name__ == "__main__":
    main()
