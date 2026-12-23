import argparse
from collections import Counter
from pathlib import Path
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "data.yaml"
TEST_IMG_DIR = PROJECT_ROOT / "datasets" / "digits" / "images" / "test"
TEST_LBL_DIR = PROJECT_ROOT / "datasets" / "digits" / "labels" / "test"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
ERR_DIR = PROJECT_ROOT / "results" / "error_cases"


def imread_safe(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_safe(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def calc_iou(box1, box2) -> float:
    ix1, iy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    ix2, iy2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def is_edge_truncated(box, W: int, H: int) -> bool:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if (y1 <= 4 or y2 >= H - 4) and bh < 0.62 * bw:
        return True
    if (x1 <= 4 or x2 >= W - 4) and bw < 0.62 * bh:
        return True
    return False


def load_gt_boxes(lbl_path: Path, W: int, H: int):
    if not lbl_path.exists():
        return []
    gts = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:])
        x1, y1 = (xc - bw / 2) * W, (yc - bh / 2) * H
        x2, y2 = (xc + bw / 2) * W, (yc + bh / 2) * H
        gts.append((cls_id, [x1, y1, x2, y2]))
    return gts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "weights/best.pt"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=args.imgsz,
        device=0,
        plots=True,
        project=str(PROJECT_ROOT / "runs" / "val"),
        name="test_eval",
        exist_ok=True,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_dir = Path(metrics.save_dir)
    for cm_name in [
        "confusion_matrix.svg",
        "confusion_matrix_normalized.svg",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
    ]:
        src = save_dir / cm_name
        if src.exists():
            shutil.copy2(src, FIG_DIR / f"test_{cm_name}")

    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    stats = {c: {"gt": 0, "correct": 0, "miscls": 0, "missed": 0, "fp": 0} for c in range(10)}
    confusion_pairs = Counter()

    if ERR_DIR.exists():
        shutil.rmtree(ERR_DIR)
    ERR_DIR.mkdir(parents=True, exist_ok=True)

    test_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    error_img_count = 0

    for img_path in test_imgs:
        img = imread_safe(img_path)
        H, W = img.shape[:2]
        gts = load_gt_boxes(TEST_LBL_DIR / f"{img_path.stem}.txt", W, H)
        for gt_cls, _ in gts:
            stats[gt_cls]["gt"] += 1

        res = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=0.5, agnostic_nms=True, device=0, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for b, cf, cl in zip(xyxy, confs, clss):
                b_list = b.tolist()
                if is_edge_truncated(b_list, W, H):
                    continue
                preds.append((int(cl), float(cf), b_list))

        candidates = []
        for gi, (_, gbox) in enumerate(gts):
            for pi, (_, _, pbox) in enumerate(preds):
                iou_val = calc_iou(gbox, pbox)
                if iou_val >= args.iou:
                    candidates.append((iou_val, gi, pi))
        candidates.sort(key=lambda x: x[0], reverse=True)

        matched_gt = set()
        matched_pred = set()
        img_errors = []

        for iou_val, gi, pi in candidates:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            gt_cls = gts[gi][0]
            pr_cls, pr_conf, _ = preds[pi]
            if gt_cls == pr_cls:
                stats[gt_cls]["correct"] += 1
            else:
                stats[gt_cls]["miscls"] += 1
                confusion_pairs[(gt_cls, pr_cls)] += 1
                img_errors.append(f"miscls_{gt_cls}to{pr_cls}")

        for gi, (gt_cls, _) in enumerate(gts):
            if gi not in matched_gt:
                stats[gt_cls]["missed"] += 1
                img_errors.append(f"miss_{gt_cls}")

        for pi, (pr_cls, _, _) in enumerate(preds):
            if pi not in matched_pred:
                stats[pr_cls]["fp"] += 1
                img_errors.append(f"fp_{pr_cls}")

        if img_errors:
            error_img_count += 1
            vis = img.copy()
            for gt_cls, (x1, y1, x2, y2) in gts:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
                cv2.putText(vis, f"GT:{gt_cls}", (int(x1), max(22, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 0), 2, cv2.LINE_AA)
            for pr_cls, pr_conf, (x1, y1, x2, y2) in preds:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(vis, f"Pred:{pr_cls}({pr_conf:.2f})", (int(x1), min(H - 10, int(y2) + 24)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
            tag = "_".join(img_errors[:3])
            imwrite_safe(ERR_DIR / f"{img_path.stem}__{tag}.jpg", vis)

    print(f"\n| 数字类别 | 真实框总数 | 正确识别 | 错分类 | 漏检 | 误检 |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    tot = Counter()
    for c in range(10):
        s = stats[c]
        print(f"| {c} | {s['gt']} | {s['correct']} | {s['miscls']} | {s['missed']} | {s['fp']} |")
        for k in ("gt", "correct", "miscls", "missed", "fp"):
            tot[k] += s[k]
    print(f"| 合计 | {tot['gt']} | {tot['correct']} | {tot['miscls']} | {tot['missed']} | {tot['fp']} |")

    for (g, p), cnt in confusion_pairs.most_common():
        print(f"{g} -> {p}: {cnt}")
    print(f"error_images={error_img_count}")


if __name__ == "__main__":
    main()
