from pathlib import Path
import random
import cv2
import numpy as np

GATE_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = GATE_ROOT / "datasets" / "gates"
FIG_DIR = GATE_ROOT / "results" / "figures"


def imread_safe(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_safe(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def main():
    splits = ["train", "val", "test"]
    split_imgs = {}
    split_pos_imgs = {}
    split_boxes = {}
    errors = []
    samples = []

    for s in splits:
        img_dir = DATASET_DIR / "images" / s
        lbl_dir = DATASET_DIR / "labels" / s
        imgs = sorted(img_dir.glob("*.jpg"))
        split_imgs[s] = len(imgs)
        pos_cnt = 0
        box_cnt = 0

        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            pos_cnt += 1
            cur_boxes = []
            for idx, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"{lbl_path.name}:{idx}")
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:])
                if cls_id != 0 or not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"{lbl_path.name}:{idx}")
                    continue
                box_cnt += 1
                cur_boxes.append((xc, yc, w, h))
            if s == "train" and cur_boxes:
                samples.append((img_path, cur_boxes))

        split_pos_imgs[s] = pos_cnt
        split_boxes[s] = box_cnt

    print(f"errors={len(errors)}")
    print("| 数据集划分 | 总图片数 | 含门框图片数 | 门框标注框总数 |")
    print("| :---: | :---: | :---: | :---: |")
    for s in splits:
        print(f"| {s} | {split_imgs[s]} | {split_pos_imgs[s]} | {split_boxes[s]} |")
    print(f"| 合计 | {sum(split_imgs.values())} | {sum(split_pos_imgs.values())} | {sum(split_boxes.values())} |")

    if samples:
        random.seed(42)
        chosen = random.sample(samples, min(6, len(samples)))
        tiles = []
        for img_path, boxes in chosen:
            img = imread_safe(img_path)
            H, W = img.shape[:2]
            for xc, yc, bw, bh in boxes:
                x1 = int((xc - bw / 2) * W)
                y1 = int((yc - bh / 2) * H)
                x2 = int((xc + bw / 2) * W)
                y2 = int((yc + bh / 2) * H)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 100), 3)
                cv2.putText(img, "gate", (x1, max(28, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 230, 100), 2, cv2.LINE_AA)
            cv2.putText(img, img_path.name, (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (640, 360)))
        while len(tiles) < 6:
            tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        imwrite_safe(FIG_DIR / "gate_label_examples.jpg", grid)


if __name__ == "__main__":
    main()
