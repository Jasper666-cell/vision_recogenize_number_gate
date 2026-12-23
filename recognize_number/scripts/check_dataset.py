from pathlib import Path
import random
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "digits"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
COLORS = [
    (255, 128, 0), (0, 200, 255), (0, 220, 100), (255, 80, 180), (80, 120, 255),
    (200, 200, 0), (0, 140, 255), (180, 80, 255), (60, 230, 180), (80, 80, 255),
]


def imread_safe(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_safe(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def check_and_summarize():
    splits = ["train", "val", "test"]
    class_imgs = {s: {c: set() for c in range(10)} for s in splits}
    class_boxes = {s: {c: 0 for c in range(10)} for s in splits}
    split_img_counts = {}
    split_empty_counts = {}
    errors = []
    showcase_candidates = []
    for s in splits:
        img_dir = DATASET_DIR / "images" / s
        lbl_dir = DATASET_DIR / "labels" / s
        imgs = sorted(img_dir.glob("*.jpg"))
        split_img_counts[s] = len(imgs)
        empty_cnt = 0
        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                empty_cnt += 1
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_cnt += 1
                continue
            boxes_in_img = []
            has_6_or_9 = False
            for line_no, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"{lbl_path.name} 第{line_no}行格式错误: {ln}")
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    errors.append(f"{lbl_path.name} 第{line_no}行包含非数字: {ln}")
                    continue
                if not (0 <= cls_id <= 9):
                    errors.append(f"{lbl_path.name} 第{line_no}行类别越界: {cls_id}")
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"{lbl_path.name} 第{line_no}行坐标异常: {ln}")
                    continue
                class_imgs[s][cls_id].add(img_path.name)
                class_boxes[s][cls_id] += 1
                boxes_in_img.append((cls_id, xc, yc, w, h))
                if cls_id in (6, 9):
                    has_6_or_9 = True

            if s == "train" and (len(boxes_in_img) >= 2 or has_6_or_9):
                showcase_candidates.append((img_path, boxes_in_img))

        split_empty_counts[s] = empty_cnt
    print("=" * 60)
    if errors:
        print(f"发现 {len(errors)} 处标签异常：")
        for e in errors[:20]:
            print("  -", e)
    else:
        print("所有标签格式、类别范围(0~9)与归一化坐标全部合法！")

    for s in splits:
        print(f"  {s:5s}: 总图片 {split_img_counts[s]} 张（无目标背景图 {split_empty_counts[s]} 张）")
    print("=" * 60)
    print("\n| 数字类别 | Train 图片数/框数 | Val 图片数/框数 | Test 图片数/框数 | 总图片数 | 总标注框数 |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in range(10):
        tr_i, tr_b = len(class_imgs["train"][c]), class_boxes["train"][c]
        va_i, va_b = len(class_imgs["val"][c]), class_boxes["val"][c]
        te_i, te_b = len(class_imgs["test"][c]), class_boxes["test"][c]
        tot_i = tr_i + va_i + te_i
        tot_b = tr_b + va_b + te_b
        print(f"| {c} | {tr_i} / {tr_b} | {va_i} / {va_b} | {te_i} / {te_b} | {tot_i} | {tot_b} |")
    if showcase_candidates:
        random.seed(42)
        chosen = random.sample(showcase_candidates, min(6, len(showcase_candidates)))
        tiles = []
        for img_path, boxes in chosen:
            img = imread_safe(img_path)
            H, W = img.shape[:2]
            for cls_id, xc, yc, bw, bh in boxes:
                x1 = int((xc - bw / 2) * W)
                y1 = int((yc - bh / 2) * H)
                x2 = int((xc + bw / 2) * W)
                y2 = int((yc + bh / 2) * H)
                color = COLORS[cls_id]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.putText(img, f"GT: {cls_id}", (x1, max(28, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
            cv2.putText(img, img_path.name, (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (640, 360)))
        while len(tiles) < 6:
            tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
        row1 = np.hstack(tiles[:3])
        row2 = np.hstack(tiles[3:6])
        grid = np.vstack([row1, row2])
        out_fig = FIG_DIR / "label_examples.jpg"
        imwrite_safe(out_fig, grid)
        print(f"\n已保存标注示例图 -> {out_fig}")


if __name__ == "__main__":
    check_and_summarize()
