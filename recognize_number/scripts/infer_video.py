import argparse
from collections import Counter
from pathlib import Path
import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

COLORS = [
    (255, 128, 0), (0, 200, 255), (0, 220, 100), (255, 80, 180), (80, 120, 255),
    (200, 200, 0), (0, 140, 255), (180, 80, 255), (60, 230, 180), (80, 80, 255),
]


def is_edge_truncated(box, W: int, H: int) -> bool:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if (y1 <= 4 or y2 >= H - 4) and bh < 0.62 * bw:
        return True
    if (x1 <= 4 or x2 >= W - 4) and bw < 0.62 * bh:
        return True
    return False


def draw_detections(frame, boxes, clip_tag: str, frame_idx: int):
    H, W = frame.shape[:2]
    detected_classes = []

    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), cf, cl in zip(xyxy, confs, clss):
            if is_edge_truncated((x1, y1, x2, y2), W, H):
                continue
            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
            color = COLORS[int(cl) % 10]
            label = f"{int(cl)}  {cf:.2f}"

            cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), color, 3)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            ty1 = max(0, y1i - th - 12)
            cv2.rectangle(frame, (x1i, ty1), (x1i + tw + 12, ty1 + th + 12), color, -1)
            cv2.putText(frame, label, (x1i + 6, ty1 + th + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
            detected_classes.append(int(cl))

    hud = f"{clip_tag} | Frame: {frame_idx:04d} | Detections: {len(detected_classes)}"
    cv2.rectangle(frame, (12, 12), (560, 52), (20, 25, 30), -1)
    cv2.putText(frame, hud, (22, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    return frame, detected_classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "weights/best.pt"))
    parser.add_argument("--source_dir", type=str, default=str(PROJECT_ROOT / "raw_videos/test"))
    parser.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "results/videos"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    src_dir = Path(args.source_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(src_dir.glob("*.webm"))
    if not videos:
        print(f"未找到 .webm 视频: {src_dir}")
        return

    model = YOLO(args.weights)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    merged_path = out_dir / "digits_test_complete.mp4"
    merged_writer = None

    digit_frame_counts = Counter()
    multi_digit_frames = 0
    total_frames = 0

    for idx, vp in enumerate(videos, 1):
        cap = cv2.VideoCapture(str(vp))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        if merged_writer is None:
            merged_writer = cv2.VideoWriter(str(merged_path), fourcc, 30.0, (W, H))

        single_out = out_dir / f"infer_test_{idx:02d}.mp4"
        single_writer = cv2.VideoWriter(str(single_out), fourcc, 30.0, (W, H))

        f_idx = 0
        clip_tag = f"TestClip-{idx:02d}"
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.5, agnostic_nms=True, device=0, verbose=False)[0]
            vis, clss = draw_detections(frame, res.boxes, clip_tag, f_idx)

            single_writer.write(vis)
            merged_writer.write(vis)

            for c in set(clss):
                digit_frame_counts[c] += 1
            if len(clss) >= 2:
                multi_digit_frames += 1

            f_idx += 1
            total_frames += 1

        cap.release()
        single_writer.release()
        print(f"已完成: {vp.name} ({f_idx} 帧) -> {single_out.name}")

    if merged_writer is not None:
        merged_writer.release()

    print(f"完整视频: {merged_path} ({total_frames} 帧), 多数字同框: {multi_digit_frames} 帧")
    for c in range(10):
        print(f"  {c}: {digit_frame_counts[c]} 帧")


if __name__ == "__main__":
    main()
