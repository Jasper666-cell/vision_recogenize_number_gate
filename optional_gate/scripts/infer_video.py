import argparse
import math
from pathlib import Path
import cv2
from ultralytics import YOLO

GATE_ROOT = Path(__file__).resolve().parent.parent

GATE_WIDTH_M = 1.50
GATE_HEIGHT_M = 1.20
IMG_W = 1280
IMG_H = 720
CX = 640.0
CY = 360.0
HFOV_DEG = 80.0
FX = (IMG_W / 2.0) / math.tan(math.radians(HFOV_DEG / 2.0))
FY = FX


def estimate_depth_and_angle(box, W: int, H: int) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    w_px = max(1.0, float(x2 - x1))
    h_px = max(1.0, float(y2 - y1))
    u = 0.5 * float(x1 + x2)

    vert_clipped = (y1 <= 5) or (y2 >= H - 5)
    horiz_clipped = (x1 <= 5) or (x2 >= W - 5)

    if vert_clipped and not horiz_clipped:
        z_m = FX * GATE_WIDTH_M / w_px
    elif not vert_clipped and not horiz_clipped and (0.95 <= (w_px / h_px) <= 1.45):
        z_w = FX * GATE_WIDTH_M / w_px
        z_h = FY * GATE_HEIGHT_M / h_px
        z_m = 0.5 * (z_w + z_h)
    else:
        z_m = FY * GATE_HEIGHT_M / h_px

    theta_deg = math.degrees(math.atan((u - CX) / FX))
    return z_m, theta_deg


def draw_frame_overlay(frame, boxes, clip_tag: str, frame_idx: int):
    H, W = frame.shape[:2]
    cv2.line(frame, (int(CX), 16), (int(CX), 44), (180, 220, 220), 1, cv2.LINE_AA)

    items = []
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        order = sorted(range(len(xyxy)), key=lambda i: float(xyxy[i][0]))

        for i in order:
            x1, y1, x2, y2 = xyxy[i]
            cf = float(confs[i])
            if (x2 - x1) < 24 or (y2 - y1) < 20:
                continue
            z_m, theta_deg = estimate_depth_and_angle((x1, y1, x2, y2), W, H)

            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
            uc, vc = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))

            color = (40, 230, 120)
            cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), color, 3)
            cv2.drawMarker(frame, (uc, vc), (0, 220, 255), cv2.MARKER_CROSS, 16, 2)

            line1 = f"Gate {cf:.2f}"
            line2 = f"Z:{z_m:.2f}m  theta:{theta_deg:+.1f}deg"

            (w1, h1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            (w2, h2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            bw = max(w1, w2) + 14
            bh = h1 + h2 + 18

            bx1 = max(4, min(W - bw - 4, x1i))
            by1 = y1i - bh - 4 if y1i - bh - 4 >= 56 else min(H - bh - 4, y2i + 4)

            cv2.rectangle(frame, (bx1, by1), (bx1 + bw, by1 + bh), (18, 28, 32), -1)
            cv2.rectangle(frame, (bx1, by1), (bx1 + bw, by1 + bh), color, 2)
            cv2.putText(frame, line1, (bx1 + 7, by1 + h1 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 150), 2, cv2.LINE_AA)
            cv2.putText(frame, line2, (bx1 + 7, by1 + h1 + h2 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2, cv2.LINE_AA)

            items.append((cf, z_m, theta_deg))

    hud = f"{clip_tag} | Frame:{frame_idx:04d} | Gates:{len(items)} | fx=fy={FX:.1f}px cx=640"
    cv2.rectangle(frame, (12, 12), (720, 50), (18, 24, 28), -1)
    cv2.putText(frame, hud, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 2, cv2.LINE_AA)
    return frame, items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(GATE_ROOT / "weights/best.pt"))
    parser.add_argument("--source_dir", type=str, default=str(GATE_ROOT / "raw_videos/test"))
    parser.add_argument("--out_dir", type=str, default=str(GATE_ROOT / "results/videos"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    src_dir = Path(args.source_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(src_dir.glob("*.webm"))
    if not videos:
        print(f"No .webm videos in {src_dir}")
        return

    model = YOLO(args.weights)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    merged_path = out_dir / "gate_test_complete.mp4"
    merged_writer = None

    total_frames = 0
    detected_frames = 0
    min_z, max_z = 999.0, 0.0
    min_th, max_th = 999.0, -999.0

    for idx, vp in enumerate(videos, 1):
        cap = cv2.VideoCapture(str(vp))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        if merged_writer is None:
            merged_writer = cv2.VideoWriter(str(merged_path), fourcc, 30.0, (W, H))

        single_out = out_dir / f"gate_infer_test_{idx:02d}.mp4"
        single_writer = cv2.VideoWriter(str(single_out), fourcc, 30.0, (W, H))

        f_idx = 0
        tag = f"GateTest-{idx:02d}"
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.5, device=0, verbose=False)[0]
            vis, items = draw_frame_overlay(frame, res.boxes, tag, f_idx)
            single_writer.write(vis)
            merged_writer.write(vis)

            if items:
                detected_frames += 1
                for _, z_m, th in items:
                    min_z = min(min_z, z_m)
                    max_z = max(max_z, z_m)
                    min_th = min(min_th, th)
                    max_th = max(max_th, th)

            f_idx += 1
            total_frames += 1

        cap.release()
        single_writer.release()
        print(f"done: {vp.name} ({f_idx} frames) -> {single_out.name}")

    if merged_writer is not None:
        merged_writer.release()

    print(f"merged_video={merged_path} total_frames={total_frames} detected_frames={detected_frames}")
    print(f"Z_range=[{min_z:.2f}m, {max_z:.2f}m] theta_range=[{min_th:+.1f}deg, {max_th:+.1f}deg]")


if __name__ == "__main__":
    main()
