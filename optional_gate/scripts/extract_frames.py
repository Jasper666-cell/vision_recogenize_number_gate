from pathlib import Path
import cv2
import numpy as np

FRAME_STRIDE = 12
DIFF_THRESHOLD = 2.5
JPG_QUALITY = 95


def preprocess_for_diff(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (160, 90))
    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    return blurred.astype(np.float32)


def save_jpg_safe(out_path: Path, frame: np.ndarray, quality: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(str(out_path))


def process_split(split: str, video_root: Path, image_root: Path) -> tuple[int, int]:
    in_dir = video_root / split
    out_dir = image_root / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_img in out_dir.glob("*.jpg"):
        old_img.unlink()

    saved_total = 0
    skipped_total = 0

    for video_path in sorted(in_dir.glob("*.webm")):
        cap = cv2.VideoCapture(str(video_path))
        prefix = video_path.stem
        prev_feat = None
        frame_idx = 0
        saved_this_video = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % FRAME_STRIDE == 0:
                curr_feat = preprocess_for_diff(frame)
                if prev_feat is not None:
                    diff = float(np.mean(np.abs(curr_feat - prev_feat)))
                    if diff < DIFF_THRESHOLD:
                        skipped_total += 1
                        frame_idx += 1
                        continue

                out_name = f"{prefix}_f{frame_idx:04d}.jpg"
                save_jpg_safe(out_dir / out_name, frame, JPG_QUALITY)
                prev_feat = curr_feat
                saved_this_video += 1
                saved_total += 1

            frame_idx += 1

        cap.release()
        print(f"  [{split}] {video_path.name} -> {saved_this_video}")

    return saved_total, skipped_total


if __name__ == "__main__":
    gate_root = Path(__file__).resolve().parent.parent
    video_root = gate_root / "raw_videos"
    image_root = gate_root / "datasets" / "gates" / "images"

    grand_saved = 0
    for split in ["train", "val", "test"]:
        saved, skipped = process_split(split, video_root, image_root)
        grand_saved += saved
        print(f"{split}: saved={saved}, skipped={skipped}")

    print(f"total_images={grand_saved}")
