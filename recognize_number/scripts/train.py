import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", type=str, default="digits_yolo11s_960")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data_yaml = PROJECT_ROOT / "data.yaml"
    runs_dir = PROJECT_ROOT / "runs" / "detect"

    model_path = PROJECT_ROOT / args.model
    model = YOLO(str(model_path if model_path.exists() else args.model))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        cache="ram",
        patience=35,
        cos_lr=True,
        close_mosaic=20,
        erasing=0.0,
        fliplr=0.0,
        flipud=0.0,
        degrees=15.0,
        hsv_v=0.5,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
    )
