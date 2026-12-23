import argparse
from pathlib import Path
from ultralytics import YOLO

GATE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = GATE_ROOT.parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", type=str, default="gates_yolo11n_640")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data_yaml = GATE_ROOT / "data.yaml"
    runs_dir = GATE_ROOT / "runs" / "detect"

    candidate_w = REPO_ROOT / args.model
    model_arg = str(candidate_w) if candidate_w.exists() else args.model

    model = YOLO(model_arg)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        cache="ram",
        patience=25,
        cos_lr=True,
        close_mosaic=15,
        erasing=0.0,
        fliplr=0.5,
        flipud=0.0,
        degrees=5.0,
        hsv_v=0.45,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
    )
