from __future__ import annotations

import argparse
from pathlib import Path

from hard_hat_detection.utils import configure_runtime_environment, ensure_path_exists

configure_runtime_environment()

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a hard-hat detection model.")
    parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML.")
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Base model or checkpoint to train from.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument(
        "--project",
        default="runs/detect",
        help="Directory where training runs will be saved.",
    )
    parser.add_argument("--name", default="hard-hat-exp", help="Experiment name.")
    parser.add_argument("--device", default=None, help="Device override, for example cpu or 0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = ensure_path_exists(args.data, "Dataset config")
    project_dir = Path(args.project).expanduser().resolve()

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(project_dir),
        name=args.name,
        device=args.device,
        exist_ok=True,
    )

    print(f"Training finished. Results saved under {project_dir / args.name}")


if __name__ == "__main__":
    main()
