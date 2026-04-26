from __future__ import annotations

import argparse

from hard_hat_detection.utils import configure_runtime_environment, ensure_path_exists

configure_runtime_environment()

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained hard-hat detection model.")
    parser.add_argument("--model", required=True, help="Path to trained model weights.")
    parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--split", default="val", help="Dataset split to evaluate, usually val or test.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = ensure_path_exists(args.model, "Model")
    data_path = ensure_path_exists(args.data, "Dataset config")

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_path), imgsz=args.imgsz, split=args.split, batch=args.batch)

    box = metrics.box
    print("Evaluation complete.")
    print(f"precision: {box.mp:.4f}")
    print(f"recall: {box.mr:.4f}")
    print(f"mAP50: {box.map50:.4f}")
    print(f"mAP50-95: {box.map:.4f}")


if __name__ == "__main__":
    main()
