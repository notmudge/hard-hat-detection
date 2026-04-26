from __future__ import annotations

import argparse
from pathlib import Path

from hard_hat_detection.utils import configure_runtime_environment, ensure_path_exists

configure_runtime_environment()

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hard-hat detection on images or video.")
    parser.add_argument("--model", required=True, help="Path to trained model weights.")
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an image, directory, video, or camera index.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument(
        "--project",
        default="runs/predict",
        help="Directory where prediction outputs will be saved.",
    )
    parser.add_argument("--name", default="hard-hat-predict", help="Prediction run name.")
    parser.add_argument("--save", action="store_true", help="Save annotated outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = ensure_path_exists(args.model, "Model")
    project_dir = Path(args.project).expanduser().resolve()

    source: str | int
    if args.source.isdigit():
        source = int(args.source)
    else:
        source = str(ensure_path_exists(args.source, "Source"))

    model = YOLO(str(model_path))
    results = model.predict(
        source=source,
        conf=args.conf,
        project=str(project_dir),
        name=args.name,
        save=args.save,
        exist_ok=True,
    )

    print(f"Prediction complete. Frames processed: {len(results)}")
    if args.save:
        print(f"Saved outputs under {(project_dir / args.name).resolve()}")


if __name__ == "__main__":
    main()
