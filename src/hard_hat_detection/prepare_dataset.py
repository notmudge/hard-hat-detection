from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from hard_hat_detection.utils import ensure_parent_dir, ensure_path_exists

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_HARD_HAT_ALIASES = {
    "helmet",
    "hardhat",
    "hard-hat",
    "hard_hat",
    "head protection",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge YOLO datasets and normalize all hard-hat classes into class 0."
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Path to a YOLO dataset root. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/hard_hat_yolo",
        help="Directory for the normalized output dataset.",
    )
    parser.add_argument(
        "--class-alias",
        action="append",
        default=[],
        help="Extra class name to treat as hard_hat. Repeat as needed.",
    )
    parser.add_argument(
        "--keep-negatives",
        action="store_true",
        help="Keep images even when no hard-hat labels remain after filtering.",
    )
    return parser.parse_args()


def load_dataset_yaml(dataset_root: Path) -> dict:
    yaml_paths = [dataset_root / "data.yaml", dataset_root / "dataset.yaml"]
    for path in yaml_paths:
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                return yaml.safe_load(handle)
    raise FileNotFoundError(f"No dataset YAML found in {dataset_root}")


def normalize_names(names: list[str] | dict[int, str] | dict[str, str]) -> dict[int, str]:
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    normalized: dict[int, str] = {}
    for key, value in names.items():
        normalized[int(key)] = value
    return normalized


def resolve_split_dir(dataset_root: Path, split_value: str) -> Path:
    split_path = Path(split_value)
    if split_path.is_absolute():
        return split_path
    direct_path = (dataset_root / split_path).resolve()
    if direct_path.exists():
        return direct_path

    normalized_parts = [part for part in split_path.parts if part != ".."]
    fallback_path = (dataset_root / Path(*normalized_parts)).resolve()
    return fallback_path


def find_image_for_label(label_path: Path, images_dir: Path) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{label_path.stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def write_filtered_label(
    label_path: Path,
    output_label_path: Path,
    valid_class_ids: set[int],
) -> int:
    kept_lines: list[str] = []
    with label_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            class_id = int(parts[0])
            if class_id in valid_class_ids:
                kept_lines.append("0 " + " ".join(parts[1:]))

    ensure_parent_dir(output_label_path)
    output_label_path.write_text("\n".join(kept_lines), encoding="utf-8")
    return len(kept_lines)


def prepare_split(
    dataset_root: Path,
    output_root: Path,
    split_name: str,
    split_value: str,
    valid_class_ids: set[int],
    keep_negatives: bool,
    source_index: int,
) -> tuple[int, int]:
    images_dir = resolve_split_dir(dataset_root, split_value)
    labels_dir = images_dir.parent / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        return 0, 0

    copied_images = 0
    copied_boxes = 0

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = find_image_for_label(label_path, images_dir)
        if image_path is None:
            continue

        destination_stem = f"src{source_index}_{label_path.stem}"
        output_image_path = output_root / split_name / "images" / f"{destination_stem}{image_path.suffix.lower()}"
        output_label_path = output_root / split_name / "labels" / f"{destination_stem}.txt"

        kept_boxes = write_filtered_label(label_path, output_label_path, valid_class_ids)
        if kept_boxes == 0 and not keep_negatives:
            output_label_path.unlink(missing_ok=True)
            continue

        ensure_parent_dir(output_image_path)
        shutil.copy2(image_path, output_image_path)
        copied_images += 1
        copied_boxes += kept_boxes

    return copied_images, copied_boxes


def build_output_yaml(output_root: Path) -> None:
    yaml_path = output_root / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output_root.resolve()}",
                "train: train/images",
                "val: valid/images",
                "test: test/images",
                "",
                "names:",
                "  0: hard_hat",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output).expanduser().resolve()
    alias_set = {alias.strip().lower() for alias in DEFAULT_HARD_HAT_ALIASES}
    alias_set.update(alias.strip().lower() for alias in args.class_alias if alias.strip())

    total_images = 0
    total_boxes = 0

    for source_index, source in enumerate(args.source, start=1):
        dataset_root = ensure_path_exists(source, "Source dataset")
        dataset_yaml = load_dataset_yaml(dataset_root)
        names = normalize_names(dataset_yaml["names"])
        valid_class_ids = {
            class_id for class_id, name in names.items() if name.strip().lower() in alias_set
        }

        if not valid_class_ids:
            print(f"Skipping {dataset_root}: no hard-hat class found in names={names}")
            continue

        split_mapping = {
            "train": dataset_yaml.get("train", "train/images"),
            "valid": dataset_yaml.get("val", dataset_yaml.get("valid", "valid/images")),
            "test": dataset_yaml.get("test", "test/images"),
        }

        for split_name, split_value in split_mapping.items():
            images, boxes = prepare_split(
                dataset_root=dataset_root,
                output_root=output_root,
                split_name=split_name,
                split_value=split_value,
                valid_class_ids=valid_class_ids,
                keep_negatives=args.keep_negatives,
                source_index=source_index,
            )
            total_images += images
            total_boxes += boxes

    build_output_yaml(output_root)
    print(f"Prepared dataset at {output_root}")
    print(f"Images copied: {total_images}")
    print(f"Hard-hat boxes kept: {total_boxes}")


if __name__ == "__main__":
    main()
