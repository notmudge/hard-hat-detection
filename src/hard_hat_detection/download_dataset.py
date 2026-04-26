from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen


DEFAULT_URL = (
    "https://huggingface.co/datasets/51ddhesh/PPE_Detection/resolve/main/PPE.zip?download=true"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a public PPE dataset zip for the hard-hat project."
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Dataset zip URL.")
    parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Directory where the zip and extracted files will be stored.",
    )
    parser.add_argument(
        "--filename",
        default="ppe_detection_hf.zip",
        help="Filename for the downloaded archive.",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Download the archive without extracting it.",
    )
    return parser.parse_args()


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url) as response, destination.open("wb") as output_file:
        shutil.copyfileobj(response, output_file)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    zip_path = output_dir / args.filename

    print(f"Downloading dataset to {zip_path}")
    download_file(args.url, zip_path)
    print("Download complete.")

    if args.skip_extract:
        return

    extract_dir = output_dir / "PPE_Detection"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extract_dir)
    print(f"Extracted dataset to {extract_dir}")


if __name__ == "__main__":
    main()
