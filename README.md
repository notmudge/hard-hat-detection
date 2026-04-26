# Hard Hat Detection for Construction Safety

Portfolio-ready computer vision project for detecting hard hats in construction images.

![Project pipeline](https://github.com/notmudge/hard-hat-detection/blob/main/assets/diagrams/project-pipeline.svg)

## Project overview

This project trains an object detection model to identify people wearing hard hats on construction sites. It is designed as a practical portfolio piece with:

- a reproducible training pipeline
- a dataset preparation workflow for combining public PPE datasets
- a command-line prediction workflow
- a simple Streamlit demo for image upload and visualization
- documentation on how to source and prepare training data

The first version uses `Ultralytics YOLO` so the focus stays on data quality, evaluation, and deployment instead of low-level model code.

## Problem statement

Construction sites are high-risk environments, and hard-hat compliance is a straightforward safety use case for computer vision. This project aims to detect:

- `hard_hat`
- optionally `person`
- optionally `no_hard_hat` if your dataset supports it

For a first portfolio version, start with a single class:

- `hard_hat`

That keeps labeling simpler and makes the first model easier to train and explain.

## Repo structure

```text
.
├── app/
│   └── streamlit_app.py
├── assets/
│   └── diagrams/
│       └── project-pipeline.svg
├── configs/
│   └── hard_hat_data.example.yaml
├── data/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── docs/
│   ├── dataset-guide.md
│   └── dataset-sources.md
├── models/
├── reports/
│   └── results-template.md
├── runs/
├── src/
│   └── hard_hat_detection/
│       ├── __init__.py
│       ├── evaluate.py
│       ├── prepare_dataset.py
│       ├── predict.py
│       ├── train.py
│       └── utils.py
└── pyproject.toml
```

## Recommended dataset approach

Use a mix of:

1. public hard-hat or PPE datasets
2. a smaller set of images collected from the target environment
3. consistent YOLO-format labels

Start with the sources in [docs/dataset-sources.md](docs/dataset-sources.md), then follow the prep notes in [docs/dataset-guide.md](docs/dataset-guide.md).

## Expected dataset format

This project expects a YOLO dataset with a YAML file similar to:

```yaml
path: /absolute/path/to/dataset
train: train/images
val: valid/images
test: test/images

names:
  0: hard_hat
```

A sample is included at [configs/hard_hat_data.example.yaml](configs/hard_hat_data.example.yaml).

## Quick start

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

### 2. Prepare your dataset

You can either download a public PPE dataset or point the project at a dataset you already have.

Example download:

```bash
hard-hat-download
```

By default this downloads the public Hugging Face PPE dataset zip into `data/raw/` and extracts it.

Then copy the example config and point it to your YOLO dataset:

```bash
cp configs/hard_hat_data.example.yaml configs/hard_hat_data.yaml
```

Then edit `configs/hard_hat_data.yaml`.

If you want to merge several public YOLO datasets into one `hard_hat` dataset, use:

```bash
hard-hat-prepare \
  --source data/raw/PPE_Detection \
  --source /path/to/dataset_two \
  --output data/processed/hard_hat_yolo
```

This keeps only the hard-hat boxes, standardizes them to class `0`, and builds one combined YOLO dataset.

### 3. Train the model

```bash
hard-hat-train \
  --data configs/hard_hat_data.yaml \
  --model yolo11n.pt \
  --epochs 50 \
  --imgsz 640
```

Training outputs will be saved under `runs/`.

### 4. Evaluate the trained model

```bash
hard-hat-eval \
  --model runs/detect/hard-hat-exp/weights/best.pt \
  --data configs/hard_hat_data.yaml
```

### 5. Run inference on one image

```bash
hard-hat-predict \
  --model runs/detect/hard-hat-exp/weights/best.pt \
  --source path/to/image.jpg \
  --save
```

### 6. Launch the demo app

```bash
streamlit run app/streamlit_app.py
```

## Data sources

Shortlist of useful sources for hard-hat work:

- [Roboflow Universe construction/PPE datasets](https://roboflow.com/universe)
- [Mendeley PPE dataset](https://data.mendeley.com/datasets/8vf7z6v5sb/1)
- [Mendeley PPE YOLO dataset](https://data.mendeley.com/datasets/zkzghjvpn2/6)
- [Hugging Face PPE Detection dataset](https://huggingface.co/datasets/51ddhesh/PPE_Detection)
- [Open Images overview](https://storage.googleapis.com/openimages/web/factsfigures.html)

See [docs/dataset-sources.md](docs/dataset-sources.md) for notes on how to use them.

## Results

First baseline run summary:

- dataset: public Hugging Face PPE dataset, normalized to one class `hard_hat`
- images: `1246` total
- split: `793` train / `169` validation / `284` test
- hard-hat boxes: `2703`
- model: `yolo11n`
- image size: `416`
- batch size: `8`
- device: `CPU`

Current baseline metrics from the first usable checkpoint:

| Split | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Validation | 0.667 | 0.514 | 0.569 | 0.283 |
| Test | 0.707 | 0.551 | 0.621 | 0.338 |

Test-set inference speed for the baseline checkpoint was about `70.5 ms/image` on CPU.

A reusable template for future experiments is included at [reports/results-template.md](reports/results-template.md).

Recommended metrics to report:

- `precision`
- `recall`
- `mAP50`
- `mAP50-95`
- inference speed per image

Recommended visuals to add after training:

- 2 to 4 validation predictions with bounding boxes
- 1 failure case with a short explanation
- 1 screenshot of the Streamlit demo

## Demo

The app is in [app/streamlit_app.py](app/streamlit_app.py). After training your first model, save the best checkpoint to `models/best.pt` or point the app to the run checkpoint directly.

## Portfolio talking points

This repo is structured so you can discuss:

- dataset sourcing and label normalization
- transfer learning for object detection
- evaluation with precision, recall, and mAP
- dataset merging and label normalization across multiple public sources
- failure cases such as occlusion, distance, and low lighting
- lightweight deployment with a simple demo app

## License

This repository is licensed under `MIT`. See [LICENSE](LICENSE).
