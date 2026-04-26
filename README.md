# Hard Hat Detection for Construction Safety

Portfolio-ready computer vision project for detecting hard hats in construction images.

## Project overview

This project trains an object detection model to identify people wearing hard hats on construction sites. It is designed as a practical portfolio piece with:

- a reproducible training pipeline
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
├── configs/
│   └── hard_hat_data.example.yaml
├── data/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── docs/
│   └── dataset-guide.md
├── models/
├── runs/
├── src/
│   └── hard_hat_detection/
│       ├── __init__.py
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

Start with the sources in [docs/dataset-guide.md](docs/dataset-guide.md), then merge and normalize labels into one dataset.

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

Copy the example config and point it to your YOLO dataset:

```bash
cp configs/hard_hat_data.example.yaml configs/hard_hat_data.yaml
```

Then edit `configs/hard_hat_data.yaml`.

### 3. Train the model

```bash
hard-hat-train \
  --data configs/hard_hat_data.yaml \
  --model yolo11n.pt \
  --epochs 50 \
  --imgsz 640
```

Training outputs will be saved under `runs/`.

### 4. Run inference on one image

```bash
hard-hat-predict \
  --model runs/detect/hard-hat-exp/weights/best.pt \
  --source path/to/image.jpg \
  --save
```

### 5. Launch the demo app

```bash
streamlit run app/streamlit_app.py
```

## Portfolio talking points

This repo is structured so you can discuss:

- dataset sourcing and label normalization
- transfer learning for object detection
- evaluation with precision, recall, and mAP
- failure cases such as occlusion, distance, and low lighting
- lightweight deployment with a simple demo app

## Suggested next steps

- add `person` and `no_hard_hat` classes
- compare `yolo11n` vs `yolo11s`
- add experiment tracking metrics to the README
- deploy the demo to Streamlit Community Cloud or Hugging Face Spaces
- add example predictions as screenshots or GIFs once the model is trained

## License

Add a license before publishing publicly. `MIT` is usually the simplest choice for a portfolio repo.
