# Dataset Guide

## Goal

Build a clean hard-hat detection dataset for a portfolio-quality object detection model.

## Recommended label strategy

Start with one class:

- `hard_hat`

You can add more later:

- `person`
- `no_hard_hat`
- `safety_vest`

Starting with one class reduces label noise and makes debugging easier.

## Recommended data sources

Combine several sources instead of relying on one small dataset:

1. Roboflow Universe PPE or hard-hat datasets
2. Mendeley PPE datasets with YOLO labels
3. Hugging Face PPE datasets
4. Your own site images if you can collect them legally

See [dataset-sources.md](dataset-sources.md) for the current source links.

## Dataset quality checklist

- include multiple camera angles
- include close and far subjects
- include partial occlusion
- include day, overcast, indoor, and low-light images
- avoid mixing inconsistent label names across datasets

## Folder format

Use standard YOLO layout:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each image should have a matching `.txt` label file.

## Annotation tools

- CVAT
- Label Studio
- Roboflow Annotate

## First milestone

Aim for:

- 500 to 1,500 labeled images
- one class: `hard_hat`
- train, validate, and test split

That is enough to produce a credible first portfolio result.

## Normalization workflow

If you collect multiple public YOLO datasets:

1. download them into separate folders outside the repo or under `data/raw/`
2. confirm which class names map to hard hats
3. run `hard-hat-prepare` to standardize those labels into one class
4. point `configs/hard_hat_data.yaml` at the prepared output

The prep command preserves split structure where possible and rewrites all matched hard-hat classes to YOLO class `0`.
