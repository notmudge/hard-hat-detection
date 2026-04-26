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
2. Hugging Face PPE datasets
3. Open Images for extra `person` images if you later add more classes
4. Your own site images if you can collect them legally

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
