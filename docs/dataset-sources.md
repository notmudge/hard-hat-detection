# Dataset Sources

These sources are useful for a first hard-hat detection project. The goal is not to commit the images into GitHub, but to download them locally, normalize the labels, train the model, and publish the code plus results.

## Recommended starting mix

Use:

1. one or two PPE datasets that already contain helmet or hard-hat labels
2. a small batch of your own images if you can collect them
3. one consistent output class: `hard_hat`

## Public sources

### Roboflow Universe

- Link: <https://roboflow.com/universe>
- Best for: quickly finding construction PPE datasets in YOLO format
- Use case: source one or two hard-hat datasets, then normalize labels
- Watchout: check the dataset license before using it

### Mendeley Data PPE dataset

- Link: <https://data.mendeley.com/datasets/8vf7z6v5sb/1>
- Best for: curated academic PPE data
- Notes: useful when you want a documented source for a portfolio project

### Mendeley Data YOLO PPE dataset

- Link: <https://data.mendeley.com/datasets/zkzghjvpn2/6>
- Best for: faster setup because it already uses YOLO annotations
- Notes: good candidate for your first training run

### Hugging Face PPE Detection

- Link: <https://huggingface.co/datasets/51ddhesh/PPE_Detection>
- Best for: easy ML-oriented access
- Notes: check the classes and keep only hard-hat labels if you want a single-class model

### Open Images

- Link: <https://storage.googleapis.com/openimages/web/factsfigures.html>
- Best for: scale, especially if you later expand into `person`, machinery, or site-object classes
- Notes: not the best first source for a hard-hat-only MVP, but useful later

## What to download first

For the first version of this repo:

1. one small YOLO-ready PPE dataset
2. one second dataset with different camera angles
3. 50 to 200 of your own images if available

That is enough to train a first model and generate portfolio screenshots.

## Suggested class aliases

Public datasets often use different names for the same idea. These should usually map to `hard_hat`:

- `helmet`
- `hardhat`
- `hard-hat`
- `hard_hat`
- `hat`
- `head protection`

Check each dataset manually before training. Some labels called `hat` are not PPE.

## Licensing

Before publishing:

- verify the license for each dataset
- do not commit downloaded images into the repo unless the license clearly allows redistribution
- keep the portfolio repo focused on code, configuration, metrics, and screenshots
