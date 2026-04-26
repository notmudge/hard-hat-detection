# Baseline Results

## Experiment summary

- Date: 2026-04-27
- Dataset: Hugging Face `51ddhesh/PPE_Detection`, normalized to one class `hard_hat`
- Images: 1246 total
- Split: 793 train / 169 validation / 284 test
- Hard-hat boxes: 2703
- Model: `yolo11n`
- Image size: 416
- Batch size: 8
- Device: CPU

## Metrics

| Split | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Validation | 0.6670 | 0.5143 | 0.5692 | 0.2829 |
| Test | 0.7068 | 0.5511 | 0.6214 | 0.3382 |

## Notes

- This baseline is intended as a first end-to-end sanity check, not a final model.
- The checkpoint was evaluated at 416px on CPU.
- A longer run on faster hardware should improve recall and overall mAP.
