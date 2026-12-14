# AI375 Assignment 2: Small Object Detection with YOLOv8

This experiment compares COCO-pretrained YOLOv8n with the same architecture fine-tuned on VisDrone. Both were evaluated on the same 120 held-out images across six shared classes.

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| mAP@50 | 3.58% | 5.76% |
| mAP@50–95 | 1.96% | 2.88% |
| Recall at 0.25 confidence | 4.49% | 11.18% |
| Precision at 0.25 confidence | 64.75% | 56.08% |

Fine-tuning increased recall and AP, at the cost of lower precision and slower measured cloud CPU inference. The test set is a reproducible subset, not an official full VisDrone benchmark. See [README.txt](README.txt) for installation, dataset preparation, training, and evaluation commands.
