# AI375 Assignment 2: Small Object Detection with YOLOv8

This experiment compares a COCO-pretrained YOLOv8n with the same architecture fine-tuned on VisDrone. Both models were evaluated on the same 120 held-out images across six shared classes.

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| mAP@50 | 3.58% | 5.76% |
| mAP@50–95 | 1.96% | 2.88% |
| Recall at 0.25 confidence | 4.49% | 11.18% |
| Precision at 0.25 confidence | 64.75% | 56.08% |

Fine-tuning increased recall and AP, but reduced precision and increased measured cloud CPU latency. This is a reproducible subset, not an official full VisDrone benchmark.

- [Setup and reproduction commands](README.txt)
- [Trained model weights](best.pt)
- [Measured results](outputs/metrics.json) and [comparison chart](outputs/comparison.png)
- [Training configuration](outputs/train/args.yaml), [per-epoch values](outputs/train/results.csv), and [curves](outputs/train/results.png)

No raw dataset is committed. The report, five matched detection panels, and 18-second demonstration are provided separately in the submission package.
