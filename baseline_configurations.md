# Training configurations for the MmPond benchmark

We trained all ten methods on the same MmPond splits using three random seeds (42, 2026, and 2027). For each run, we selected the checkpoint with the highest validation score under the criterion shown below and evaluated it on the held-out test subset.

## Pretraining, training budgets, and checkpoint selection

| Method | Pretraining source | Optimizer | Batch size | Training budget | Selection criterion |
|:---|:---|:---|---:|---:|:---|
| DINO | COCO | AdamW | 16 | 50 epochs<sup>∗</sup> | AP |
| YOLOv8m | COCO | SGD | 16 | 100 epochs | 0.1 × AP<sub>50</sub> + 0.9 × AP |
| RT-DETR | ImageNet (SSLD) | AdamW | 16 | 72 epochs | AP |
| S²FCNet | ImageNet | SGD | 2 | 50 epochs<sup>∗</sup> | AP<sup>∗</sup> |
| CaSaFormer | From scratch | AdamW | 16 | 160,000 iterations<sup>∗</sup> | IoU<sub>fg</sub><sup>∗</sup> |
| SegNeXt | ImageNet | AdamW | 32 | 160,000 iterations | IoU<sub>fg</sub><sup>∗</sup> |
| RS³Mamba | SWSL + ImageNet | SGD | 10 | 50 epochs | mIoU |
| MaskDINO | COCO | AdamW | 16 | 50 epochs | ((AP + IoU<sub>fg</sub>) / 2)<sup>∗</sup> |
| A-YOLOM | From scratch | SGD | 12 | 300 epochs | 0.1 × AP<sub>50</sub> + 0.9 × AP + IoU<sub>fg</sub> + mIoU |
| **UOPL (Ours)** | COCO | AdamW | 16 | 20,000 iterations | (AP + IoU<sub>fg</sub>) / 2 |

<sup>∗</sup> marks a training budget or selection criterion adapted for the MmPond benchmark.

## Validation metrics

- **AP** is detection average precision averaged over IoU thresholds from 0.50 to 0.95 in steps of 0.05.
- **AP<sub>50</sub>** is detection average precision at an IoU threshold of 0.50.
- **IoU<sub>fg</sub>** is the intersection over union for the pond class.
- **mIoU** is the mean intersection over union across classes.
