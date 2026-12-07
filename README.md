# Egg segmentation and tracking

Implementation of the Nosh CV intern task. The pipeline uses SAM3 text-prompt annotation, classical image processing, YOLO26n segmentation fine-tuning, FP16 export, held-out evaluation, and video tracking.

## Results

| Experiment | Data | Resolution | Result |
| --- | ---: | ---: | ---: |
| SAM3 annotation | 110 images | 640 px | Separate egg instances preserved |
| Classical segmentation vs SAM3 | 110 images | 640 px | Mean IoU: **0.3153** |
| YOLO26n fine-tuning | 88 dev / 22 eval | 640 px | Mask mAP50: **0.939**, mask mAP50-95: **0.935** |
| Final video tracking | 60 s, 24 FPS source | 854×480 | 1,440 frames processed |

Training curve:

![YOLO26n training curves](artifacts/report/training_curves.png)

## Tracking output samples

These are distinct mid-video frames from the final native-FPS tracking output.

| 00:25 | 00:30 | 00:35 |
| --- | --- | --- |
| ![Tracking frame at 00:25](artifacts/report/tracking_01.jpg) | ![Tracking frame at 00:30](artifacts/report/tracking_02.jpg) | ![Tracking frame at 00:35](artifacts/report/tracking_03.jpg) |

Full output: [Google Drive video folder](https://drive.google.com/drive/folders/11YepJxjXcjuLsn58WW-g9V1QNFql7jRJ?usp=sharing)

Qualitative segmentation analysis: [QUALITATIVE_EVALUATION.md](docs/QUALITATIVE_EVALUATION.md)

## Repository layout

```text
dataset/                         Supplied Roboflow dataset
models/                          Final YOLO weights and FP16 ONNX export
scripts/                         Reproducible pipeline commands
artifacts/split/                 Leakage-safe split manifest and images
artifacts/sam3/                  SAM3 masks and per-instance YOLO labels
artifacts/yolo_sam3/             YOLO-ready train/validation dataset
artifacts/training/              Training CSV, arguments, and chart
artifacts/video/                 Final tracking video
docs/                            Assignment PDF and final report
```

## Methodology and provenance

The dataset was split by source group before annotation-derived labels were used for training. SAM3 supplied text-prompted instance masks with the prompt `egg`; touching and multi-egg images retain separate instances. YOLO26n was fine-tuned on the development partition and evaluated only on the held-out evaluation partition.

All model inference and training used 640-pixel inputs with CUDA acceleration. The included scripts preserve the implementation record for annotation, preparation, training, export, evaluation, and tracking.

No commits were created during the work.

## Final files

- `models/yolo26n_egg_sam3_best.pt` — final fine-tuned checkpoint
- `models/yolo26n_egg_sam3_fp16.onnx` — FP16 deployment export
- `artifacts/video/egg_tracking_sam3_original_fps.mp4` — original-FPS tracking output
- `docs/Report.pdf` — technical report
