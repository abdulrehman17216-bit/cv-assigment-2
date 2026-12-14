AI 375 | Assignment 2 | Small Object Detection with YOLOv8n

Reproduction
Python 3.12; PyTorch 2.7.1 CPU; torchvision 0.22.1; Ultralytics 8.3.200; OpenCV 5.1.0.95; pycocotools 2.0.11. Install CPU PyTorch and torchvision from the official CPU index or use the supported CUDA variants in a cloud environment, then install requirements.txt.
Use official VisDrone2019-DET train, val and test-dev ZIPs, unmodified. Save as raw/train.zip, raw/val.zip and raw/test-dev.zip. Obtain yolov8n.pt from Ultralytics' official release. Do not commit the dataset or source video to GitHub.
  python experiment.py prepare --seed 375
  python experiment.py train --epochs 6 --batch 8 --imgsz 512 --seed 375 --device cpu
  python experiment.py evaluate --imgsz 512 --device cpu
  python experiment.py demo --imgsz 512 --device cpu --source CAMERA_OR_STREAM --seconds 18
Use --source 0 for a consenting webcam, or a video stream URL you control. Do not point the demo at test images. Any video evidence must be an actual recorded model output, not manually added boxes.

Dataset and handling
320 train / 80 validation / 120 test-dev images, sampled independently from the original labeled splits using seed 375. SHA-256 image-content checks guard against exact duplication across splits. Original subset selection and coordinates are recoverable from data/manifest.json. Map VisDrone classes and the original COCO head into the common six categories: person (pedestrian + people in VisDrone), bicycle, car, motorcycle (motor), bus and truck. Non-common classes and unscored or invalid annotations are not targets. This is a six-class subset evaluation, not an official ten-class benchmark score. Original input boxes are clipped to image bounds and normalized for YOLO training. Test images are not used for model choice or for selecting confidence/NMS settings.

Evaluation
The original COCO-pretrained YOLOv8n is the baseline. Fine-tuning initializes from the same checkpoint and keeps the nano backbone and 512-pixel input. The number of output classes differs intentionally. Both models use the same 120 images, no test-time tuning, 0.70 NMS IoU and fixed matching criteria. COCO AP (max 100 predictions per image) evaluates across scoring thresholds; precision and recall are pooled across detections at confidence >= 0.25 and class-aware IoU >= 0.50 with one ground truth per match. AP_small uses original-image area < 32^2 pixels per COCO's definition. The crowd subset is the highest-label-count quartile. Inference time is wall time for batch-1 predict on the same CPU after warm-up, including preprocessing and NMS, excluding file read; estimated FPS = 1000 / mean ms. The demo has a separate processing FPS overlay and container FPS.
Sources
https://github.com/VisDrone/VisDrone-Dataset
https://docs.ultralytics.com/datasets/detect/visdrone/
https://docs.ultralytics.com/modes/val/
https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi
