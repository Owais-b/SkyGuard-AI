# SkyGuard AI — Bird vs Drone Recognition

A deep-learning computer-vision project that distinguishes **Bird** and **Drone** in aerial images and optionally locates objects using YOLOv8. It follows the attached internship brief: custom CNN, transfer learning, evaluation/model comparison, YOLOv8 detection, and Streamlit deployment.

## What is included
- Classification data split into train/valid/test with `bird` and `drone` folders.
- Custom CNN classifier with batch normalization, dropout and augmentation.
- EfficientNetB0 transfer-learning classifier (ImageNet weights downloaded on first run).
- Evaluation: accuracy, precision, recall, macro-F1, confusion matrix and learning curves.
- YOLOv8 object detection training from the supplied YOLO-format labels.
- Streamlit app with separate classification and detection modes.

## Dataset layout
The datasets supplied with the assignment are included under `data/`.
- `data/classification/{train,valid,test}/{bird,drone}/`
- `data/detection/{train,valid,test}/{images,labels}/`

The brief lists classification counts as train 1,414 bird + 1,248 drone; validation 217 + 225; test 121 + 94. The object-detection brief states 3,319 images (train 2,662, valid 442, test 215). **The files physically present in the supplied ZIP differ slightly:** detection split contains 2,728 train, 448 validation and 224 test image files (3,400 total). The included training script uses the actual folders and rewrites `data.yaml` with local absolute paths to avoid path errors. Check the class mapping in `data/detection/data.yaml` if your supervisor provides a different mapping.

## Setup (Windows)
Use Python 3.10 or 3.11 for best compatibility with TensorFlow and Ultralytics. Open PowerShell or CMD in this project folder:

```bash
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you have a compatible NVIDIA GPU, install the TensorFlow build and CUDA dependencies recommended for your platform; otherwise training runs on CPU and may take much longer.

## Train classification models
```bash
python train_classification.py --model both --epochs 20 --batch-size 32
```
Train individually:
```bash
python train_classification.py --model cnn --epochs 20
python train_classification.py --model efficientnet --epochs 20
```
The script applies augmentation to the training set only, uses early stopping/checkpointing, evaluates on the held-out test split, and writes reports to `reports/`. The best model is selected by macro-F1 and recorded in `models/best_classifier.txt`.

## Train YOLOv8 detector
```bash
python train_detection.py --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16
```
The first run downloads the pretrained YOLOv8n checkpoint. Reduce `--batch` to 8 or 4 if you run out of GPU/CPU memory. The trained best weights are copied to `models/best_yolo.pt`. YOLO training can be run independently of classification.

## Launch the application
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit. Choose Image Classification or Object Detection, then upload a JPG/PNG.

## Expected output files
```text
models/
  cnn.keras
  efficientnet.keras
  best_classifier.txt
  best_yolo.pt
reports/
  *_classification_report.json
  *_confusion_matrix.png
  *_learning_curves.png
  model_comparison.csv
runs/detect/...
```
These trained weights/reports are created after you run training; they are not pre-generated or fabricated.

## Project structure
```text
app.py
train_classification.py
train_detection.py
src/models.py
data/classification/...
data/detection/...
models/
reports/
requirements.txt
```

## Important notes for the internship submission
1. Train the models on your machine before claiming metrics. Record the actual results from `reports/model_comparison.csv`.
2. YOLO class IDs must agree with `names: [Bird, Drone]`; the current data config uses the supplied brief's Bird/Drone order. Spot-check a few label files against their images before final evaluation.
3. Do not use the test split for tuning; use validation during training and reserve test for final evaluation.
4. Keep the dataset attribution/license files from the supplied archive.
5. The assignment asks for a project video. Record a short demo showing an image upload, the predicted class/confidence, and a detection example with bounding boxes.

## Dataset counts verified from the archive
| Classification split | Bird | Drone |
|---|---:|---:|
| Train | 1,414 | 1,248 |
| Validation | 217 | 225 |
| Test | 121 | 94 |

| Detection split | Images found in ZIP |
|---|---:|
| Train | 2,728 |
| Validation | 448 |
| Test | 224 |
| **Total** | **3,400** |

## Troubleshooting
- TensorFlow install fails: use Python 3.10/3.11 in a fresh virtual environment.
- `ModuleNotFoundError: src`: run commands from the project root directory.
- Out of memory: lower batch size (`--batch-size 8` for classification or `--batch 4` for YOLO).
- No trained model: run the relevant training command before opening that app mode.
