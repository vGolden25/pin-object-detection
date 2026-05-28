# Waste Material Detection System

YOLOv8-based waste detector that identifies material type (plastic, glass, metal, wood, paper, organic, e-waste) and routes each item to the correct bin.  Works with images, video files, webcams, and IP camera streams (RTSP) — designed for integration with conveyor-belt counters.

---

## Project structure

```
waste_detector/
├── configs/
│   ├── dataset.yaml         ← YOLOv8 dataset config (30 classes)
│   └── bin_routing.yaml     ← Material → bin mapping (edit to match your facility)
├── dataset/
│   └── dataset_builder.py   ← Downloads + merges public datasets
├── utils/
│   └── bin_router.py        ← Bin-routing logic
├── train.py                 ← Training script
├── detect.py                ← Inference script
└── requirements.txt
```

---

## 1 · Install

```bash
pip install -r requirements.txt
```

GPU (recommended):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics
```

---

## 2 · Get datasets

### Recommended combination (best coverage across different counters)

| Dataset | Images | Classes | Download |
|---------|--------|---------|----------|
| **TACO** | ~1 500 | 60 litter categories | `git clone https://github.com/pedropro/TACO` |
| **TrashNet** | ~2 500 | 6 super-classes | https://huggingface.co/datasets/garythung/trashnet |
| **MJU-Waste** | ~2 475 | single-class | https://github.com/realwecan/mju-waste |
| **Roboflow Waste Detection** | ~9 000 | 9 classes | https://universe.roboflow.com/material-identification/garbage-classification-3 |
| **Open Litter Map** | variable | 200+ | https://openlittermap.com |

### Build the unified dataset

```bash
# After downloading TACO and TrashNet:
python dataset/dataset_builder.py \
  --taco     ./TACO \
  --trashnet ./TrashNet/dataset-resized \
  --output   ./dataset/waste_unified
```

---

## 3 · Train

```bash
# Fast test run (nano model, 10 epochs)
python train.py --model yolov8n --epochs 10 --batch 32

# Production (medium model, full training)
python train.py --model yolov8m --epochs 100 --batch 16

# Resume from checkpoint
python train.py --resume runs/detect/waste_v1/weights/last.pt
```

Model size guide:

| Model | Speed | mAP | Use case |
|-------|-------|-----|----------|
| yolov8n | fastest | ~38 | Edge devices, Raspberry Pi |
| yolov8s | fast    | ~44 | Jetson Nano, basic GPU |
| yolov8m | medium  | ~49 | Recommended for counters |
| yolov8l | slow    | ~52 | Server-side with good GPU |

---

## 4 · Run detection

```bash
# Webcam
python detect.py --source 0 --show

# Image
python detect.py --source trash_photo.jpg

# Video file
python detect.py --source conveyor.mp4 --save-frames

# IP camera / conveyor counter
python detect.py --source rtsp://192.168.1.10:554/stream --show --save-frames

# Folder of images
python detect.py --source ./test_images/
```

---

## 5 · Customise bin routing

Edit `configs/bin_routing.yaml` to match your facility's actual bin setup.  Each bin has a label, a BGR color for the overlay, and a list of material names that route to it.

```yaml
bins:
  recycling:
    label: "♻️  Recycling Bin"
    color: [0, 200, 80]
    materials: [plastic, glass, metal, aluminum, PET]
  # ... add / rename bins as needed
```

---

## 6 · Counter integration tips

- **Conveyor lighting**: add `hsv_v 0.6` augmentation in `train.py` if lighting varies a lot.
- **Different angles**: train with `degrees 15.0` (rotational augment).
- **Partial occlusion**: use `copy_paste 0.3` augmentation.
- **Multiple cameras**: collect ~200 images per camera angle and fine-tune the trained model for 10–20 epochs on those images.
- **RTSP lag**: set `cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)` in `detect.py` for real-time feed.

---

## Bin output reference

| Material | Super-class | Bin |
|----------|-------------|-----|
| Plastic bottle, bag, container | plastic | ♻️ Recycling |
| Glass bottle, jar | glass | ♻️ Recycling |
| Aluminium can, tin | metal | ♻️ Recycling |
| Paper, cardboard, carton | paper | 📦 Paper bin |
| Food waste, fruit peel, wood | organic | 🍃 Compost |
| Battery, electronics, cable | ewaste | ⚡ Hazardous |
| Diaper, rubber, cigarette | general | 🗑️ General waste |
