# YOLO26-Nano People Counting Workflow (RK3566)

This document guides you through the process of preparing and deploying the YOLO26-Nano people counting model on your RK3566 device.

## Prerequisites
- **Local Mac**: Docker installed, Python 3.10+
- **Remote RK3566**: Ubuntu (accessible at `192.168.1.148`)

---

## Step 1: Preparation (Local Mac)
First, gather the model weights and calibration images for INT8 quantization.

```bash
# Install required libraries
pip3 install ultralytics requests

# Run preparation script
python3 prepare_assets.py

# Export model to ONNX
python3 export_onnx.py
```
**Output**: `weights/yolo26n.pt`, `weights/yolo26n.onnx`, `calibration_images/`, `dataset.txt`

---

## Step 2: RKNN Conversion (VIA Docker)
Since the `rknn-toolkit2` requires Linux, we run the conversion inside a Docker container.

```bash
# Build the conversion environment
docker build --platform linux/amd64 -t rknn-converter .

# Run the conversion
# We mount the current directory to /workspace inside the container
docker run --rm --platform linux/amd64 -v "$(pwd):/workspace" rknn-converter python3 convert_rknn.py
```
**Output**: `weights/yolo26n.rknn` (Quantized INT8 model)

---

## Step 3: Deployment (Remote RK3566)
Transfer the model and the deployment script to your device.

```bash
# Transfer assets to the board
scp weights/yolo26n.rknn deploy_rk3566.py ubuntu@192.168.1.148:~/rknn-test/

# SSH into the board
ssh ubuntu@192.168.1.148
```

On the RK3566 board:
```bash
# Ensure you have the runtime and OpenCV installed
# pip install rknn-toolkit-lite2 opencv-python

# Run the camera counting script
python3 deploy_rk3566.py
```

---

## Troubleshooting
- **Input Device**: The script uses `/dev/video0`. If your webcam is on a different index, update `cv2.VideoCapture(Index)` in `deploy_rk3566.py`.
- **Accuracy**: If people are not detected correctly, consider adding more specific images to `calibration_images/` and re-running Step 1 and 2.
