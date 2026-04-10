# Handover: YOLO26-Nano on RK3566 Project

## Project Goal
Deploy a real-time people counting system using YOLO26-Nano on a Rockchip RK3566 (Ubuntu 24.04).

## Current Status: ✅ Ready for Debugging
We have successfully built the entire pipeline, from Mac M1 export to RK3566 NPU execution.

### 1. Preparation & Export
- **Weights**: `weights/yolo26n.pt` downloaded.
- **ONNX**: Exported to `weights/yolo26n.onnx` with `opset=12`, `simplify=True`.
- **Docker**: Created a `linux/amd64` container for Mac M1 emulation to run the RKNN Toolkit 2.

### 2. RKNN Conversion (v2.3.2)
- **Toolbox**: Updated `convert_rknn.py` to use `quantized_dtype='w8a8'` for compatibility with v2.3.2.
- **Dependencies**: Pinned `onnx==1.16.1` in `Dockerfile` to fix the `AttributeError: module 'onnx' has no attribute 'mapping'` issue.
- **Model**: Converted successfully to `weights/yolo26n.rknn`.

### 3. RK3566 Deployment
- **Runtime**: Updated board to `librknnrt.so v2.3.2` and `rknn-toolkit-lite2 v2.3.2`.
- **Infrastructure**: `deploy_rk3566.py` is functional and correctly handles `/dev/video0`.

---

## 🛑 Current Blocker: Zero Detections
Even though the script runs, the "People visible" count remains `0`.

### Diagnostic Data:
- `Max Conf` in the raw output is extremely low or 0.
- `Detected Classes` list is empty.
- Webcam is confirmed working via browser test.

### Primary Hypotheses:
1.  **Double Normalization**: The `ultralytics` model might have normalization (division by 255) in the graph, and the `convert_rknn.py` configuration (`std_values=[255, 255, 255]`) is applying it again.
    - **Fix**: Re-convert with `std_values=[1, 1, 1]`.
2.  **Quantization Loss**: The calibration dataset (current: 10 images) is too small or not representative.
    - **Fix**: Expand `calibration_images/` with real snapshots from the target environment.
3.  **Visual Blind Spot**: Without seeing the feed, we don't know if the camera image is too dark or washed out.
    - **Fix**: Implement the MJPEG Flask stream.

---

## Next Steps Plan
1.  **Install Flask on Board**: `pip3 install flask`.
2.  **Visual Backend**: Update `deploy_rk3566.py` with the Flask MJPEG streamer.
3.  **Normalization Test**: 
    - Modify `convert_rknn.py` to use `std_values=[[1, 1, 1]]`.
    - Re-run conversion and test on board.
4.  **Quantization Optimization**:
    - Use `quantized_algorithm='mmse'` in `rknn.config`.
    - (Optional) Use `quantized_method='channel'`.
