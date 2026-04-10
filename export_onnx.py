from ultralytics import YOLO
import argparse
import os

def export_model(weights_path, output_dir):
    """
    Export YOLO26-Nano model to ONNX with RKNN-friendly parameters.
    """
    if not os.path.exists(weights_path):
        print(f"Error: Weights not found at {weights_path}")
        return

    print(f"Loading model from {weights_path}...")
    model = YOLO(weights_path)

    print("Exporting to ONNX...")
    # opset=12 is recommended for RKNN compatibility
    # simplify=True removes redundant nodes
    # format='onnx' specifies the output
    success = model.export(
        format='onnx',
        opset=12,
        simplify=True,
        imgsz=640
    )

    if success:
        onnx_path = weights_path.replace(".pt", ".onnx")
        print(f"✓ Export successful: {onnx_path}")
    else:
        print("✗ Export failed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv10-style model to ONNX")
    parser.add_argument("--weights", type=str, default="weights/yolo26n.pt", help="Path to .pt weights")
    parser.add_argument("--out", type=str, default="weights", help="Output directory")
    
    args = parser.parse_args()
    export_model(args.weights, args.out)
