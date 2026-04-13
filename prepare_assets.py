import os
import requests
from ultralytics import YOLO
from pathlib import Path

def setup_dirs():
    """Create necessary directories for the workflow."""
    dirs = ['weights', 'calibration_images']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✓ Directories created.")

def download_weights():
    """Download YOLO26-Nano weights using Ultralytics."""
    print("Downloading YOLO26-Nano weights...")
    # This will automatically download yolo26n.pt to current dir or weights dir
    model = YOLO("yolo26n.pt")
    # Move to weights folder
    if os.path.exists("yolo26n.pt"):
        os.rename("yolo26n.pt", "weights/yolo26n.pt")
    print("✓ Weights ready in weights/yolo26n.pt")

def fetch_calibration_images():
    """Download a subset of COCO-like images for calibration."""
    print("Fetching calibration images (using coco128 dataset)...")
    from ultralytics.utils.downloads import download
    import zipfile
    import shutil
    
    # Download coco128 dataset which contains 128 images
    download("https://ultralytics.com/assets/coco128.zip", dir=".")
    
    if os.path.exists("coco128.zip"):
        with zipfile.ZipFile("coco128.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
            
    source_dir = "coco128/images/train2017"
    if os.path.exists(source_dir):
        images = list(Path(source_dir).glob("*.jpg"))
        # Copy up to 64 images for robust calibration
        for i, img_path in enumerate(images[:64]):
            dest = f"calibration_images/img_{i}.jpg"
            shutil.copy(img_path, dest)
            print(f"  Copied {img_path.name} to {dest}")
            
    # Cleanup
    if os.path.exists("coco128"):
        shutil.rmtree("coco128")
    if os.path.exists("coco128.zip"):
        os.remove("coco128.zip")

def generate_dataset_txt():
    """Generate dataset.txt for RKNN quantization calibration."""
    print("Generating dataset.txt...")
    images = list(Path("calibration_images").glob("*.jpg"))
    with open("dataset.txt", "w") as f:
        for img in images:
            f.write(f"./calibration_images/{img.name}\n")
    print("✓ dataset.txt created.")

if __name__ == "__main__":
    setup_dirs()
    download_weights()
    fetch_calibration_images()
    generate_dataset_txt()
    print("\nPre-preparation complete!")
