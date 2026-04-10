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
    print("Fetching calibration images (people class)...")
    # We'll use a curated set of sample images or download a few from a public URL
    # For a robust calibration, we ideally want ~100 images.
    # Here we use a few sample people images from COCO directly via URLs for demo.
    
    # List of some COCO person image URLs
    urls = [
        "https://ultralytics.com/images/bus.jpg",
        "https://ultralytics.com/images/zipper.jpg", # Not people, but good for variety
        # Adding more specific people URLs
        "http://images.cocodataset.org/val2017/000000000139.jpg",
        "http://images.cocodataset.org/val2017/000000000632.jpg",
        "http://images.cocodataset.org/val2017/000000000785.jpg",
        "http://images.cocodataset.org/val2017/000000000872.jpg",
        "http://images.cocodataset.org/val2017/000000000885.jpg",
    ]
    
    for i, url in enumerate(urls):
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                filename = f"calibration_images/img_{i}.jpg"
                with open(filename, 'wb') as f:
                    f.write(response.content)
                print(f"  Downloaded {filename}")
        except Exception as e:
            print(f"  Failed to download {url}: {e}")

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
