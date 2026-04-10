import cv2
import numpy as np
from rknnlite.api import RKNNLite
import time

# Configuration
MODEL_PATH = 'weights/yolo26n.rknn'
CLASS_PERSON = 0  # Person class index in COCO
CONF_THRESHOLD = 0.25
IMG_SIZE = (640, 640)

def draw_detections(image, detections):
    """Draw boxes and labels on the image."""
    count = 0
    max_conf = 0
    top_classes = []
    
    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        
        # Debugging info
        if conf > max_conf:
            max_conf = conf
        if conf > 0.1 and int(cls) not in top_classes:
            top_classes.append(int(cls))

        if cls == CLASS_PERSON and conf > CONF_THRESHOLD:
            count += 1
            # Convert normalized/absolute coordinates to pixel coordinates
            h, w = image.shape[:2]
            sx1 = int(x1 * w / IMG_SIZE[0])
            sy1 = int(y1 * h / IMG_SIZE[1])
            sx2 = int(x2 * w / IMG_SIZE[0])
            sy2 = int(y2 * h / IMG_SIZE[1])
            
            cv2.rectangle(image, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
            cv2.putText(image, f'Person: {conf:.2f}', (sx1, sy1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    print(f"\rMax Conf: {max_conf:.4f} | Detected Classes: {top_classes} | People: {count}", end="")
    return image, count

def main():
    # Initialize RKNN Lite
    rknn_lite = RKNNLite()

    # Load RKNN model
    print(f'Loading model: {MODEL_PATH}')
    ret = rknn_lite.load_rknn(MODEL_PATH)
    if ret != 0:
        print('Load RKNN model failed')
        return

    # Init runtime
    print('Init runtime environment')
    ret = rknn_lite.init_runtime()
    if ret != 0:
        print('Init runtime environment failed')
        return

    # Open Webcam
    cap = cv2.VideoCapture(0)  # /dev/video0
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Starting inference loop...")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Pre-processing
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE)
            img = np.expand_dims(img, axis=0) # Add batch dimension

            # Inference
            outputs = rknn_lite.inference(inputs=[img])
            
            # Post-processing
            # YOLOv10 output: (1, 300, 6) -> [x1, y1, x2, y2, score, class]
            detections = outputs[0][0] # First batch, all 300 detections
            
            # Draw and Count
            processed_frame, people_count = draw_detections(frame, detections)
            
            # Display Count
            cv2.putText(processed_frame, f'Total People: {people_count}', (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Show output (if running in a desktop environment on the board)
            # Otherwise, just print to console
            # cv2.imshow('People Counting', processed_frame)
            print(f"\rPeople visible: {people_count}", end="")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        rknn_lite.release()

if __name__ == '__main__':
    main()
