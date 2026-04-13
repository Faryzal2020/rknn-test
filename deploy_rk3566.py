import cv2
import numpy as np
from rknnlite.api import RKNNLite
from flask import Flask, Response
import threading
import time

# Configuration
MODEL_PATH = 'weights/yolo26n.rknn'
CLASS_PERSON = 0  # Person class index in COCO
CONF_THRESHOLD = 0.25
IMG_SIZE = (640, 640)

app = Flask(__name__)
# Global variable to hold the latest frame for MJPEG streaming
current_frame = None
frame_lock = threading.Lock()

def draw_detections(image, detections):
    """Draw boxes and labels on the image."""
    count = 0
    max_conf = 0
    top_classes = []
    
    # Check shape to avoid unpacking errors
    if not hasattr(detections, '__len__'):
        return image, 0

    for det in detections:
        # Prevent ValueError if det format is not exactly 6 elements
        if len(det) < 6:
            continue
            
        x1, y1, x2, y2, conf, cls = det[:6]
        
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

def inference_loop():
    global current_frame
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
        print("Cannot open camera /dev/video0. Trying fallback dummy frame.")
        # Fallback for headless testing
        fallback_active = True
    else:
        fallback_active = False

    print("Starting inference loop...")
    try:
        while True:
            if fallback_active:
                # Generate a dummy noise frame if no camera is available
                frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
                time.sleep(0.1)
            else:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue

            # Pre-processing
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE)
            img = np.expand_dims(img, axis=0) # Add batch dimension

            # Inference
            outputs = rknn_lite.inference(inputs=[img])
            
            # Post-processing
            if outputs and len(outputs) > 0 and len(outputs[0]) > 0:
                detections = outputs[0][0] # First batch
            else:
                detections = []
            
            # Draw and Count
            processed_frame, people_count = draw_detections(frame, detections)
            
            # Display Count on video feed
            cv2.putText(processed_frame, f'Total People: {people_count}', (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Encode frame to JPEG format for MJPEG stream
            _, buffer = cv2.imencode('.jpg', processed_frame)
            with frame_lock:
                current_frame = buffer.tobytes()

    except Exception as e:
        print(f"\nInference error: {e}")
    finally:
        if not fallback_active:
            cap.release()
        rknn_lite.release()

@app.route('/')
def index():
    return "RKNN People Counting Stream: <a href='/video_feed'>View Feed</a>"

def gen_frames():
    while True:
        with frame_lock:
            frame = current_frame
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            time.sleep(0.1)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Start inference thread
    t = threading.Thread(target=inference_loop, daemon=True)
    t.start()
    
    # Start Flask app
    print("\nStarting Flask server. View stream at http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
