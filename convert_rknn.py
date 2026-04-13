import os
import sys
from rknn.api import RKNN

def convert_onnx_to_rknn(onnx_model_path, target_platform='rk3566'):
    # Initialize RKNN object
    rknn = RKNN(verbose=True)

    # Pre-process configuration
    print('--> Config model')
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=target_platform,
        quantized_dtype='w8a8',
        quantized_algorithm='mmse'
    )
    print('done')

    # Load ONNX model
    print('--> Loading model')
    ret = rknn.load_onnx(model=onnx_model_path)
    if ret != 0:
        print('Load model failed!')
        return
    print('done')

    # Build model (with INT8 quantization)
    print('--> Building model')
    # Using dataset.txt for calibration
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt')
    if ret != 0:
        print('Build model failed!')
        return
    print('done')

    # Export RKNN model
    rknn_path = onnx_model_path.replace('.onnx', '.rknn')
    print('--> Export rknn model')
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        print('Export rknn failed!')
        return
    print('done')

    rknn.release()

if __name__ == '__main__':
    onnx_path = 'weights/yolo26n.onnx'
    if not os.path.exists(onnx_path):
        print(f"Error: {onnx_path} not found.")
        sys.exit(1)
    
    if not os.path.exists('dataset.txt'):
        print("Error: dataset.txt not found. Please run prepare_assets.py first.")
        sys.exit(1)

    convert_onnx_to_rknn(onnx_path)
