# Package Detection Model (YOLOv8)

This repository contains a package detection model using YOLOv8, along with supporting files for running inference and testing with a webcam.

## Files

- `best_float32.tflite`: The trained YOLOv8 model in TensorFlow Lite format.
- `test_webcam.py`: Python script to test the model using a webcam.


## Cloning the Repository

To clone this repository, use the following command:
```bash
git clone https://github.com/your-username/package-detection-model-yolov8.git
cd package-detection-model-yolov8
```

## Getting Started

### Prerequisites
- Python 3.7+
- OpenCV (`opencv-python`)
- TensorFlow Lite runtime (`tflite-runtime` or `tensorflow`)

Install dependencies:
```bash
pip install opencv-python tflite-runtime
```
Or, if using full TensorFlow:
```bash
pip install tensorflow opencv-python
```


### Usage

#### Test with Webcam
Run the following command to test the model using your webcam:
```bash
python test_webcam.py
```

Make sure your webcam is connected and accessible.

## Model
- The model is a YOLOv8 object detector, exported to TensorFlow Lite format for efficient inference.

