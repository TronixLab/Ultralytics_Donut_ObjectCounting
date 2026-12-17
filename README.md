# Ultralytics Donut Object Counting

A Python demonstration that uses an Ultralytics YOLO segmentation model to detect and count donuts in a video. It overlays segmentation masks and object tracking output, counts objects crossing a configured counting region, and saves the processed frames to a video file.

## Features

- YOLO segmentation and object tracking
- Custom counting line/region
- Green segmentation-mask overlays
- Screen-fitted OpenCV playback
- AVI video output
- Interactive utility for selecting counting-region coordinates

## Included Files

- `Object_Counting_using_Ultralytics_YOLO.py` - processes the sample video and saves the counted output.
- `Click-to-Get_Coordinates_cv2.py` - opens a video frame and lets you select counting-region points.
- `donut-seg-model.pt` - YOLO26 segmentation checkpoint.
- `best_saved_model/` - exported model files, including TensorFlow SavedModel data and TFLite variants.
- `video dataset.mp4` - sample donut video.

## Requirements

- Python 3.10 or newer
- OpenCV
- NumPy
- Ultralytics

Install the Python dependencies:

```bash
pip install ultralytics opencv-python numpy
```

## Usage

1. Start from the repository directory.
2. Run the coordinate-selection utility to choose a region for the supplied video:

```bash
python Click-to-Get_Coordinates_cv2.py
```

Left-click to add points. Use `u` to undo, `r` to reset, and `q` or `Esc` to finish. Copy the printed `region_points` list into `Object_Counting_using_Ultralytics_YOLO.py`.

3. Process the video:

```bash
python Object_Counting_using_Ultralytics_YOLO.py
```

The scripts use `video dataset.mp4` and `donut-seg-model.pt` by default. The processed video is written to `object_counting_output.avi`. Press `q` in the video window to stop the counter early.

## Custom Videos or Models

Update `video_path` in `Click-to-Get_Coordinates_cv2.py` and `cv2.VideoCapture(...)` in `Object_Counting_using_Ultralytics_YOLO.py` to use another video.

Update the `model` argument in `Object_Counting_using_Ultralytics_YOLO.py` to use another compatible Ultralytics segmentation checkpoint.

## Model Details

The included metadata identifies the checkpoint as a YOLO26n segmentation model trained to detect:

- `donut`
