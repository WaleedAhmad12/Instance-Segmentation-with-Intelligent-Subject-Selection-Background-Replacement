# YOLO v11 Segmentation with Background Replacement

A Python-based project for instance segmentation using YOLOv11, with advanced features for extracting specific object classes from images and videos, and replacing backgrounds with custom images or colors.

## Features

**Core Capabilities:**
-  YOLOv11 segmentation for precise object detection and masking
-  Image segmentation with background replacement
-  Video segmentation with background replacement
-  Support for URL-based and local image/video inputs
-  Custom background image or solid color support
-  Class-specific filtering (e.g., detect only "person" class)
-  Automatic model weight downloading from Google Drive
-  Configurable confidence thresholds and image sizes

## Project Structure

```
.
├── predict_image.py         
├── predict_video.py         
├── requirements.txt          
├── models/
│   └── yolo26s-seg.pt       
├── data/
│   ├── test_images/         # Input images directory
│   ├── test_videos/         # Input videos directory
│   ├── predicted_images/    # Output segmented images
│   └── predicted_videos/    # Output segmented videos
└── utils/
    ├── args.py             
    └── utils.py             
```

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA support (GPU recommended for video processing)

### Setup

1. **Clone or download the project:**
   ```bash
   cd d:\work\segmentation_closest_class_and_masking_background
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On Linux/Mac
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Image Segmentation

Process a single image from URL or local file:

```bash
python predict_image.py --image "" --weights models\yolo26s-seg.pt --conf 0.5 --class-name person --save data/predicted_images
```

**Arguments:**
- `--image`: Image source (URL or local file path)
- `--image-output`: Directory to save downloaded input image (default: `data/test_images`)
- `--weights`: Path to model weights (default: `models/best.pt`)
- `--imgsz`: Inference image size (default: 640)
- `--conf`: Confidence threshold (default: 0.25)
- `--class-name`: Filter by class name, e.g., "person" (optional)
- `--save`: Directory to save predicted images (default: `data/predicted_images`)
- `--bg-path`: Path to background image (optional)
- `--bg-color`: Background color in BGR format, e.g., '0,255,0' for green (optional)

**Example:**

**Transaparent:**
```bash
python predict_image.py --image "https://www.step.org.pk/wp-content/uploads/2024/09/Breifing-Session-on-Chevening-Scholarship-202526-for-Persons-with-Disabilities-1.jpg" --weights models\yolo26s-seg.pt --conf 0.5 --class-name person --save data/predicted_images
```

**Solid Color background:**
```bash
python predict_image.py --image "https://www.step.org.pk/wp-content/uploads/2024/09/Breifing-Session-on-Chevening-Scholarship-202526-for-Persons-with-Disabilities-1.jpg" --weights models\yolo26s-seg.pt --conf 0.5 --class-name person --save data/predicted_images --bg-color "0,255,0"
```


**Background image:**
```bash
python predict_image.py --image "https://www.step.org.pk/wp-content/uploads/2024/09/Breifing-Session-on-Chevening-Scholarship-202526-for-Persons-with-Disabilities-1.jpg" --weights models\yolo26s-seg.pt --conf 0.5 --class-name person --save data/predicted_images --bg-path "data\test_images\input_183309.jpg"
```



### Video Segmentation

Process a video file from URL or local path:

```bash
python predict_video.py --video "" --weights models\yolo26s-seg.pt --conf 0.5 --save data/predicted_videos --class-name person --output-name result_transparent.mp4
```

**Arguments:**
- `--video`: Video source (URL or local file path) **[REQUIRED]**
- `--video-output`: Directory to save downloaded input video (default: `data/test_videos`)
- `--weights`: Path to model weights (default: `models/best.pt`)
- `--imgsz`: Inference image size (default: 640)
- `--conf`: Confidence threshold (default: 0.25)
- `--class-name`: Filter by class name, e.g., "person" (optional)
- `--save`: Directory to save predicted video (default: `data/predicted_videos`)
- `--output-name`: Output video filename (default: `output.mp4`)
- `--bg-path`: Path to background image (optional)
- `--bg-color`: Background color in BGR format, e.g., '0,255,0' for green (optional)

**Example:**



**Transaparent:**
```bash
python predict_video.py --video "https://media.gettyimages.com/id/2266925061/video/real-madrid-cf-training-session-and-press-conference-uefa-champions-league-2025-26-round-of.mp4?s=mp4-640x640-gi&k=20&c=IYMbJZZTnkE3s-lvwAYY7Pl_vtxLQc1Q5ua4_SRFWVI=" --weights models\yolo26s-seg.pt --conf 0.5 --save data/predicted_videos --class-name person --output-name result_transparent.mp4
```

**Solid Color background:**
```bash
python predict_video.py --video "https://media.gettyimages.com/id/2266925061/video/real-madrid-cf-training-session-and-press-conference-uefa-champions-league-2025-26-round-of.mp4?s=mp4-640x640-gi&k=20&c=IYMbJZZTnkE3s-lvwAYY7Pl_vtxLQc1Q5ua4_SRFWVI=" --weights models\yolo26s-seg.pt --conf 0.5 --save data/predicted_videos --class-name person --output-name result_color.mp4 --bg-color "0,255,0"
```


**Background image:**
```bash
python predict_video.py --video "https://media.gettyimages.com/id/2266925061/video/real-madrid-cf-training-session-and-press-conference-uefa-champions-league-2025-26-round-of.mp4?s=mp4-640x640-gi&k=20&c=IYMbJZZTnkE3s-lvwAYY7Pl_vtxLQc1Q5ua4_SRFWVI=" --weights models\yolo26s-seg.pt --conf 0.5 --save data/predicted_videos --class-name person --output-name result_bgimage.mp4 --bg-path "data\test_images\input_183309.jpg"
```





## Background Options

### Option 1: Custom Background Image
Replace the background with a specific image:
```bash
--bg-path "path/to/your/background.jpg"
```

### Option 2: Solid Color Background
Replace the background with a solid color (BGR format):
```bash
--bg-color "0,255,0"  # Green
--bg-color "255,0,0"  # Red
--bg-color "0,0,255"  # Blue
--bg-color "255,255,255"  # White
--bg-color "0,0,0"  # Black
```

## Model Weights

The project uses **YOLOv11 segmentation models**. Weights are automatically downloaded from Google Drive if not found locally:

- **yolo26s-seg.pt**: Small YOLOv11 segmentation model

If automatic download doesn't work, manually place the weights file in the `models/` directory.

## Output

- **Image Results**: Processed images are saved to `data/predicted_images/`
- **Video Results**: Processed videos are saved to `data/predicted_videos/`

The output files are timestamped to prevent overwriting.

## Performance Tips

1. **Adjust Confidence Threshold**: Lower `--conf` values detect more objects but may include false positives
2. **Image Size**: Larger `--imgsz` values improve accuracy but require more computation
3. **GPU Usage**: Ensure CUDA is properly installed for significant speedup on video processing
4. **Class Filtering**: Use `--class-name` to focus on specific objects and improve processing speed
