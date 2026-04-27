import os
from xml.parsers.expat import model
import cv2
import torch
import gdown
import numpy as np

WeightsGdriveIDs = {
    "yolo26s-seg.pt": "1D1M3enIYRxRUmLqe2ch1PDk8fUy_1q9i"
} 



def get_model(weights_path: str):
    if os.path.exists(weights_path):
        print(f"Weights found at {weights_path}.")
        return weights_path

    filename = os.path.basename(weights_path)
    file_id = WeightsGdriveIDs.get(filename)

    if file_id is None:
        raise FileNotFoundError(f"Model '{filename}' not found locally and no GDrive ID available.")

    os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
    print(f"Downloading {filename} from Google Drive...")
    gdown.download(id=file_id, output=weights_path, quiet=False)
    print(f"Weights downloaded to: {weights_path}")
    return weights_path



def download_image(image_source: str, output_dir: str):
    from datetime import datetime
    import requests

    if image_source.startswith("http://") or image_source.startswith("https://"):
        print(f"Downloading image from URL: {image_source}")
        response = requests.get(image_source)
        response.raise_for_status()

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = os.path.join(output_dir, f"input_{timestamp}.jpg")

        with open(output_path, "wb") as f:
            f.write(response.content)
        print(f"Image saved to: {output_path}")
        return output_path

    if not os.path.exists(image_source):
        raise FileNotFoundError(f"Local image not found: {image_source}")

    print(f"Using local image: {image_source}")
    return image_source


def download_video(video_source: str, output_dir: str):
    from datetime import datetime
    import requests

    if video_source.startswith("http://") or video_source.startswith("https://"):
        print(f"Downloading video from URL: {video_source}")
        response = requests.get(video_source, stream=True)
        response.raise_for_status()

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%H%M%S")
        output_path = os.path.join(output_dir, f"input_{timestamp}.mp4")

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Video saved to: {output_path}")
        return output_path

    if not os.path.exists(video_source):
        raise FileNotFoundError(f"Local video not found: {video_source}")

    print(f"Using local video: {video_source}")
    return video_source



def segment(frame, result,bg_color=None,bg_image=None,dilate_size=7,feather_size=71,feather_strength=10):

    import cv2
    import numpy as np

    if result.masks is None:
        return None

    masks = result.masks.xy
    if len(masks) == 0:
        return None

    # =========================
    # Step 1: Select best person
    # =========================
    best_idx = -1
    best_score = -1

    img_h, img_w = frame.shape[:2]

    for i, mask in enumerate(masks):

        mask = mask.astype(np.int32)

        x_min, y_min = mask.min(axis=0)
        x_max, y_max = mask.max(axis=0)

        width = x_max - x_min
        height = y_max - y_min
        area = width * height

        bottom_score = y_max / img_h
        area_score = area / (img_w * img_h)

        score = (0.6 * bottom_score) + (0.4 * area_score)

        if score > best_score:
            best_score = score
            best_idx = i

    # =========================
    # Step 2: Create mask
    # =========================
    mask_xy = masks[best_idx]
    contour = mask_xy.astype(np.int32).reshape(-1, 1, 2)

    b_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(b_mask, [contour], -1, 255, cv2.FILLED)

    # =========================
    # Step 3: Expand boundary
    # =========================
    dilate_kernel = np.ones((dilate_size, dilate_size), np.uint8)
    b_mask = cv2.dilate(b_mask, dilate_kernel, iterations=1)

    close_kernel = np.ones((21, 21), np.uint8)
    b_mask = cv2.morphologyEx(b_mask, cv2.MORPH_CLOSE, close_kernel)

    # =========================
    # Step 4: Feather edges
    # =========================
    dist = cv2.distanceTransform(b_mask, cv2.DIST_L2, 5)
    dist = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)

    soft_mask = cv2.GaussianBlur(dist, (feather_size, feather_size), 0)
    soft_mask = np.clip(soft_mask * feather_strength, 0, 1)

    soft_mask_3ch = np.expand_dims(soft_mask, axis=-1)

    foreground = frame.astype(np.float32) * soft_mask_3ch

    # =========================
    # Step 5: Decide background automatically
    # =========================

    if bg_image is not None:
        # Image background
        bg = cv2.resize(bg_image, (frame.shape[1], frame.shape[0]))
        bg = bg.astype(np.float32)

        bg_part = bg * (1 - soft_mask_3ch)
        output = foreground + bg_part
        return output.astype(np.uint8)

    elif bg_color is not None:
        # Solid color background
        bg = np.full(frame.shape, bg_color, dtype=np.float32)

        bg_part = bg * (1 - soft_mask_3ch)
        output = foreground + bg_part
        return output.astype(np.uint8)

    else:
        # Transparent background (default)
        rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
        alpha = (soft_mask * 255).astype(np.uint8)
        rgba[:, :, 3] = alpha
        return rgba


def get_class_id(model, class_name):
    class_name = class_name.lower()
    for k, v in model.names.items():
        if v.lower() == class_name:
            return k
    raise ValueError(f"Class '{class_name}' not found")

def run_image_prediction(model_path: str, image_path: str, imgsz: int, conf: float, class_name: str, save_dir: str, bg_path: str, bg_color: str):

    from datetime import datetime
    from ultralytics import YOLO

    model = YOLO(model_path)
    class_id = get_class_id(model, class_name) if class_name else None

    results = model(image_path, imgsz=imgsz, conf=conf, classes=[class_id])[0]

    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")

    frame = cv2.imread(image_path)

    # =========================
    # Normalize inputs
    # =========================
    bg_image = None
    if bg_path and bg_path.strip() != "":
        bg_image = cv2.imread(bg_path)

    bg_color_tuple = None
    if bg_color and bg_color.strip() != "":
        bg_color_tuple = tuple(map(int, bg_color.split(",")))

    # =========================
    # Run segmentation
    # =========================
    annotated = segment(
        frame.copy(),
        results,
        bg_color=bg_color_tuple,
        bg_image=bg_image,
        dilate_size=7,
        feather_size=71,
        feather_strength=10
    )

    
    is_transparent = bg_image is None and bg_color_tuple is None

    if is_transparent:
        # Keep RGBA — PNG supports alpha channel
        output_path = os.path.join(save_dir, f"predicted_{timestamp}.png")
    else:
        # Strip alpha for solid color / image background
        if annotated.shape[2] == 4:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_BGRA2BGR)
        output_path = os.path.join(save_dir, f"predicted_{timestamp}.png")

    cv2.imwrite(output_path, annotated)

    print(f"Saved prediction to: {output_path}")

    return results


def run_video_prediction(model_path: str, video_path: str, imgsz: int, conf: float, output_path: str, class_name: str, bg_path: str = None,bg_color: str = None):

    from ultralytics import YOLO
    import subprocess
    import shutil

    print("Loading model...")
    model = YOLO(model_path)

    class_id = get_class_id(model, class_name) if class_name else None

    # Normalize background inputs
    bg_image = None
    if bg_path and bg_path.strip() != "":
        bg_image = cv2.imread(bg_path)

    bg_color_tuple = None
    if bg_color and bg_color.strip() != "":
        bg_color_tuple = tuple(map(int, bg_color.split(",")))

    # Determine if transparent mode
    is_transparent = bg_image is None and bg_color_tuple is None

    # Setup paths
    base, _ = os.path.splitext(output_path)
    frames_dir = base + "_frames"

    if is_transparent:
        final_output = base + ".mov"
        os.makedirs(frames_dir, exist_ok=True)
        print(f"Transparent mode: saving frames to {frames_dir}, final output -> {final_output}")
    else:
        final_output = base + ".mp4"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, imgsz=imgsz, conf=conf, classes=[class_id])[0]

        annotated = segment(
            frame.copy(),
            results,
            bg_color=bg_color_tuple,
            bg_image=bg_image,
            dilate_size=7,
            feather_size=71,
            feather_strength=10
        )

        if is_transparent:
            # Save each frame as PNG (preserves alpha)
            frame_path = os.path.join(frames_dir, f"frame_{frame_count:05d}.png")
            cv2.imwrite(frame_path, annotated)

        else:
            # Standard MP4 writing
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(final_output, fourcc, fps, (w, h))

            if annotated.shape[2] == 4:
                annotated = cv2.cvtColor(annotated, cv2.COLOR_BGRA2BGR)
            writer.write(annotated)

        frame_count += 1
        print(f"Processed frame {frame_count}")

    cap.release()

    if not is_transparent and writer is not None:
        writer.release()
        print(f"Video saved to: {final_output}")

    # Combine PNG frames into transparent video using FFmpeg
    if is_transparent:
        print("Combining frames into transparent video using FFmpeg...")

        # Hardcoded FFmpeg path
        ffmpeg_path = r"C:\Users\Waleed\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1-full_build\bin\ffmpeg.exe"

        ffmpeg_cmd = (
            f'"{ffmpeg_path}" -y '
            f'-framerate {fps} '
            f'-i "{os.path.join(frames_dir, "frame_%05d.png")}" '
            f'-c:v png '
            f'"{final_output}"'
        )

        try:
            subprocess.run(ffmpeg_cmd, check=True, shell=True)
            print(f"Transparent video saved to: {final_output}")

            shutil.rmtree(frames_dir)
            print(f"Cleaned up frames folder: {frames_dir}")

        except subprocess.CalledProcessError as e:
            print(f"FFmpeg failed with error: {e}")
            print("Frames are still saved at:", frames_dir)
            print("Run this manually to combine:")
            print(f'"{ffmpeg_path}" -framerate {fps} -i "{frames_dir}\\frame_%05d.png" -c:v png "{final_output}"')

    if frame_count == 0:
        print("No frames processed.")