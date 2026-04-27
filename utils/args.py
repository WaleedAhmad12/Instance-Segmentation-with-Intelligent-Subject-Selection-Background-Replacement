import argparse
from html import parser

def parse_image_args():
    parser = argparse.ArgumentParser(description="YOLOv11 Image Inference")

    parser.add_argument("--image", type=str,default="",help="Image source: URL or local file path")
    parser.add_argument("--image-output", type=str, default="data/test_images",help="Directory to save downloaded input image")
    parser.add_argument("--weights", type=str, default="models/best.pt",help="Path to model weights")
    parser.add_argument("--imgsz", type=int, default=640,help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25,help="Confidence threshold")
    parser.add_argument("--class-name", type=str, default=None,help="Class name to filter predictions (optional)")
    parser.add_argument("--save", type=str, default="data/predicted_images",help="Directory to save predicted images")
    parser.add_argument("--bg-path", type=str, default=None,help="Path to background image (optional)")
    parser.add_argument("--bg-color", type=str, default=None,help="Background color in BGR format (e.g., '0,255,0' for green) (optional)")

    return parser.parse_args()


def parse_video_args():
    parser = argparse.ArgumentParser(description="YOLOv11 Video Inference")

    parser.add_argument("--video", type=str, required=True,help="Video source: URL or local file path")
    parser.add_argument("--video-output", type=str, default="data/test_videos",help="Directory to save downloaded input video")
    parser.add_argument("--weights", type=str, default="models/best.pt",help="Path to model weights")
    parser.add_argument("--imgsz", type=int, default=640,help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25,help="Confidence threshold")
    parser.add_argument("--save", type=str, default="data/predicted_videos",help="Directory to save predicted video")
    parser.add_argument("--class-name", type=str, default=None,help="Class name to filter predictions (optional)")
    parser.add_argument("--output-name", type=str, default="output.mp4",help="Output video filename")
    parser.add_argument("--bg-path", type=str, default=None, help="Background image")
    parser.add_argument("--bg-color", type=str, default=None, help="Background color BGR (e.g. 0,255,0)")


    return parser.parse_args()

