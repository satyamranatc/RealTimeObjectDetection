"""
Real-Time Object Detection with YOLOv8 + OpenCV
Author: ChatGPT (example)
Requirements:
    pip install ultralytics opencv-python
Usage:
    python yolov8_realtime.py                # uses webcam (0)
    python yolov8_realtime.py --source 1     # uses camera index 1
    python yolov8_realtime.py --source video.mp4
    python yolov8_realtime.py --source path/to/video.mp4 --output out.mp4
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", "-s", default="0",
                   help="Video source. 0 (default) for webcam, integer for cam index, or path to video file.")
    p.add_argument("--model", "-m", default="yolov8n.pt",
                   help="YOLOv8 model file or one of yolov8n.pt yolov8s.pt etc.")
    p.add_argument("--conf", "-c", type=float, default=0.25, help="Confidence threshold.")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    p.add_argument("--device", "-d", default=None, help="Device to run on, e.g. 'cpu' or 'cuda:0'. Default = auto.")
    p.add_argument("--save", action="store_true", help="Save output to file (auto-named) or pass --output")
    p.add_argument("--output", "-o", default=None, help="Optional path to save output video (e.g. out.mp4).")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    return p.parse_args()


def get_video_capture(source):
    # Accept webcam index as int or string path
    try:
        source_int = int(source)
        source = source_int
    except Exception:
        source = str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")
    return cap


def make_video_writer(output_path, fourcc, fps, width, height):
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")
    return writer


def draw_boxes(frame, boxes, class_names, color_map=None, line_thickness=2):
    """
    boxes is expected to be an iterable of (x1, y1, x2, y2, conf, cls)
    """
    h, w = frame.shape[:2]
    for (x1, y1, x2, y2, conf, cls) in boxes:
        x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
        label = f"{class_names[int(cls)]} {conf:.2f}"
        # color
        if color_map is None:
            color = (0, 255, 0)
        else:
            color = tuple(int(c) for c in color_map[int(cls) % len(color_map)])
        cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), color, line_thickness)
        # label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1i, y1i - th - 6), (x1i + tw + 4, y1i), color, -1)
        cv2.putText(frame, label, (x1i + 2, y1i - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def results_to_boxes(result):
    """
    Convert an ultralytics result to a list of boxes:
    returns list of (x1,y1,x2,y2,conf,cls)
    """
    boxes_out = []
    # result.boxes.xyxy -> tensor Nx4, result.boxes.conf -> Nx1, result.boxes.cls -> Nx1
    try:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return boxes_out
        xyxy = boxes.xyxy.cpu().numpy()       # shape (N,4)
        confs = boxes.conf.cpu().numpy().reshape(-1)  # shape (N,)
        clss = boxes.cls.cpu().numpy().reshape(-1)    # shape (N,)
        for b, c, cl in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = b.tolist()
            boxes_out.append((x1, y1, x2, y2, float(c), int(cl)))
    except Exception:
        # Fallback if API differs or boxes are empty
        pass
    return boxes_out


def main():
    args = parse_args()

    # Load model
    print(f"[INFO] Loading model {args.model} ...")
    model = YOLO(args.model)  # loads the specified YOLOv8 model

    # Set model parameters (confidence, iou, device)
    # The .predict() or __call__ supports parameters at runtime; we'll pass them on each predict call.
    if args.device:
        model.to(args.device)
        print(f"[INFO] Using device: {args.device}")

    # Prepare capture
    cap = get_video_capture(args.source)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 25.0

    # Video writer setup (optional)
    writer = None
    output_path = args.output
    if args.save and output_path is None:
        # auto name output
        src_name = str(args.source).replace("/", "_")
        output_path = f"yolo_output_{src_name}.mp4"
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = make_video_writer(output_path, fourcc, fps, width, height)
        print(f"[INFO] Saving output to {output_path}")

    # Colors for classes
    np.random.seed(42)
    color_map = (np.random.randint(0, 255, size=(80, 3))).tolist()  # up to 80 classes

    # Get class names
    class_names = model.names if hasattr(model, "names") else {i: str(i) for i in range(1000)}

    print("[INFO] Starting inference. Press 'q' to quit.")
    prev_time = 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream or failed to read frame.")
            break

        # Optional: convert BGR->RGB because models usually expect RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run inference. We pass a list with one image and request results
        # Using model.predict(...) or model(...) both work; model(rgb) returns Results object list
        results = model(rgb, imgsz=args.imgsz, conf=args.conf, iou=args.iou)  # returns Results object (list-like)

        # results may be list with single result for this image
        r = results[0]  # the first (and only) result
        boxes = results_to_boxes(r)

        # Draw boxes on original BGR frame
        draw_boxes(frame, boxes, class_names, color_map=color_map, line_thickness=2)

        # Compute FPS
        curr_time = time.time()
        fps_val = 1.0 / (curr_time - prev_time) if prev_time != 0 else 0.0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps_val:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # Show
        cv2.imshow("YOLOv8 Real-Time", frame)

        # Save
        if writer is not None:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Quitting by user request.")
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
