#This is the initial testing scripts 

#Infrence : 

"""
Live Webcam Inference — YOLOv11 Jewelry Segmentation
------------------------------------------------------
Requirements:
    pip install ultralytics opencv-python

Usage:
    python live_inference.py
    python live_inference.py --model path/to/best.pt
    python live_inference.py --model best.pt --conf 0.3 --cam 0

Controls:
    Q  →  quit
    S  →  save screenshot
"""

import argparse
import cv2
from ultralytics import YOLO

# ── Args ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Live webcam inference with YOLOv11-seg")
parser.add_argument("--model", default="E:\Staunch\GoldSegmentationTraining\GoldSegmentationbest1.pt",    help="Path to your best.pt weights")
parser.add_argument("--conf",  type=float, default=0.25, help="Confidence threshold (0-1)")
parser.add_argument("--cam",   type=int,   default=0,    help="Camera index (0 = default webcam)")
args = parser.parse_args()

# ── Load model ───────────────────────────────────────────────────────────────
print(f"[INFO] Loading model: {args.model}")
model = YOLO(args.model)
print(f"[INFO] Classes: {model.names}")

# ── Open webcam ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(args.cam)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open camera index {args.cam}")

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("[INFO] Starting live feed. Press Q to quit, S to save a screenshot.")

screenshot_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARN] Failed to grab frame, retrying...")
        continue

    # ── Run inference ────────────────────────────────────────────────────────
    results = model(frame, conf=args.conf, verbose=False)

    # ── Annotate frame (draws masks + boxes + labels) ────────────────────────
    annotated = results[0].plot()

    # ── Overlay FPS + detection count ────────────────────────────────────────
    n_det = len(results[0].boxes)
    cv2.putText(annotated, f"Detections: {n_det}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("YOLOv11 Jewelry Segmentation — Live", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        fname = f"screenshot_{screenshot_count:03d}.jpg"
        cv2.imwrite(fname, annotated)
        print(f"[INFO] Saved {fname}")
        screenshot_count += 1

cap.release()
cv2.destroyAllWindows()
print("[INFO] Done.")