import os
import threading
import time
import cv2
import numpy as np
from model import ERModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YUNET_MODEL_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
MODEL_JSON_PATH = os.path.join(BASE_DIR, "model.json")
MODEL_WEIGHTS_PATH = os.path.join(BASE_DIR, "model_weights.h5")

EMOTION_COLORS = {
    "Angry": (68, 68, 239),     # Red
    "Disgust": (16, 185, 129),  # Green
    "Fear": (168, 85, 247),     # Purple
    "Happy": (14, 197, 250),    # Yellow/Gold
    "Neutral": (156, 163, 175), # Gray
    "Sad": (246, 130, 59),      # Blue
    "Surprise": (22, 115, 249), # Orange
}

# Global locks to prevent OpenCV & Keras thread-safety crashes
_detector_lock = threading.Lock()
_model_lock = threading.Lock()

# Deep-learning YuNet face detector (handles tilted faces, side angles & indoor lighting)
detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL_PATH,
    "",
    (320, 320),
    score_threshold=0.75,
    nms_threshold=0.3,
    top_k=5000,
)

model = ERModel(MODEL_JSON_PATH, MODEL_WEIGHTS_PATH)
font = cv2.FONT_HERSHEY_SIMPLEX


def _resize_if_large(frame, max_dim=960):
    """Downscale very large photos so face detection is fast and labels stay legible."""
    h, w = frame.shape[:2]
    largest = max(h, w)
    if largest > max_dim:
        scale = max_dim / float(largest)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame


def _detect_faces_yunet(frame):
    """Detect faces using YuNet and return list of clamped (x, y, w, h) tuples."""
    h, w = frame.shape[:2]
    with _detector_lock:
        detector.setInputSize((w, h))
        _, raw_faces = detector.detect(frame)

    if raw_faces is None:
        return []

    boxes = []
    for face in raw_faces:
        x, y, bw, bh = face[:4].astype(int)
        # Clamp inside frame boundaries
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 - x1 >= 30 and y2 - y1 >= 30:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def _annotate_frame(frame, is_upload=False):
    """Detect faces, run emotion inference, draw boxes/labels, and return summary."""
    frame = _resize_if_large(frame, max_dim=960)
    gray_fr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _detect_faces_yunet(frame)

    detections = []
    for (x, y, w, h) in faces:
        fc = gray_fr[y : y + h, x : x + w]
        if fc.size == 0:
            continue
        roi = cv2.resize(fc, (48, 48))
        roi_input = roi[np.newaxis, :, :, np.newaxis]

        with _model_lock:
            label, confidence, probs = model.predict_emotion_probs(roi_input)

        color = EMOTION_COLORS.get(label, (255, 255, 0))

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Label background pill
        text = f"{label} ({confidence:.1f}%)"
        (tw, th), _ = cv2.getTextSize(text, font, 0.65, 2)
        top_y = max(y - th - 12, 0)
        cv2.rectangle(frame, (x, top_y), (x + tw + 12, top_y + th + 10), color, -1)
        cv2.putText(
            frame,
            text,
            (x + 6, top_y + th + 4),
            font,
            0.65,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

        detections.append({
            "emotion": label,
            "confidence": confidence,
            "probs": probs,
            "box": [int(x), int(y), int(w), int(h)],
        })

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return frame, detections


def analyze_image_bytes(image_bytes):
    """Run emotion detection on an uploaded image and return (jpeg_bytes, detections)."""
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image file.")

    annotated, detections = _annotate_frame(frame, is_upload=True)
    ok, jpeg = cv2.imencode(".jpg", annotated)
    if not ok:
        raise RuntimeError("Failed to encode annotated image.")
    return jpeg.tobytes(), detections


class VideoCamera:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.video = cv2.VideoCapture(self.camera_index)
        self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.capture_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.start_time = time.time()
        self.stats = self._empty_stats()

    def _empty_stats(self):
        return {
            "current_emotion": "Waiting...",
            "confidence": 0.0,
            "faces_detected": 0,
            "probs": {e: 0.0 for e in ERModel.EMOTIONS_LIST},
            "counts": {e: 0 for e in ERModel.EMOTIONS_LIST},
            "total_frames_with_face": 0,
            "camera_ok": True,
        }

    def reset_stats(self):
        with self.stats_lock:
            self.start_time = time.time()
            self.stats = self._empty_stats()

    def get_stats(self):
        with self.stats_lock:
            data = dict(self.stats)
            data["probs"] = dict(self.stats["probs"])
            data["counts"] = dict(self.stats["counts"])
            data["session_seconds"] = int(time.time() - self.start_time)
            return data

    def release(self):
        with self.capture_lock:
            if self.video is not None and self.video.isOpened():
                self.video.release()

    def __del__(self):
        self.release()

    def _fallback_frame(self, message="Camera unavailable"):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (15, 23, 42)
        cv2.putText(frame, message, (150, 240), font, 0.9, (248, 250, 252), 2, cv2.LINE_AA)
        _, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes()

    def get_frame(self):
        with self.capture_lock:
            if self.video is None or not self.video.isOpened():
                with self.stats_lock:
                    self.stats["camera_ok"] = False
                return self._fallback_frame("Camera not opened")

            ok, fr = self.video.read()

        if not ok or fr is None:
            with self.stats_lock:
                self.stats["camera_ok"] = False
            return self._fallback_frame("Unable to read camera frame")

        annotated, detections = _annotate_frame(fr)

        with self.stats_lock:
            self.stats["camera_ok"] = True
            self.stats["faces_detected"] = len(detections)
            if detections:
                primary = detections[0]
                self.stats["current_emotion"] = primary["emotion"]
                self.stats["confidence"] = primary["confidence"]
                self.stats["probs"] = primary["probs"]
                self.stats["counts"][primary["emotion"]] += 1
                self.stats["total_frames_with_face"] += 1

        encoded_ok, jpeg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not encoded_ok:
            return self._fallback_frame("Frame encoding error")
        return jpeg.tobytes()
