
from ultralytics import YOLO
import numpy as np
import config


class ObjectDetector:
    """Wraps multiple YOLOv8 models for enhanced inference."""

    MODEL_OPTIONS = {
        'yolov8n': 'yolov8n.pt',  # Nano - fastest, least accurate
        'yolov8s': 'yolov8s.pt',  # Small - good balance
        'yolov8m': 'yolov8m.pt',  # Medium - better accuracy
        'yolov8l': 'yolov8l.pt',  # Large - high accuracy
        'yolov8x': 'yolov8x.pt',  # Extra Large - best accuracy
        'custom': config.MODEL_PATH,  # Custom trained model
    }

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = config.CONFIDENCE_THRESHOLD):
        self.model_name = 'custom' if model_path == config.MODEL_PATH else 'yolov8n'
        self.confidence = confidence
        self.iou_threshold = config.IOU_THRESHOLD
        self.max_detections = config.MAX_DETECTIONS

        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"[WARNING] Failed to load {model_path}: {e}")
            # Try fallback models
            for fallback in ['yolov8n.pt', 'yolov8s.pt']:
                try:
                    self.model = YOLO(fallback)
                    print(f"[INFO] Loaded fallback model: {fallback}")
                    break
                except:
                    continue
            else:
                raise Exception("No YOLO model could be loaded")

    def set_model(self, model_key: str):
        """Switch to a different model."""
        if model_key in self.MODEL_OPTIONS:
            try:
                self.model = YOLO(self.MODEL_OPTIONS[model_key])
                self.model_name = model_key
                print(f"[INFO] Switched to model: {model_key}")
            except Exception as e:
                print(f"[ERROR] Failed to load model {model_key}: {e}")

    def detect(self, frame: np.ndarray) -> tuple:
        """
        Run inference on a single frame with enhanced processing.

        Args:
            frame: BGR numpy array from OpenCV

        Returns:
            annotated_frame: Frame with bounding boxes drawn
            detected_objects: List of detected class label strings
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            verbose=False,
            augment=True,  # Enable test-time augmentation for better accuracy
            agnostic_nms=True,  # Class-agnostic NMS for better detection
        )
        result = results[0]
        annotated_frame = result.plot()

        # Filter detections by confidence and apply additional post-processing
        filtered_boxes = []
        detected_objects = []

        for box, conf, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls): # type: ignore
            if conf >= self.confidence:
                filtered_boxes.append(box)
                detected_objects.append(result.names[int(cls)])

        return annotated_frame, detected_objects

    def get_available_models(self):
        """Return list of available model options."""
        return list(self.MODEL_OPTIONS.keys())

    def optimize_for_accuracy(self):
        """Configure model for maximum accuracy."""
        self.confidence = max(0.3, self.confidence)  # Higher confidence threshold
        self.iou_threshold = 0.5  # Stricter IoU
        self.max_detections = 100  # Allow more detections

    def optimize_for_speed(self):
        """Configure model for maximum speed."""
        self.confidence = min(0.6, self.confidence)  # Lower confidence threshold
        self.iou_threshold = 0.6  # Relaxed IoU
        self.max_detections = 20  # Limit detections
