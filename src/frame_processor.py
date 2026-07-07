"""
Frame Processor Module — Enhanced Orchestration with Color-coded Priority Overlays
"""

import numpy as np
import cv2
import time
import config
from src.detector import ObjectDetector
from src.audio_feedback import AudioFeedback


# ── Priority color map (BGR for OpenCV) ────────────────────────────────────────
PRIORITY_COLORS = {
    "high":   (0,  60, 239),   # Vivid Red   — critical objects
    "medium": (0, 158, 245),   # Amber/Orange — moderate caution
    "low":    (105, 186, 99),  # Soft Green  — background objects
}

PRIORITY_GLOW = {
    "high":   (0,  30, 180),
    "medium": (0, 110, 200),
    "low":    (60, 140, 60),
}

HIGH_PRIORITY_SET   = set(config.HIGH_PRIORITY_OBJECTS)
MEDIUM_PRIORITY_SET = set(config.MEDIUM_PRIORITY_OBJECTS)


def _get_priority(class_name: str) -> str:
    if class_name in HIGH_PRIORITY_SET:
        return "high"
    elif class_name in MEDIUM_PRIORITY_SET:
        return "medium"
    return "low"


def _draw_rounded_rect(frame, pt1, pt2, color, thickness=2, radius=8):
    """Draw a rounded-corner rectangle on frame."""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    r = min(radius, (x2 - x1) // 4, (y2 - y1) // 4)

    # Four corner arcs
    cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(frame, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)
    cv2.ellipse(frame, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)

    # Four sides
    cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness)


def _alpha_rect(frame, x1, y1, x2, y2, color_bgr, alpha=0.35):
    """Blend a filled rectangle with alpha transparency."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    x1, x2 = max(0, x1), min(frame.shape[1], x2)
    y1, y2 = max(0, y1), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color_bgr, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    frame[y1:y2, x1:x2] = roi


class FrameProcessor:
    """Ties together detector, audio feedback, and spatial analysis per frame."""

    def __init__(self, detector: ObjectDetector, audio: AudioFeedback):
        self.detector = detector
        self.audio = audio
        self.frame_width = config.VIDEO_RESIZE_WIDTH
        self.frame_height = config.VIDEO_RESIZE_HEIGHT
        self.focal_length = config.FOCAL_LENGTH
        self.object_real_heights = {
            'person': 1.7,
            'car': 1.5,
            'truck': 3.0,
            'bus': 3.5,
            'motorcycle': 1.2,
            'bicycle': 1.0,
            'chair': 0.9,
            'table': 0.75,
            'dog': 0.5,
            'cat': 0.3,
            'traffic light': 2.0,
            'stop sign': 0.9,
            'fire hydrant': 0.6,
        }
        self._last_fps_time = time.time()
        self._fps_history: list = []
        self.current_fps: float = 0.0

    # ── Distance & Position ─────────────────────────────────────────────────────

    def estimate_distance(self, bbox_height: float, object_class: str):
        if object_class in self.object_real_heights and bbox_height > 0:
            real_height = self.object_real_heights[object_class]
            return round((real_height * self.focal_length) / bbox_height, 1)
        return None

    def get_spatial_position(self, bbox_center_x: float) -> str:
        frame_center = self.frame_width / 2
        offset = (bbox_center_x - frame_center) / frame_center
        if abs(offset) < 0.15:
            return "ahead"
        elif offset < -0.15:
            return "left" if offset > -0.45 else "far left"
        else:
            return "right" if offset < 0.45 else "far right"

    # ── FPS Calculation ─────────────────────────────────────────────────────────

    def _update_fps(self):
        now = time.time()
        dt = now - self._last_fps_time
        self._last_fps_time = now
        self._fps_history.append(1.0 / dt if dt > 0 else 0)
        self._fps_history = self._fps_history[-10:]
        self.current_fps = round(sum(self._fps_history) / len(self._fps_history), 1)

    # ── Main Process ────────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray, confidence: float = None) -> tuple:  # type: ignore
        """Process a single video frame end-to-end with enhanced visuals."""
        if confidence is not None:
            self.detector.confidence = confidence

        self._update_fps()

        # Resize for consistent processing
        frame = cv2.resize(frame, (self.frame_width, self.frame_height))

        # Run detection
        results = self.detector.model.predict(
            source=frame,
            conf=self.detector.confidence,
            iou=config.IOU_THRESHOLD,
            max_det=config.MAX_DETECTIONS,
            verbose=False,
            augment=False,
        )
        result = results[0]

        # Work on a clean copy for custom overlays
        annotated = frame.copy()

        enhanced_objects = []

        for box, conf_val, cls in zip(
            result.boxes.xyxy,
            result.boxes.conf,
            result.boxes.cls,
        ):
            x1, y1, x2, y2 = box.cpu().numpy()
            conf_score = float(conf_val.cpu())
            object_class = result.names[int(cls)]
            priority = _get_priority(object_class)

            bbox_height = y2 - y1
            bbox_center_x = (x1 + x2) / 2

            distance = self.estimate_distance(bbox_height, object_class)
            position = self.get_spatial_position(bbox_center_x)

            obj_info = {
                'class': object_class,
                'confidence': round(conf_score, 2),
                'distance': distance,
                'position': position,
                'priority': priority,
                'bbox': (x1, y1, x2, y2),
            }
            enhanced_objects.append(obj_info)

            self._draw_enhanced_bbox(annotated, obj_info)

        # Draw HUD overlay (FPS + object count)
        self._draw_hud_overlay(annotated, len(enhanced_objects))

        # Generate audio feedback
        self.audio.feedback_from_detections_enhanced(enhanced_objects)

        return annotated, enhanced_objects

    # ── Drawing Helpers ─────────────────────────────────────────────────────────

    def _draw_enhanced_bbox(self, frame: np.ndarray, obj: dict):
        x1, y1, x2, y2 = obj['bbox']
        priority = obj['priority']
        color = PRIORITY_COLORS[priority]
        glow  = PRIORITY_GLOW[priority]

        # Glow halo (slightly larger, dimmer rect)
        _draw_rounded_rect(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), glow, thickness=3, radius=9)

        # Main rounded bounding box
        _draw_rounded_rect(frame, (x1, y1), (x2, y2), color, thickness=2, radius=8)

        # Corner ticks for a techy HUD look
        tick = 10
        thickness_t = 2
        tc = color
        # Top-left
        cv2.line(frame, (int(x1), int(y1) + tick), (int(x1), int(y1)), tc, thickness_t + 1)
        cv2.line(frame, (int(x1), int(y1)), (int(x1) + tick, int(y1)), tc, thickness_t + 1)
        # Top-right
        cv2.line(frame, (int(x2) - tick, int(y1)), (int(x2), int(y1)), tc, thickness_t + 1)
        cv2.line(frame, (int(x2), int(y1)), (int(x2), int(y1) + tick), tc, thickness_t + 1)
        # Bottom-left
        cv2.line(frame, (int(x1), int(y2) - tick), (int(x1), int(y2)), tc, thickness_t + 1)
        cv2.line(frame, (int(x1), int(y2)), (int(x1) + tick, int(y2)), tc, thickness_t + 1)
        # Bottom-right
        cv2.line(frame, (int(x2) - tick, int(y2)), (int(x2), int(y2)), tc, thickness_t + 1)
        cv2.line(frame, (int(x2), int(y2) - tick), (int(x2), int(y2)), tc, thickness_t + 1)

        # Label background
        label_class = obj['class'].upper()
        conf_pct = int(obj['confidence'] * 100)
        dist_str = f" {obj['distance']}m" if obj['distance'] else ""
        pos_str  = f" · {obj['position']}"
        label_top = f"{label_class}{dist_str}{pos_str}"
        label_bot = f"CONF: {conf_pct}%"

        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness  = 1

        (tw, th), baseline = cv2.getTextSize(label_top, font, font_scale, thickness)
        (tw2, _), _        = cv2.getTextSize(label_bot, font, font_scale * 0.85, thickness)

        label_w = max(tw, tw2) + 12
        label_h = th + baseline + 18

        lx1 = max(int(x1), 0)
        ly1 = max(int(y1) - label_h - 2, 0)
        lx2 = lx1 + label_w
        ly2 = ly1 + label_h

        # Semi-transparent label bg
        _alpha_rect(frame, lx1, ly1, lx2, ly2, color[::-1] if priority == "high" else (20, 20, 50), alpha=0.75)

        # Label top border
        cv2.line(frame, (lx1, ly1), (lx2, ly1), color, 1)

        # Text
        cv2.putText(frame, label_top, (lx1 + 5, ly2 - baseline - 8), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        cv2.putText(frame, label_bot, (lx1 + 5, ly2 - 3), font, font_scale * 0.85, color, thickness, cv2.LINE_AA)

        # Confidence bar inside the label
        bar_x1 = lx1 + 5
        bar_x2 = lx2 - 5
        bar_y  = ly2 - 2
        bar_w  = int((bar_x2 - bar_x1) * obj['confidence'])
        cv2.line(frame, (bar_x1, bar_y), (bar_x2, bar_y), (50, 50, 80), 2)
        cv2.line(frame, (bar_x1, bar_y), (bar_x1 + bar_w, bar_y), color, 2)

    def _draw_hud_overlay(self, frame: np.ndarray, obj_count: int):
        """Draw FPS and object count in the top-right corner."""
        h, w = frame.shape[:2]

        # Semi-transparent HUD background
        hud_x1, hud_y1 = w - 160, 8
        hud_x2, hud_y2 = w - 8,   68
        _alpha_rect(frame, hud_x1, hud_y1, hud_x2, hud_y2, (10, 10, 30), alpha=0.8)
        cv2.rectangle(frame, (hud_x1, hud_y1), (hud_x2, hud_y2), (80, 60, 200), 1)

        # FPS
        fps_color = (0, 220, 120) if self.current_fps >= 15 else (0, 165, 245) if self.current_fps >= 8 else (0, 60, 239)
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (hud_x1 + 8, hud_y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1, cv2.LINE_AA)

        # Object count
        cv2.putText(frame, f"OBJ: {obj_count}", (hud_x1 + 8, hud_y1 + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 140, 255), 1, cv2.LINE_AA)

        # Top gradient bar
        for i in range(hud_x2 - hud_x1):
            ratio = i / (hud_x2 - hud_x1)
            r = int(124 + (56 - 124) * ratio)
            g = int(58 + (189 - 58) * ratio)
            b = int(237 + (248 - 237) * ratio)
            cv2.line(frame, (hud_x1 + i, hud_y1), (hud_x1 + i, hud_y1 + 2), (b, g, r), 1)
