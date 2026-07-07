"""
Configuration file for AI-Powered Assistive Mobility Tool
"""

# Model Configuration
MODEL_PATH = "models/best.pt"
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 50
MODEL_TYPE = "yolov8n"  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x, custom

# Audio Configuration
AUDIO_LANGUAGE = "en"  # Default language
AUDIO_SPEED = 1.0
AUDIO_FEEDBACK_ENABLED = True
AUDIO_FEEDBACK_INTERVAL = 2.0  # seconds between audio updates
AUDIO_VOLUME = 1.0
AUDIO_VOICE_RATE = 200  # WPM for offline TTS

# Supported Languages
SUPPORTED_LANGUAGES = {
    'en': 'English',
    'hi': 'Hindi',
    'mr': 'Marathi',
    'es': 'Spanish',
    'fr': 'French',
    'de': 'German',
    'it': 'Italian',
    'pt': 'Portuguese',
    'ru': 'Russian',
    'ja': 'Japanese',
    'ko': 'Korean',
    'zh': 'Chinese',
}

# Video Configuration
FRAME_SKIP = 0          # Zero frame skipping — safety-first policy
VIDEO_RESIZE_WIDTH = 640
VIDEO_RESIZE_HEIGHT = 480
VIDEO_FPS_TARGET = 30
ENABLE_LIVE_STREAM = True
CAMERA_INDEX = 0

# Spatial Analysis Configuration
FOCAL_LENGTH = 800  # Approximate focal length in pixels for distance estimation
ENABLE_DISTANCE_ESTIMATION = True
ENABLE_SPATIAL_POSITIONING = True

# Object Classes — Priority ordering for audio feedback
HIGH_PRIORITY_OBJECTS = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle",
    "traffic light", "stop sign", "fire hydrant", "crosswalk"
]

MEDIUM_PRIORITY_OBJECTS = [
    "chair", "table", "bench", "stair", "door", "window",
    "tree", "pole", "sign", "lamp"
]

# Distance thresholds for alerts (in meters)
CRITICAL_DISTANCE = 2.0
WARNING_DISTANCE = 5.0
INFO_DISTANCE = 10.0

# Voice Control Configuration
VOICE_CONTROL_ENABLED = True
VOICE_TIMEOUT = 3.0     # seconds to wait for voice input
VOICE_PHRASE_LIMIT = 5  # max seconds for a single voice phrase

# Supported voice commands
VOICE_COMMANDS = {
    "start": ["start", "begin", "go", "run"],
    "pause": ["pause", "wait", "hold", "stop"],
    "resume": ["resume", "continue", "go on", "proceed"],
    "stop": ["stop", "end", "quit", "exit", "terminate"],
    "settings": ["settings", "config", "configure", "options"],
    "language": ["language", "lang", "speech", "voice"],
    "camera": ["camera", "live", "stream", "webcam"],
}

# UI Configuration
THEME = "dark"  # Options: light, dark, auto
ENABLE_ANIMATIONS = True
SHOW_CONFIDENCE_SCORES = True
SHOW_DISTANCE_INFO = True
SHOW_POSITION_INFO = True

# Performance Configuration
ENABLE_GPU_ACCELERATION = True
MAX_MEMORY_USAGE = 2048  # MB
PROCESSING_THREADS = 4

# Logging
LOG_ENABLED = True
LOG_FILE = "session_log.json"
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR

# Data Collection (for improvement)
COLLECT_ANONYMOUS_DATA = False
DATA_COLLECTION_PATH = "collected_data/"
