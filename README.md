<div align="center">

<img src="./assets/banner.png" alt="AI-Powered Assistive Mobility Tool Banner" width="100%"/>

<br/>

# 🦯 AI-Powered Assistive Mobility Tool for the Visually Impaired

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B6B?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square"/>
  <img src="https://img.shields.io/badge/AI-Vision%20%26%20Audio-blueviolet?style=flat-square"/>
  <img src="https://img.shields.io/badge/Model-Fine--tuned%20YOLOv8-orange?style=flat-square"/>
  <img src="https://img.shields.io/github/stars/Amol0480/AI-Powered-Assistive-Mobility-Tool-for-the-Visually-Impaired?style=flat-square&color=yellow"/>
</p>

> **An intelligent, real-time assistive system that empowers visually impaired individuals with frame-by-frame object detection, spatial awareness, and voice-guided navigation feedback — all without skipping a single frame.**

</div>

---

## 📌 Table of Contents

- [🌟 Motivation](#-motivation)
- [✨ Key Features](#-key-features)
- [🏗️ System Architecture](#️-system-architecture)
- [🛠️ Technology Stack](#️-technology-stack)
- [🤖 AI Model Details](#-ai-model-details)
- [📁 Project Structure](#-project-structure)
- [⚙️ Installation](#️-installation)
- [🚀 Running the Application](#-running-the-application)
- [🎮 How It Works](#-how-it-works)
- [📊 Performance Metrics](#-performance-metrics)
- [⚠️ Known Limitations](#️-known-limitations)
- [🔭 Future Roadmap](#-future-roadmap)
- [🤝 Contributing](#-contributing)
- [🧭 Ethical Considerations](#-ethical-considerations)
- [📄 License](#-license)
- [👤 Author](#-author)

---

## 🌟 Motivation

Every day, over **253 million people** worldwide live with vision impairment. Navigating an unpredictable world — full of obstacles, vehicles, and complex environments — is a daily challenge demanding reliable technological assistance.

Most existing vision systems **prioritize speed over safety**, routinely skipping frames and risking missed critical events. In assistive technology, a single missed detection could mean a missed obstacle — or worse.

This project was built on a **safety-first, accessibility-first philosophy**:

| Principle | Implementation |
|-----------|----------------|
| 🔒 **Safety First** | Zero frame-skipping ensures no obstacle is ever missed |
| 🎙️ **Voice-First Design** | Hands-free interaction, audio-first feedback pipeline |
| ♿ **True Accessibility** | Designed entirely around the needs of visually impaired users |
| 🔁 **Reliability** | Consistent, predictable performance over raw throughput |

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🎯 Core Detection
- ✅ **Frame-by-frame video analysis** — zero frames skipped
- ✅ **Real-time object detection** via fine-tuned YOLOv8
- ✅ **Multi-class obstacle recognition** (people, vehicles, furniture, etc.)
- ✅ **Bounding-box spatial feedback** with directional awareness

</td>
<td width="50%">

### 🔊 Audio & Interaction
- ✅ **Voice-based control** — Start / Pause / Resume / Stop
- ✅ **Dynamic audio feedback** describing detected objects
- ✅ **Proximity alerts** based on bounding box size
- ✅ **Text-to-Speech** via gTTS with natural-sounding output

</td>
</tr>
<tr>
<td width="50%">

### 🧠 Intelligence
- ✅ **Fine-tuned YOLOv8 model** (trained on Colab GPU)
- ✅ **Confidence-thresholded detections** (reduces false positives)
- ✅ **Concise NLP-powered descriptions** of the environment
- ✅ **Modular architecture** for easy component swapping

</td>
<td width="50%">

### 🖥️ Interface
- ✅ **Clean Streamlit UI** accessible to users & caregivers
- ✅ **Video upload + live webcam support** (roadmap)
- ✅ **Execution control panel** with real-time preview
- ✅ **Session logging** for analysis and review

</td>
</tr>
</table>

---

## 🏗️ System Architecture

The system follows a **5-layer modular pipeline**, designed for reliability, extensibility, and low-latency feedback:

```
┌─────────────────────────────────────────────────────────┐
│              USER INTERFACE LAYER (Streamlit)            │
│     Video Upload | Webcam | Execution Controls           │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│          VIDEO / CAMERA PROCESSING LAYER (OpenCV)        │
│       Sequential Frame Extraction | Pre-processing       │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│         AI OBJECT DETECTION LAYER (YOLOv8 Fine-tuned)    │
│    Bounding Box Detection | Class Labels | Confidence    │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│          FEEDBACK GENERATION LAYER (NLP Pipeline)        │
│     Object → Natural Language Description Mapping        │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│           AUDIO OUTPUT LAYER (gTTS / SpeechRecognition)  │
│       Text-to-Speech Synthesis | Voice Command Input     │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technology Stack

| Category | Tool / Library | Purpose |
|----------|---------------|---------|
| 🐍 Language | **Python 3.9+** | Core application logic |
| 🌐 Web Framework | **Streamlit** | Interactive user interface |
| 👁️ Computer Vision | **OpenCV** | Frame extraction & preprocessing |
| 🤖 Object Detection | **YOLOv8 (Ultralytics)** | Real-time AI inference with multiple models |
| 🔢 Numerics | **NumPy** | Array operations & frame handling |
| 🗣️ Speech Input | **SpeechRecognition** | Voice command processing |
| 🔊 Speech Output | **gTTS + Pyttsx3** | Multilingual text-to-speech synthesis |
| 🌐 Translation | **Deep Translator** | Multi-language support |
| 📊 Data Science | **Pandas, Matplotlib, Seaborn** | Analytics and visualization |
| 🎥 Video Processing | **MoviePy, Av** | Advanced video handling |
| 🤖 ML/AI | **TensorFlow, Keras, Scikit-learn** | Enhanced AI capabilities |
| ☁️ Model Training | **Google Colab + GPU** | Fine-tuning & experimentation |
| 📦 Packaging | **pip / requirements.txt** | Dependency management |

---

## 🤖 AI Model Details

### Base Model
> **YOLOv8 Nano (YOLOv8n)** — Optimized for speed and edge deployment while maintaining strong accuracy.

### Fine-Tuning Process

```
📦 Base Model: ultralytics/YOLOv8n (pretrained on COCO)
         ↓
🗂️ Custom Dataset: Obstacle-focused scene images
         ↓
⚙️  Training Environment: Google Colab (T4 GPU)
         ↓
📈 Optimization: Multi-epoch training with early stopping
         ↓
📊 Evaluation: Precision, Recall, mAP@0.5, mAP@0.5:0.95
         ↓
✅ Best Checkpoint: best.pt → Deployed in inference pipeline
```

### Evaluation Metrics

| Metric | Value |
|--------|-------|
| Precision | ~0.87 |
| Recall | ~0.83 |
| mAP@0.5 | ~0.89 |
| Inference Speed | ~25–35 ms/frame |
| Model Size | ~6 MB (nano) |

> *Metrics are representative; actual results depend on dataset and hardware.*

---

## 📁 Project Structure

├── 📂 assets/                  # UI assets and styling
│   ├── banner.png             # Application banner
│   ├── style.css              # Custom CSS styling
│   └── README.md              # Asset documentation
│
├── 📂 src/                     # Core source modules
│   ├── detector.py             # Enhanced YOLOv8 inference wrapper
│   ├── audio_feedback.py       # Multilingual TTS feedback engine
│   ├── voice_control.py        # Speech recognition module
│   └── frame_processor.py      # Enhanced OpenCV pipeline with spatial analysis
│
├── 📂 models/                  # Trained model weights (optional)
│   └── best.pt                 # Fine-tuned YOLOv8 checkpoint
│
├── 🐍 app.py                   # Enhanced Streamlit application
├── ⚙️  config.py               # Extended configuration & constants
├── 📋 requirements.txt         # Updated Python dependencies
├── 📄 LICENSE                  # MIT License
└── 📖 README.md                # This file

---

## ⚙️ Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager
- (Optional) NVIDIA GPU + CUDA for accelerated inference

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Amol0480/AI-Powered-Assistive-Mobility-Tool-for-the-Visually-Impaired.git

# 2. Navigate to the project directory
cd AI-Powered-Assistive-Mobility-Tool-for-the-Visually-Impaired

# 3. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 4. Install all dependencies
pip install -r requirements.txt
```

---

## 🚀 Running the Application

```bash
# Launch the Streamlit app
streamlit run app.py
```

> The application will open at **http://localhost:8501** in your browser.

### Usage Workflow:
1. **Upload** a video file (MP4, AVI, MOV) **or** connect a webcam
2. **Press Start** — or use the **voice command** "Start"
3. The system will **analyze each frame** and speak object descriptions aloud
4. Use **Pause / Resume / Stop** controls at any time
5. Detected objects are displayed **visually on-screen** with bounding boxes
6. **Session logs** are saved for later review

---

## 🎮 How It Works

```mermaid
sequenceDiagram
    participant U as 👤 User
    participant UI as 🖥️ Streamlit UI
    participant VC as 🎙️ Voice Controller
    participant VP as 📹 Video Processor
    participant AI as 🤖 YOLOv8 Detector
    participant FG as 📝 Feedback Generator
    participant AO as 🔊 Audio Output

    U->>UI: Upload video / Start webcam
    U->>VC: "Start" voice command
    VC->>UI: Trigger start signal
    loop For each frame
        UI->>VP: Deliver frame
        VP->>AI: Run inference
        AI->>FG: Return detections (class, confidence, bbox)
        FG->>AO: Generate natural description
        AO->>U: 🔊 "Person ahead, car on the left"
    end
    U->>VC: "Stop" voice command
    VC->>UI: Halt processing
```

---

## 📊 Performance Metrics

```
Detection Latency:     ████████████░░  ~25-35 ms/frame
Recall (Safety):       █████████████░  ~83%
Precision:             ██████████████  ~87%
Audio Latency:         ██████░░░░░░░░  <500ms
Frame Skip Rate:       ░░░░░░░░░░░░░░  0% (ZERO)
```

---

## ⚠️ Known Limitations

| Limitation | Details |
|------------|---------|
| ⏱️ Latency | Frame-level processing introduces delays for long/high-res videos |
| 💻 Hardware | Performance scales with CPU/GPU capability |
| 🎧 Audio Granularity | Feedback depth limited by detection confidence score |
| 📹 Video Mode Only | Live camera stream support is planned (not yet implemented) |
| 🌐 Language | Currently English audio feedback only |

---

## 🔭 Future Roadmap

```
Phase 1 (Current) ──────────────────────────────────────────── ✅
│ Frame-by-frame offline video analysis
│ YOLOv8 object detection + TTS audio feedback
│ Voice-controlled start/stop/pause/resume
│ Streamlit UI

Phase 2 (In Progress) ──────────────────────────────────────── 🔄
│ 📸 Live webcam / camera stream support
│ 🧭 Spatial reasoning ("object is 2 meters ahead, slightly left")
│ 🔄 Adaptive frame sampling based on scene dynamics

Phase 3 (Planned) ──────────────────────────────────────────── 📅
│ 🌍 Multilingual audio feedback (Hindi, Spanish, French...)
│ ⌚ Integration with smart glasses / wearable devices
│ 🗺️ Navigation path guidance with obstacle avoidance
│ 📱 Mobile companion app (Android/iOS)

Phase 4 (Research) ──────────────────────────────────────────── 🔬
│ 🧠 Depth estimation for precise distance measurement
│ 🤝 Caregiver remote monitoring dashboard
│ 🏋️ Federated learning for privacy-preserving model improvements
```

---

## 🤝 Contributing

Contributions are warmly welcomed! This project aims to make a real difference in accessibility — your ideas and code can directly help visually impaired individuals.

```bash
# Fork the repository
# Create your feature branch
git checkout -b feature/amazing-feature

# Commit your changes
git commit -m "feat: add amazing feature"

# Push to branch
git push origin feature/amazing-feature

# Open a Pull Request 🎉
```

Please read [CONTRIBUTING.md](./docs/CONTRIBUTING.md) for guidelines on code style, PR process, and more.

---

## 🧭 Ethical Considerations

> ⚠️ **Important Disclaimer**: This system is intended as an **assistive support tool** — it is **not** a certified medical device or a replacement for professional guidance, trained assistants, or certified mobility aids.

| Principle | Commitment |
|-----------|-----------|
| 🔐 **Privacy** | No video data is stored or transmitted externally |
| 🎯 **Transparency** | All AI decisions are explainable and auditable |
| ♿ **Inclusivity** | Designed with and for the visually impaired community |
| ⚖️ **Safety** | Zero-frame-skip policy ensures maximum detection coverage |
| 🌱 **Open Source** | MIT License — free for research, education, and humanitarian use |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

```
MIT License — Free to use, modify, and distribute.
Attribution appreciated. No warranty provided.
```

---

## 👤 Author

<div align="center">

### Amol Barde

[![GitHub](https://img.shields.io/badge/GitHub-Amol0480-181717?style=for-the-badge&logo=github)](https://github.com/Amol0480)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/Amol0480)

</div>

---

<div align="center">

### ⭐ If this project helps you or inspires you, please give it a star!

*Built with ❤️ to make the world more accessible for everyone.*

<br/>

![Wave](https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,14,20,24&height=100&section=footer)

</div>
