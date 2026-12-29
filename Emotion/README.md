# EmoSense AI — Real-Time Emotion Recognition

A real-time facial emotion recognition web app powered by **OpenCV YuNet** face detection, **TensorFlow/Keras** deep learning, and a modern **Flask** analytics dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet-green)
![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey)

## Features
- **Live Webcam Detection:** Real-time emotion tracking across 7 classes (*Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise*) with confidence scores.
- **YuNet Deep-Learning Face Detector:** Handles tilted faces, varied angles, and indoor lighting far better than Haar Cascades.
- **Upload Image Mode:** Drag-and-drop or click to analyze any photo with multi-face detection and color-coded result chips.
- **Interactive Analytics Dashboard:**
  - Dynamic mood-themed glassmorphic UI with custom SVG logo & HUD scanning frame
  - Animated SVG confidence ring gauge
  - Live probability bars & cumulative session distribution doughnut chart (Chart.js)
  - Session timer, dominant mood KPI, and reset controls
- **Upgraded Training Pipeline:** Includes `Emotion_Recognition_Upgraded.ipynb` with **MobileNetV2 Transfer Learning**, balanced `class_weight` (fixes FER-2013 `disgust` imbalance), data augmentation, confusion matrix, and classification report.

## Tech Stack
- **Backend:** Python, Flask
- **Computer Vision:** OpenCV (`FaceDetectorYN` / YuNet)
- **Deep Learning:** TensorFlow, Keras
- **Frontend:** HTML5, CSS3, JavaScript, Chart.js

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Aritra-builds/EmoSense-AI.git
   cd EmoSense-AI
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   python final.py
   ```

4. **Open in browser:**
   ```
   http://localhost:5000
   ```

## Author
Built by **[Aritra-builds](https://github.com/Aritra-builds)**
