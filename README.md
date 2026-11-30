# SmartGuard AI

SmartGuard AI is a real-time smart home entrance security system built with Flask, OpenCV, and YOLOWorld (`yolov8s-worldv2.pt`). It connects to a smartphone IP camera (or built-in webcam), identifies registered family members via multi-angle facial recognition, monitors custom 4-point **Doorway Loitering** and **Package Drop** zones, and sends instant Telegram push alerts with annotated snapshots.

## Features

- **Live Smartphone IP Camera Streaming:** Multi-threaded MJPEG pipeline separating frame capture, YOLOWorld + ByteTrack inference, and smooth 25 FPS video rendering over Wi-Fi.
- **360° Face ID Enrollment & Identity Locking:** Interactive multi-angle facial registration using OpenCV YuNet and SFace with L2-normalized centroid matching, multi-frame voting, and session identity locking so side or rear camera angles do not downgrade recognized family members to `Unknown`.
- **Open-Vocabulary Package & Bag Detection:** Powered by YOLOWorld (`yolov8s-worldv2.pt`) to detect `cardboard box`, `shipping box`, `delivery box`, `brown box`, `parcel`, `package`, `backpack`, `handbag`, and `suitcase`.
- **Dual 4-Point ROI Zone Filters:**
  - **Doorway Loitering Zone:** Custom 4-point polygon filter that tracks dwell time only for unrecognized visitors inside the entrance zone and triggers a Telegram alert after 15 seconds (ignoring hallway walk-bys).
  - **Package Drop Zone:** Custom 4-point polygon filter restricting package arrival and stationary package removal/theft alerts strictly to the designated drop area.
- **Low-Light Night Enhancement:** Real-time Gaussian denoising, Gamma correction, and CLAHE contrast enhancement for dark entrances.
- **Web Dashboard & Event History:** Live surveillance monitor, family visitor management, SQLite event logs with snapshots, and runtime settings UI.

---

## Prerequisites

- **Python:** 3.10 or 3.11
- **OS:** macOS (Apple Silicon / Intel), Linux, or Windows
- **Camera Source:**
  - Smartphone on the same Wi-Fi running an MJPEG IP camera app (e.g., **IP Webcam** on Android or **IP Camera Lite / DroidCam** on iOS), **or**
  - Built-in laptop webcam (`source = 0`)

---

## Installation & Model Setup

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone https://github.com/<your-username>/SmartGuardAI.git
cd SmartGuardAI

python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 2. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

_(Core packages installed: `flask`, `opencv-contrib-python` >= 4.8.0, `ultralytics`, `lapx` / `scipy` for ByteTrack, `numpy`, `requests`, `werkzeug`.)_

### 3. Download Required AI Models

Create the `models/` directory and download the OpenCV Zoo ONNX face models (`YuNet` and `SFace`):

```bash
mkdir -p models

# 1. YuNet Face Detector (~233 KB)
curl -L -o models/face_detection_yunet_2023mar.onnx \
  https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx

# 2. SFace Face Recognizer (~37 MB)
curl -L -o models/face_recognition_sface_2021dec.onnx \
  https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx
```

- **YOLOWorld (`yolov8s-worldv2.pt`):** Ultralytics automatically downloads `yolov8s-worldv2.pt` (and CLIP text-encoder assets) on the first run. To pre-download it manually before starting the server:
  ```bash
  python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
  ```

Verify your `models/` folder matches the paths in `config.py`:

```text
models/
├── face_detection_yunet_2023mar.onnx
└── face_recognition_sface_2021dec.onnx
```

---

## Configuration

You can configure settings either via environment variables before launch or directly inside the web UI under **Settings** (`/settings`):

```bash
export TELEGRAM_BOT_TOKEN="123456789:ABCdefGHIjklMNOpqrsTUVwxyz"
export TELEGRAM_CHAT_ID="987654321"
```

### Setting Up Telegram Alerts

1. Message `@BotFather` on Telegram, run `/newbot`, and copy your **Bot Token**.
2. Start a chat with your new bot and send any message (e.g., `/start`).
3. Retrieve your **Chat ID** from `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates` (or via `@userinfobot`).
4. Paste both values into **Settings** in SmartGuard AI and click **Save & Test Telegram Alert**.

---

## Running the Application

```bash
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

### Quick Start Workflow

1. **Enroll Family Members (`/visitors`):**
   - Enter a name and complete the interactive **360° Face ID Scan** (using webcam or live IP camera) or upload a clear front-facing portrait.
2. **Start Live Surveillance (`/monitor`):**
   - Select **Smartphone IP Camera (Wi-Fi)** and enter your phone's MJPEG stream URL (e.g., `http://192.168.1.34:8080/video` or `http://192.168.1.34:8081/video`), or choose **MacBook Built-in Webcam**.
   - Click **Start Live Feed**.
3. **Draw Custom 4-Point ROI Zones (`/monitor`):**
   - Click **Draw Doorway Zone (4 Pts)** and click 4 corners on the live video to define the entrance loitering boundary.
   - Click **Draw Package Zone (4 Pts)** and click 4 corners around your package drop spot (e.g., doormat or chair) so only packages placed inside that zone trigger arrival and removal alerts.

---

## Project Structure

```text
SmartGuardAI/
├── app.py                        # Flask routes, MJPEG video feed & ROI API endpoints
├── config.py                     # Paths, thresholds, model filenames & default settings
├── custom_bytetrack.yaml         # Tuned ByteTrack tracker configuration
├── requirements.txt              # Python dependencies
├── database/
│   ├── db.py                     # SQLite schema & CRUD helpers (users, events, settings)
│   └── smartguard.db             # Auto-created SQLite database
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── modules/
│   ├── camera_stream.py          # 3-thread capture, AI inference & MJPEG rendering pipeline
│   ├── object_detection.py       # YOLOWorld open-vocabulary detector & bounding-box renderer
│   ├── face_recognition.py       # YuNet + SFace embedding extraction & 360° pose analysis
│   ├── tracking.py               # PersonTrackerManager with multi-frame voting & ID locking
│   ├── suspicious_activity.py    # Dual 4-point ROI evaluation, loitering & package theft rules
│   ├── image_enhancement.py      # Low-light Gaussian, Gamma & CLAHE preprocessing
│   └── telegram_bot.py           # Asynchronous Telegram photo/text alert sender
├── templates/                    # Bootstrap 5 Jinja2 templates (dashboard, monitor, visitors, events, settings)
├── uploads/faces/                # Enrolled family member face snapshots
└── results/snapshots/            # Saved security event snapshots
```

---

## Troubleshooting

- **Cannot connect to Smartphone IP Camera:** Ensure both your computer and phone are on the same Wi-Fi network (disable AP/client isolation if on public/campus Wi-Fi) and verify the URL opens in a browser tab first.
- **`cv2.FaceDetectorYN` or `FaceRecognizerSF` not found:** Upgrade OpenCV to `opencv-contrib-python>=4.8.0` (`pip install --upgrade opencv-contrib-python`).
- **Slow first startup:** The first run downloads `yolov8s-worldv2.pt` and builds CLIP text embeddings for the custom package vocabulary; subsequent launches start immediately from local cache.
