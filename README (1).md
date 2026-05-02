# 🎓 FaceAttend Pro — Face Detection Attendance System

A production-grade, AI-powered attendance system built with **Streamlit** and **OpenCV**. 
Automatically detects and recognizes student faces via webcam to mark attendance in real-time.

---

## ✨ Features

| Feature | Description |
|--------|-------------|
| 📷 Face Registration | Capture 20–60 face samples per student via webcam |
| 🤖 AI Recognition | LBPH (Local Binary Pattern Histograms) face recognition |
| ✅ Live Attendance | Real-time webcam session marks attendance automatically |
| 📊 Reports | View, filter, and export attendance (CSV / Excel) |
| 🚫 Duplicate Prevention | Each student marked only once per session per day |
| 📁 Persistent Storage | All records saved as daily CSV files |

---

## 🗂️ Project Structure

```
face_attendance/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── dataset/                # Face image dataset (auto-created)
│   └── S001_John_Doe/      # Per-student folder (ID_Name)
│       ├── 0.jpg
│       ├── 1.jpg
│       └── ...
├── models/                 # Trained model files (auto-created)
│   ├── face_model.pkl      # LBPH recognizer
│   └── labels.pkl          # ID → Name mapping
└── attendance_records/     # Daily attendance CSVs (auto-created)
    └── attendance_2025-01-15.csv
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/face-attendance-system.git
cd face-attendance-system
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ **Important**: Use `opencv-contrib-python` (not `opencv-python`) — it includes the LBPH face recognizer.

### 3. Run the Application
```bash
streamlit run app.py
```

### 4. Usage Workflow

**Step 1 — Register Faces**
- Go to **📷 Register Face**
- Enter Student ID and Name
- Click **Start Capture Session** and look at the camera
- System collects 30 face samples automatically

**Step 2 — Train the Model**
- Go to **⚙️ Train Model**
- Click **Train Model Now**
- Wait for LBPH training to complete (~5 seconds)

**Step 3 — Mark Attendance**
- Go to **✅ Mark Attendance**
- Adjust confidence threshold if needed
- Click **Start Attendance Session**
- Students stand in front of the camera — attendance marks automatically!

**Step 4 — View Reports**
- Go to **📊 Reports**
- Select date, view attendance, download CSV or Excel

---

## 🧠 How It Works

```
Webcam Feed
    │
    ▼
Haar Cascade Face Detection (OpenCV)
    │
    ▼
Face ROI Extraction & Resize (200×200)
    │
    ├── [Registration]  → Save grayscale images to dataset/
    │
    └── [Recognition]   → LBPH Predict → confidence score
                              │
                    confidence < threshold?
                              │
                    Yes → Mark Attendance (if not already marked today)
                    No  → Label as "Unknown"
```

---

## 📋 Attendance CSV Format

| Column | Description |
|--------|-------------|
| `ID` | Student ID (e.g., S001) |
| `Name` | Student full name |
| `Date` | Date (YYYY-MM-DD) |
| `Login Time` | Time of recognition (HH:MM:SS) |
| `Status` | Present / Absent |

---

## ⚙️ Configuration Tips

| Parameter | Default | Notes |
|-----------|---------|-------|
| Samples per student | 30 | More = better accuracy |
| Confidence threshold | 70 | Lower = stricter matching |
| Session duration | 30s | How long the camera runs |
| Image resize | 200×200 | Consistent for LBPH |

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit (Python web framework)
- **Computer Vision**: OpenCV 4.x
- **Face Detection**: Haar Cascade Classifier
- **Face Recognition**: LBPH (Local Binary Pattern Histograms)
- **Data Storage**: CSV files (via pandas)
- **Model Persistence**: Python pickle

---

## 📦 Requirements

```
streamlit>=1.32.0
opencv-contrib-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
openpyxl>=3.1.0
```

---

## 🐛 Troubleshooting

**Webcam not opening?**
- Ensure no other app is using the camera
- On Linux: add user to `video` group: `sudo usermod -a -G video $USER`

**Poor recognition accuracy?**
- Ensure good, even lighting during registration
- Capture samples from multiple angles
- Lower confidence threshold (try 50–60)
- Register more samples (increase to 50–60)

**`cv2.face` module not found?**
```bash
pip uninstall opencv-python opencv-contrib-python
pip install opencv-contrib-python
```

---

## 📄 License

MIT License — free for academic and personal use.

---

*Built for the Face Detection Attendance System assignment.*
