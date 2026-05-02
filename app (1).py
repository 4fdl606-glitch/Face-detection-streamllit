import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os
import pickle
import time
from datetime import datetime, date
from PIL import Image
import io

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FaceAttend Pro",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Inject Global CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --card: #16161f;
    --border: #2a2a3a;
    --accent: #7c6af7;
    --accent2: #f7c26a;
    --accent3: #6af7c2;
    --text: #e8e8f0;
    --muted: #6b6b80;
    --danger: #f76a6a;
    --success: #6af796;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: #9580ff !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(124,106,247,0.4) !important;
}

/* Inputs */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}

/* Dataframe */
.stDataFrame {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* Progress bar */
.stProgress > div > div {
    background: var(--accent) !important;
}

/* Alerts */
.stSuccess { background: rgba(106,247,150,0.1) !important; border-left: 3px solid var(--success) !important; }
.stError   { background: rgba(247,106,106,0.1) !important; border-left: 3px solid var(--danger) !important; }
.stWarning { background: rgba(247,194,106,0.1) !important; border-left: 3px solid var(--accent2) !important; }
.stInfo    { background: rgba(124,106,247,0.1) !important; border-left: 3px solid var(--accent) !important; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; font-weight: 800 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
DATASET_DIR      = "dataset"
MODEL_FILE       = "models/face_model.pkl"
LABEL_FILE       = "models/labels.pkl"
ATTENDANCE_DIR   = "attendance_records"
CASCADE_PATH     = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
SAMPLES_NEEDED   = 30

os.makedirs(DATASET_DIR,    exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs("models",       exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_face_detector():
    return cv2.CascadeClassifier(CASCADE_PATH)

def get_today_csv():
    today = date.today().strftime("%Y-%m-%d")
    return os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")

def load_attendance():
    path = get_today_csv()
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=["ID","Name","Date","Login Time","Status"])

def save_attendance(df):
    df.to_csv(get_today_csv(), index=False)

def mark_attendance(student_id, name):
    df = load_attendance()
    if student_id in df["ID"].values:
        return False, "Already marked today"
    now   = datetime.now()
    entry = {"ID": student_id, "Name": name,
             "Date": now.strftime("%Y-%m-%d"),
             "Login Time": now.strftime("%H:%M:%S"),
             "Status": "Present"}
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    save_attendance(df)
    return True, now.strftime("%H:%M:%S")

def load_model():
    if os.path.exists(MODEL_FILE) and os.path.exists(LABEL_FILE):
        with open(MODEL_FILE, "rb") as f: model  = pickle.load(f)
        with open(LABEL_FILE, "rb") as f: labels = pickle.load(f)
        return model, labels
    return None, None

def save_model(model, labels):
    with open(MODEL_FILE, "wb") as f: pickle.dump(model,  f)
    with open(LABEL_FILE, "wb") as f: pickle.dump(labels, f)

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids  = [], []
    label_map   = {}
    label_id    = 0

    for folder in os.listdir(DATASET_DIR):
        folder_path = os.path.join(DATASET_DIR, folder)
        if not os.path.isdir(folder_path): continue
        label_map[label_id] = folder
        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            faces.append(img)
            ids.append(label_id)
        label_id += 1

    if not faces:
        return False, "No face data found", None, None

    recognizer.train(faces, np.array(ids))
    save_model(recognizer, label_map)
    return True, f"Trained on {len(faces)} images for {len(label_map)} students", recognizer, label_map

def detect_faces_in_frame(frame, detector):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5, minSize=(80,80))
    return gray, faces

def get_registered_students():
    students = []
    if os.path.exists(DATASET_DIR):
        for folder in os.listdir(DATASET_DIR):
            if os.path.isdir(os.path.join(DATASET_DIR, folder)):
                parts   = folder.split("_", 1)
                sid     = parts[0]
                name    = parts[1].replace("_"," ") if len(parts) > 1 else folder
                count   = len(os.listdir(os.path.join(DATASET_DIR, folder)))
                students.append({"ID": sid, "Name": name, "Samples": count, "Folder": folder})
    return students

# ─── Sidebar Nav ──────────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div style='text-align:center; padding:1.5rem 0 1rem;'>
    <div style='font-size:2.5rem; margin-bottom:0.3rem;'>🎓</div>
    <div style='font-family:Syne,sans-serif; font-weight:800; font-size:1.2rem;
                color:#7c6af7; letter-spacing:0.05em;'>FaceAttend Pro</div>
    <div style='font-family:Space Mono,monospace; font-size:0.65rem;
                color:#6b6b80; margin-top:0.2rem;'>AI-Powered Attendance</div>
</div>
<hr style='border-color:#2a2a3a; margin:0.5rem 0 1rem;'>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["🏠  Dashboard", "📷  Register Face", "✅  Mark Attendance", "📊  Reports", "⚙️  Train Model"],
    label_visibility="collapsed"
)

# ─── Sidebar Stats ────────────────────────────────────────────────────────────
students    = get_registered_students()
att_df      = load_attendance()
model, labels = load_model()

st.sidebar.markdown("<hr style='border-color:#2a2a3a; margin:1rem 0;'>", unsafe_allow_html=True)
st.sidebar.markdown(f"""
<div style='display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; padding:0 0.5rem;'>
    <div style='background:#16161f; border:1px solid #2a2a3a; border-radius:10px;
                padding:0.8rem; text-align:center;'>
        <div style='font-size:1.4rem; font-weight:800; color:#7c6af7;'>{len(students)}</div>
        <div style='font-size:0.65rem; color:#6b6b80; font-family:Space Mono,monospace;'>STUDENTS</div>
    </div>
    <div style='background:#16161f; border:1px solid #2a2a3a; border-radius:10px;
                padding:0.8rem; text-align:center;'>
        <div style='font-size:1.4rem; font-weight:800; color:#6af796;'>{len(att_df)}</div>
        <div style='font-size:0.65rem; color:#6b6b80; font-family:Space Mono,monospace;'>TODAY</div>
    </div>
</div>
<div style='padding:0.5rem; margin-top:0.4rem;'>
    <div style='background:#16161f; border:1px solid #2a2a3a; border-radius:10px;
                padding:0.6rem; text-align:center;'>
        <div style='font-size:0.8rem; font-weight:700; color:{"#6af796" if model else "#f76a6a"};'>
            {"✓ Model Ready" if model else "✗ No Model"}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if "Dashboard" in page:
    st.markdown("""
    <h1 style='font-size:2.5rem; margin-bottom:0.2rem;'>
        Attendance <span style='color:#7c6af7;'>Dashboard</span>
    </h1>
    <p style='color:#6b6b80; font-family:Space Mono,monospace; font-size:0.8rem; margin-bottom:2rem;'>
        Real-time overview — """ + datetime.now().strftime("%A, %B %d %Y") + """
    </p>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Registered Students", len(students))
    with c2: st.metric("Present Today",        len(att_df))
    with c3: st.metric("Absent Today",         max(0, len(students) - len(att_df)))
    with c4:
        rate = f"{int(len(att_df)/len(students)*100)}%" if students else "N/A"
        st.metric("Attendance Rate", rate)

    st.markdown("<hr style='border-color:#2a2a3a; margin:1.5rem 0;'>", unsafe_allow_html=True)

    col1, col2 = st.columns([3,2])
    with col1:
        st.markdown("#### 📋 Today's Attendance")
        if att_df.empty:
            st.info("No attendance recorded yet today.")
        else:
            st.dataframe(att_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 👥 Registered Students")
        if students:
            for s in students:
                st.markdown(f"""
                <div style='background:#16161f; border:1px solid #2a2a3a; border-radius:10px;
                            padding:0.8rem 1rem; margin-bottom:0.5rem; display:flex;
                            justify-content:space-between; align-items:center;'>
                    <div>
                        <div style='font-weight:700; font-size:0.9rem;'>{s["Name"]}</div>
                        <div style='color:#6b6b80; font-size:0.7rem; font-family:Space Mono,monospace;'>
                            ID: {s["ID"]}
                        </div>
                    </div>
                    <div style='background:#1e1e2e; border-radius:6px; padding:0.3rem 0.6rem;
                                font-family:Space Mono,monospace; font-size:0.7rem; color:#7c6af7;'>
                        {s["Samples"]} imgs
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No students registered yet.")

    st.markdown("""
    <hr style='border-color:#2a2a3a; margin:1.5rem 0;'>
    <div style='background:#16161f; border:1px solid #2a2a3a; border-radius:12px; padding:1.5rem;'>
    <h4 style='margin-bottom:1rem;'>🚀 Quick Start Guide</h4>
    <div style='display:grid; grid-template-columns:repeat(4,1fr); gap:1rem;'>
        <div style='text-align:center;'>
            <div style='font-size:1.8rem;'>1️⃣</div>
            <div style='font-weight:700; margin:0.3rem 0;'>Register</div>
            <div style='color:#6b6b80; font-size:0.8rem;'>Add student faces via webcam</div>
        </div>
        <div style='text-align:center;'>
            <div style='font-size:1.8rem;'>2️⃣</div>
            <div style='font-weight:700; margin:0.3rem 0;'>Train</div>
            <div style='color:#6b6b80; font-size:0.8rem;'>Build the recognition model</div>
        </div>
        <div style='text-align:center;'>
            <div style='font-size:1.8rem;'>3️⃣</div>
            <div style='font-weight:700; margin:0.3rem 0;'>Attend</div>
            <div style='color:#6b6b80; font-size:0.8rem;'>Auto-mark via live camera</div>
        </div>
        <div style='text-align:center;'>
            <div style='font-size:1.8rem;'>4️⃣</div>
            <div style='font-weight:700; margin:0.3rem 0;'>Report</div>
            <div style='color:#6b6b80; font-size:0.8rem;'>View & export attendance</div>
        </div>
    </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REGISTER FACE
# ══════════════════════════════════════════════════════════════════════════════
elif "Register" in page:
    st.markdown("""
    <h1 style='font-size:2.5rem; margin-bottom:0.2rem;'>
        Face <span style='color:#f7c26a;'>Registration</span>
    </h1>
    <p style='color:#6b6b80; font-family:Space Mono,monospace; font-size:0.8rem; margin-bottom:2rem;'>
        Capture face samples to build the recognition dataset
    </p>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1,1])
    with col1:
        st.markdown("#### Student Information")
        student_id   = st.text_input("Student ID", placeholder="e.g. S001")
        student_name = st.text_input("Full Name",  placeholder="e.g. Arun Kumar")
        samples      = st.slider("Number of samples to capture", 20, 60, SAMPLES_NEEDED)

    with col2:
        st.markdown("#### Registered Students")
        if students:
            for s in students:
                col_a, col_b = st.columns([3,1])
                with col_a:
                    st.markdown(f"**{s['Name']}** `{s['ID']}`  —  {s['Samples']} samples")
                with col_b:
                    if st.button("🗑️", key=f"del_{s['Folder']}"):
                        import shutil
                        shutil.rmtree(os.path.join(DATASET_DIR, s["Folder"]))
                        st.rerun()
        else:
            st.info("No students registered yet.")

    st.markdown("<hr style='border-color:#2a2a3a; margin:1rem 0;'>", unsafe_allow_html=True)

    if st.button("📷  Start Capture Session", use_container_width=True):
        if not student_id or not student_name:
            st.error("Please enter both Student ID and Name.")
        else:
            folder_name = f"{student_id}_{student_name.replace(' ','_')}"
            save_dir    = os.path.join(DATASET_DIR, folder_name)
            os.makedirs(save_dir, exist_ok=True)

            detector    = get_face_detector()
            cap         = cv2.VideoCapture(0)

            if not cap.isOpened():
                st.error("❌ Cannot access webcam. Make sure it's connected and not in use.")
            else:
                st.markdown(f"""
                <div style='background:#1a1a2e; border:1px solid #7c6af7; border-radius:10px;
                            padding:1rem; margin-bottom:1rem;'>
                    📸 Capturing for <b>{student_name}</b> ({student_id}) — 
                    Look at the camera with various angles
                </div>
                """, unsafe_allow_html=True)

                frame_placeholder = st.empty()
                progress_bar      = st.progress(0)
                status_text       = st.empty()
                count             = 0

                while count < samples:
                    ret, frame = cap.read()
                    if not ret: break

                    gray, faces = detect_faces_in_frame(frame, detector)

                    for (x, y, w, h) in faces:
                        if count < samples:
                            face_roi = gray[y:y+h, x:x+w]
                            face_roi = cv2.resize(face_roi, (200, 200))
                            cv2.imwrite(os.path.join(save_dir, f"{count}.jpg"), face_roi)
                            count += 1

                        color = (124, 106, 247)
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(frame, f"{count}/{samples}", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb, channels="RGB", use_container_width=True)
                    progress_bar.progress(min(count/samples, 1.0))
                    status_text.markdown(f"`{count}/{samples} samples captured`")

                cap.release()
                frame_placeholder.empty()

                if count >= samples:
                    st.success(f"✅ Successfully captured {count} samples for {student_name}!")
                    st.info("👉 Go to **Train Model** to update the recognition model.")
                else:
                    st.warning(f"Only {count} samples captured. Try again in better lighting.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MARK ATTENDANCE
# ══════════════════════════════════════════════════════════════════════════════
elif "Mark Attendance" in page:
    st.markdown("""
    <h1 style='font-size:2.5rem; margin-bottom:0.2rem;'>
        Live <span style='color:#6af7c2;'>Attendance</span>
    </h1>
    <p style='color:#6b6b80; font-family:Space Mono,monospace; font-size:0.8rem; margin-bottom:2rem;'>
        Real-time face recognition — stand in front of the camera
    </p>
    """, unsafe_allow_html=True)

    model, labels = load_model()

    if model is None:
        st.error("⚠️ No trained model found. Please go to **Train Model** first.")
    else:
        threshold      = st.slider("Confidence Threshold (lower = stricter)", 30, 120, 70)
        duration       = st.slider("Session Duration (seconds)", 10, 120, 30)
        col1, col2     = st.columns([2,1])

        with col1:
            if st.button("🎥  Start Attendance Session", use_container_width=True):
                detector          = get_face_detector()
                cap               = cv2.VideoCapture(0)

                if not cap.isOpened():
                    st.error("❌ Cannot access webcam.")
                else:
                    frame_ph     = st.empty()
                    status_ph    = st.empty()
                    log_ph       = st.empty()
                    marked_today = set(load_attendance()["ID"].tolist())
                    newly_marked = {}
                    start_time   = time.time()

                    while time.time() - start_time < duration:
                        ret, frame = cap.read()
                        if not ret: break

                        gray, faces = detect_faces_in_frame(frame, detector)

                        for (x, y, w, h) in faces:
                            roi = gray[y:y+h, x:x+w]
                            roi = cv2.resize(roi, (200, 200))

                            try:
                                label_id, confidence = model.predict(roi)
                                label = labels.get(label_id, "Unknown")

                                if confidence < threshold:
                                    parts = label.split("_", 1)
                                    sid   = parts[0]
                                    name  = parts[1].replace("_"," ") if len(parts)>1 else label

                                    if sid not in marked_today:
                                        ok, login_time = mark_attendance(sid, name)
                                        if ok:
                                            marked_today.add(sid)
                                            newly_marked[sid] = (name, login_time)

                                    color = (106, 247, 150)
                                    label_txt = f"{name} ({int(confidence)})"
                                else:
                                    color     = (247, 106, 106)
                                    label_txt = "Unknown"
                            except:
                                color     = (247, 194, 106)
                                label_txt = "?"

                            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                            cv2.putText(frame, label_txt, (x, y-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                        elapsed  = time.time() - start_time
                        remaining = max(0, duration - elapsed)
                        cv2.putText(frame, f"Time: {int(remaining)}s", (10,30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_ph.image(rgb, channels="RGB", use_container_width=True)
                        status_ph.markdown(f"`⏱ {int(remaining)}s remaining — {len(newly_marked)} marked this session`")

                        if newly_marked:
                            rows = "".join([
                                f"<tr><td style='padding:4px 12px;'>{v[0]}</td>"
                                f"<td style='padding:4px 12px; font-family:Space Mono,monospace;'>{v[1]}</td>"
                                f"<td style='padding:4px 12px; color:#6af796;'>✓ Present</td></tr>"
                                for k,v in newly_marked.items()
                            ])
                            log_ph.markdown(f"""
                            <div style='background:#0f1f18; border:1px solid #2a3a2a;
                                        border-radius:10px; padding:1rem;'>
                                <b>✅ Marked This Session</b>
                                <table style='width:100%; margin-top:0.5rem; border-collapse:collapse;'>
                                    <tr style='color:#6b6b80; font-size:0.75rem;'>
                                        <th style='text-align:left; padding:4px 12px;'>Name</th>
                                        <th style='text-align:left; padding:4px 12px;'>Time</th>
                                        <th style='text-align:left; padding:4px 12px;'>Status</th>
                                    </tr>
                                    {rows}
                                </table>
                            </div>
                            """, unsafe_allow_html=True)

                    cap.release()
                    frame_ph.empty()
                    st.success(f"✅ Session complete! {len(newly_marked)} new attendance(s) marked.")

        with col2:
            st.markdown("#### 📝 Today's Log")
            att_df = load_attendance()
            if att_df.empty:
                st.info("No records yet.")
            else:
                st.dataframe(att_df[["Name","Login Time","Status"]], use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REPORTS
# ══════════════════════════════════════════════════════════════════════════════
elif "Reports" in page:
    st.markdown("""
    <h1 style='font-size:2.5rem; margin-bottom:0.2rem;'>
        Attendance <span style='color:#f76a6a;'>Reports</span>
    </h1>
    <p style='color:#6b6b80; font-family:Space Mono,monospace; font-size:0.8rem; margin-bottom:2rem;'>
        Historical records and analytics
    </p>
    """, unsafe_allow_html=True)

    # List all attendance CSV files
    all_files = sorted([
        f for f in os.listdir(ATTENDANCE_DIR) if f.endswith(".csv")
    ], reverse=True)

    if not all_files:
        st.info("No attendance records found yet.")
    else:
        selected_file = st.selectbox(
            "Select Date",
            all_files,
            format_func=lambda f: f.replace("attendance_","").replace(".csv","")
        )

        df = pd.read_csv(os.path.join(ATTENDANCE_DIR, selected_file))

        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Total Present", len(df))
        with c2: st.metric("Registered",    len(students))
        with c3:
            rate = f"{int(len(df)/len(students)*100)}%" if students else "N/A"
            st.metric("Rate", rate)

        st.markdown("<hr style='border-color:#2a2a3a; margin:1rem 0;'>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            csv_data = df.to_csv(index=False).encode()
            st.download_button("⬇️ Download CSV", csv_data,
                               file_name=selected_file, mime="text/csv",
                               use_container_width=True)
        with col2:
            try:
                import openpyxl
                buf = io.BytesIO()
                df.to_excel(buf, index=False)
                buf.seek(0)
                st.download_button("⬇️ Download Excel", buf.getvalue(),
                                   file_name=selected_file.replace(".csv",".xlsx"),
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   use_container_width=True)
            except ImportError:
                st.info("Install `openpyxl` for Excel export.")

        # Absent list
        if students:
            present_ids = set(df["ID"].astype(str).tolist())
            absent = [s for s in students if str(s["ID"]) not in present_ids]
            if absent:
                st.markdown("#### ❌ Absent Students")
                absent_df = pd.DataFrame(absent)[["ID","Name"]]
                absent_df["Status"] = "Absent"
                st.dataframe(absent_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: TRAIN MODEL
# ══════════════════════════════════════════════════════════════════════════════
elif "Train" in page:
    st.markdown("""
    <h1 style='font-size:2.5rem; margin-bottom:0.2rem;'>
        Train <span style='color:#7c6af7;'>Recognition Model</span>
    </h1>
    <p style='color:#6b6b80; font-family:Space Mono,monospace; font-size:0.8rem; margin-bottom:2rem;'>
        Build the LBPH face recognition model from collected dataset
    </p>
    """, unsafe_allow_html=True)

    model, labels = load_model()

    col1, col2 = st.columns([3,2])
    with col1:
        st.markdown("#### Dataset Summary")
        if students:
            total_imgs = sum(s["Samples"] for s in students)
            st.markdown(f"""
            <div style='background:#16161f; border:1px solid #2a2a3a; border-radius:12px; padding:1.5rem;'>
                <div style='display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; text-align:center;'>
                    <div>
                        <div style='font-size:1.8rem; font-weight:800; color:#7c6af7;'>{len(students)}</div>
                        <div style='color:#6b6b80; font-size:0.75rem; font-family:Space Mono,monospace;'>STUDENTS</div>
                    </div>
                    <div>
                        <div style='font-size:1.8rem; font-weight:800; color:#f7c26a;'>{total_imgs}</div>
                        <div style='color:#6b6b80; font-size:0.75rem; font-family:Space Mono,monospace;'>IMAGES</div>
                    </div>
                    <div>
                        <div style='font-size:1.8rem; font-weight:800; color:#6af796;'>{"✓" if model else "✗"}</div>
                        <div style='color:#6b6b80; font-size:0.75rem; font-family:Space Mono,monospace;'>MODEL</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Per-Student Breakdown")
            for s in students:
                pct = min(s["Samples"] / SAMPLES_NEEDED, 1.0)
                st.markdown(f"**{s['Name']}** ({s['ID']})  `{s['Samples']} images`")
                st.progress(pct)
        else:
            st.warning("No student data found. Register faces first.")

    with col2:
        st.markdown("#### Model Info")
        if model:
            st.markdown(f"""
            <div style='background:#0f1f18; border:1px solid #2a3a2a; border-radius:10px; padding:1rem;'>
                <div style='color:#6af796; font-weight:700; margin-bottom:0.5rem;'>✅ Model Loaded</div>
                <div style='font-family:Space Mono,monospace; font-size:0.75rem; color:#6b6b80;'>
                    Algorithm: LBPH<br>
                    Classes: {len(labels)}<br>
                    Students: {", ".join([v.split("_")[1].replace("_"," ") if "_" in v else v for v in labels.values()])}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background:#1f0f0f; border:1px solid #3a2a2a; border-radius:10px; padding:1rem;'>
                <div style='color:#f76a6a; font-weight:700;'>✗ No Model Found</div>
                <div style='color:#6b6b80; font-size:0.8rem; margin-top:0.3rem;'>Train to create one</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🚀  Train Model Now", use_container_width=True):
            if not students:
                st.error("No dataset found. Register student faces first.")
            else:
                with st.spinner("Training LBPH face recognition model..."):
                    ok, msg, new_model, new_labels = train_model()
                if ok:
                    st.success(f"✅ {msg}")
                    st.balloons()
                    st.rerun()
                else:
                    st.error(f"❌ {msg}")

        st.markdown("""
        <div style='margin-top:1rem; background:#16161f; border:1px solid #2a2a3a;
                    border-radius:10px; padding:1rem;'>
            <div style='font-size:0.8rem; color:#6b6b80;'>
                <b style='color:#7c6af7;'>LBPH Algorithm</b><br><br>
                Local Binary Pattern Histograms analyze texture patterns in face regions.
                Fast, accurate, and works well with varied lighting conditions.
                Retrain whenever new students are added.
            </div>
        </div>
        """, unsafe_allow_html=True)
