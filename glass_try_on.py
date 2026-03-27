import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import math
import time

st.set_page_config(layout="wide")


# <-------------------------custom UI----------------------->

st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(to right, #1f4037, #99f2c8);
    color: white;
}

/* Title */
h1 {
    text-align: center;
    color: white;
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141e30, #243b55);
    border-right: 2px solid #00ffcc;
}

/* Sidebar headings */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #00ffcc !important;
}

/* Sidebar labels */
section[data-testid="stSidebar"] label {
    color: white !important;
    font-weight: 500;
}

/* Radio text */
section[data-testid="stSidebar"] .stRadio div {
    color: white !important;
}

/* Checkbox text */
section[data-testid="stSidebar"] .stCheckbox div {
    color: white !important;
}

/* Selectbox selected text */
section[data-testid="stSidebar"] div[data-baseweb="select"] span {
    color: black !important;
}

/* Dropdown options */
ul[role="listbox"] {
    background-color: white !important;
}

ul[role="listbox"] li {
    color: black !important;
}

/* Card UI */
.card {
    background: rgba(255,255,255,0.15);
    padding: 15px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
    margin-bottom: 10px;
}

/* Highlight */
.highlight {
    color: #00ffcc;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


st.markdown("""
<h1>🕶️ AI Virtual Glasses Try-On</h1>
<p style='text-align:center;'>Smart eyewear recommendation using AI</p>
""", unsafe_allow_html=True)

# -------------------- Mediapipe --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# -------------------- Load Glass Images --------------------
def load_glass(path):
    img = cv2.imread(path)

    if img is None:
        st.error(f"Unable to load {path}")
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    lower_white = np.array([200,200,200])
    upper_white = np.array([255,255,255])

    mask = cv2.inRange(img[:,:,:3], lower_white, upper_white)
    img[:,:,3] = 255-mask

    return img

glasses_dict = {
    "Round": load_glass("glasses/rr2.png"),
    "Square": load_glass("glasses/squ.png"),
    "Aviator": load_glass("glasses/avia.png")
}

# -------------------- Face Shape --------------------
def detect_face_shape(face_width, face_height):
    ratio = face_width / face_height

    if ratio > 1.35:
        return "Round"
    elif ratio > 1.15:
        return "Square"
    else:
        return "Oval"

# -------------------- Recommendation --------------------
def recommend_glasses(face_shape):
    mapping = {
        "Round": "Square",
        "Square": "Round",
        "Oval": "Aviator"
    }
    return mapping.get(face_shape, "Round")

# -------------------- Overlay --------------------
def overlay_transparent(bg, overlay, x, y, w, h, angle):
    if overlay is None:
        return bg

    overlay = cv2.resize(overlay,(w,h))
    center = (w//2,h//2)

    M = cv2.getRotationMatrix2D(center,angle,1)
    overlay = cv2.warpAffine(
        overlay,M,(w,h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0,0,0,0)
    )

    b,g,r,a = cv2.split(overlay)
    mask = cv2.merge((a,a,a))

    h_bg,w_bg,_ = bg.shape

    if x<0:
        overlay = overlay[:,-x:]
        mask = mask[:,-x:]
        w += x
        x=0

    if y<0:
        overlay = overlay[-y:,:]
        mask = mask[-y:,:]
        h += y
        y=0

    if x+w>w_bg:
        overlay = overlay[:,:w_bg-x]
        mask = mask[:,:w_bg-x]

    if y+h>h_bg:
        overlay = overlay[:h_bg-y,:]
        mask = mask[:h_bg-y,:]

    roi = bg[y:y+h,x:x+w]

    bg_part = cv2.bitwise_and(roi, cv2.bitwise_not(mask))
    fg_part = cv2.bitwise_and(overlay[:,:,:3], mask)

    bg[y:y+h,x:x+w] = cv2.add(bg_part, fg_part)

    return bg

st.sidebar.markdown("## ⚙️ Controls")

mode = st.sidebar.radio(
    "Mode",
    ["AI Recommended","Manual Selection"]
)

if mode == "Manual Selection":
    selected_glass_name = st.sidebar.selectbox(
        "Choose Glass",
        list(glasses_dict.keys())
    )
else:
    selected_glass_name = None

run = st.sidebar.checkbox("Start Camera")


frame_placeholder = st.empty()
info_placeholder = st.empty()


if run:
    cap = cv2.VideoCapture(0)
    prev_time = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame,1)
        h,w,_ = frame.shape

        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]

            left = landmarks.landmark[33]
            right = landmarks.landmark[263]

            x1,y1 = int(left.x*w), int(left.y*h)
            x2,y2 = int(right.x*w), int(right.y*h)

            eye_dist = int(math.hypot(x2-x1,y2-y1))

            glass_w = int(eye_dist*2.2)
            glass_h = int(glass_w*0.55)

            face_w = abs(landmarks.landmark[454].x - landmarks.landmark[234].x)*w
            face_h = abs(landmarks.landmark[152].y - landmarks.landmark[10].y)*h

            face_shape = detect_face_shape(face_w,face_h)
            recommended = recommend_glasses(face_shape)

            current_glass = selected_glass_name
            if mode == "AI Recommended":
                current_glass = recommended

            if current_glass == "Aviator":
                glass_w = int(eye_dist*2.4)
                glass_h = int(glass_w*0.65)

            cx,cy = (x1+x2)//2, (y1+y2)//2
            x = int(cx - glass_w/2)
            y = int(cy - glass_h/2.2)

            angle = math.degrees(math.atan2((y2-y1),(x2-x1)))

            frame = overlay_transparent(
                frame,
                glasses_dict[current_glass],
                x,y,glass_w,glass_h,angle
            )

            info_placeholder.markdown(f"""
            <div class="card">
                <h3> AI Analysis</h3>
                <p>Face Shape: <span class="highlight">{face_shape}</span></p>
                <p>Recommended: <span class="highlight">{recommended}</span></p>
            </div>
            """, unsafe_allow_html=True)

        curr = time.time()
        fps = 1/(curr-prev_time) if prev_time else 0
        prev_time = curr

        cv2.putText(frame, f"FPS: {int(fps)}", (30,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        frame = cv2.copyMakeBorder(frame,10,10,10,10,
                                  cv2.BORDER_CONSTANT,
                                  value=[0,255,150])

        frame_placeholder.image(frame,channels="BGR")

    cap.release()