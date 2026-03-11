import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import math

st.set_page_config(layout="wide")
st.title("🕶️ AI Virtual Glasses Try-On")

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

    recommendation_map = {
        "Round": "Square",
        "Square": "Round",
        "Oval": "Aviator"
    }

    return recommendation_map.get(face_shape,"Round")


# -------------------- Overlay --------------------
def overlay_transparent(background, overlay, x, y, w, h, angle):

    if overlay is None:
        return background

    overlay = cv2.resize(overlay,(w,h))

    center = (w//2,h//2)

    M = cv2.getRotationMatrix2D(center,angle,1)

    overlay = cv2.warpAffine(
        overlay,
        M,
        (w,h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0,0,0,0)
    )

    b,g,r,a = cv2.split(overlay)

    mask = cv2.merge((a,a,a))

    h_bg,w_bg,_ = background.shape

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

    roi = background[y:y+h,x:x+w]

    img1_bg = cv2.bitwise_and(roi,cv2.bitwise_not(mask))
    img2_fg = cv2.bitwise_and(overlay[:,:,:3],mask)

    dst = cv2.add(img1_bg,img2_fg)

    background[y:y+h,x:x+w] = dst

    return background


# -------------------- Sidebar --------------------
mode = st.sidebar.selectbox(
    "Select Mode",
    ["AI Recommended","Manual Selection"]
)

if mode == "Manual Selection":

    selected_glass_name = st.sidebar.selectbox(
        "Choose Glass",
        list(glasses_dict.keys())
    )

else:
    selected_glass_name = None


run = st.checkbox("Start Camera")

frame_placeholder = st.empty()


# -------------------- Webcam --------------------
if run:

    cap = cv2.VideoCapture(0)

    while cap.isOpened() and run:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame,1)

        h,w,_ = frame.shape

        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:

            landmarks = results.multi_face_landmarks[0]

            # ---------------- Eyes ----------------
            left_eye = landmarks.landmark[33]
            right_eye = landmarks.landmark[263]

            x1,y1 = int(left_eye.x*w),int(left_eye.y*h)
            x2,y2 = int(right_eye.x*w),int(right_eye.y*h)

            eye_distance = int(math.hypot(x2-x1,y2-y1))

            # ---------------- Glass Size ----------------
            glass_width = int(eye_distance * 2.2)
            glass_height = int(glass_width * 0.55)

            # Special adjustment for Aviator
            if selected_glass_name == "Aviator":
                glass_width = int(eye_distance * 2.4)
                glass_height = int(glass_width * 0.65)

            center_x = (x1+x2)//2
            center_y = (y1+y2)//2

            x = int(center_x - glass_width/2)
            y = int(center_y - glass_height/2.2)

            # ---------------- Tilt ----------------
            angle = math.degrees(math.atan2((y2-y1),(x2-x1)))

            # ---------------- Face Shape ----------------
            face_left = landmarks.landmark[234]
            face_right = landmarks.landmark[454]
            face_top = landmarks.landmark[10]
            face_bottom = landmarks.landmark[152]

            face_width = abs(face_right.x-face_left.x)*w
            face_height = abs(face_bottom.y-face_top.y)*h

            face_shape = detect_face_shape(face_width,face_height)

            recommended_glass = recommend_glasses(face_shape)

            if mode == "AI Recommended":
                selected_glass_name = recommended_glass

            selected_glass = glasses_dict[selected_glass_name]

            frame = overlay_transparent(
                frame,
                selected_glass,
                x,
                y,
                glass_width,
                glass_height,
                angle
            )

            # Show recommendation only in AI mode
            if mode == "AI Recommended":

                cv2.putText(frame,
                            f"Face Shape: {face_shape}",
                            (30,40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0,255,0),
                            2)

                cv2.putText(frame,
                            f"Recommended: {recommended_glass}",
                            (30,80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (255,255,0),
                            2)

        frame_placeholder.image(frame,channels="BGR")

    cap.release()