# 🕶️ AI Virtual Glasses Try-On

An AI-powered virtual try-on application that allows users to try different glasses in real time using their webcam.  
The system detects facial landmarks using **MediaPipe Face Mesh** and overlays glasses dynamically based on the position and tilt of the user's eyes.

The application also provides **AI-based glasses recommendations** based on detected face shape.

---

## 🚀 Features

- Real-time webcam-based virtual glasses try-on
- Face detection using **MediaPipe Face Mesh**
- Automatic glasses alignment based on eye landmarks
- Dynamic scaling and rotation of glasses
- **AI-based glasses recommendation** based on face shape
- Manual selection of glasses styles
- Streamlit interactive web interface

---

## 🧠 How It Works

1. The webcam captures the user's face in real time.
2. **MediaPipe Face Mesh** detects facial landmarks.
3. Eye landmarks are used to calculate:
   - Eye distance
   - Head tilt
4. The glasses image is resized and rotated accordingly.
5. The glasses are overlaid on the user's face.
6. Face shape is estimated using the ratio of face width to height.
7. Based on face shape, the system recommends suitable glasses.

---

## 👓 Supported Glass Styles

- Round
- Square
- Aviator

---

## 📂 Project Structure

AI-Virtual-Glasses-TryOn
│
├── app.py
├── README.md
├── requirements.txt
│
├── glasses
│ ├── rr2.png
│ ├── squ.png
│ └── avia.png
│
└── screenshots
