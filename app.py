import cv2
import mediapipe as mp
import numpy as np
import gradio as gr
from collections import deque

# ---------- Config ----------
EAR_DOWN = 0.21           # enter drowsy when below
EAR_UP = 0.24             # exit drowsy when above (hysteresis)
MAR_UP = 0.70             # enter yawn when above
MAR_DOWN = 0.60           # exit yawn when below
BLINK_MIN_CLOSE = 3       # frames eyes must be closed to count a blink
YAWN_MIN_OPEN = 12        # frames mouth must be open to count a yawn
SMOOTH_WIN = 5            # moving average window for EAR/MAR

# ---------- MediaPipe ----------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------- Smoothing buffers and state ----------
ear_buf = deque(maxlen=SMOOTH_WIN)
mar_buf = deque(maxlen=SMOOTH_WIN)

state = {
    "blink": 0,
    "yawn": 0,
    "eye_closed": 0,
    "mouth_open": 0,
    "status": "Normal",
    "yawning_now": False,
    "drowsy_now": False
}

# ---------- Geometry ----------
def ear(landmarks, eye_pts):
    A = np.linalg.norm(np.array(landmarks[eye_pts[1]]) - np.array(landmarks[eye_pts[5]]))
    B = np.linalg.norm(np.array(landmarks[eye_pts[2]]) - np.array(landmarks[eye_pts[4]]))
    C = np.linalg.norm(np.array(landmarks[eye_pts[0]]) - np.array(landmarks[eye_pts[3]]))
    return (A + B) / (2.0 * C + 1e-6)

def mar(landmarks, mouth_pts):
    A = np.linalg.norm(np.array(landmarks[mouth_pts[0]]) - np.array(landmarks[mouth_pts[1]]))
    B = np.linalg.norm(np.array(landmarks[mouth_pts[2]]) - np.array(landmarks[mouth_pts[3]]))
    return A / (B + 1e-6)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]

# ---------- Frame processor ----------
def process(frame_rgb):
    if frame_rgb is None:
        return None

    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    results = face_mesh.process(frame_rgb)  # already RGB
    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        fl = results.multi_face_landmarks[0]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in fl.landmark]

        ear_val = 0.5 * (ear(pts, LEFT_EYE) + ear(pts, RIGHT_EYE))
        mar_val = mar(pts, MOUTH)

        ear_buf.append(ear_val)
        mar_buf.append(mar_val)
        ear_s = float(np.mean(ear_buf))
        mar_s = float(np.mean(mar_buf))

        # Blink detection
        if ear_s < EAR_DOWN:
            state["eye_closed"] += 1
        else:
            if state["eye_closed"] >= BLINK_MIN_CLOSE:
                state["blink"] += 1
            state["eye_closed"] = 0

        # Drowsy hysteresis
        if state["drowsy_now"]:
            state["drowsy_now"] = not (ear_s > EAR_UP)
        else:
            state["drowsy_now"] = (ear_s < EAR_DOWN)

        # Yawn hysteresis
        if state["yawning_now"]:
            if mar_s < MAR_DOWN:
                state["yawning_now"] = False
        else:
            if mar_s > MAR_UP:
                state["yawning_now"] = True
                state["yawn"] += 1

        if state["yawning_now"]:
            status = "Yawning"
            color = (0, 255, 255)
        elif state["drowsy_now"]:
            status = "Drowsy"
            color = (0, 0, 255)
        else:
            status = "Normal"
            color = (0, 255, 0)

        state["status"] = status

        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        cv2.rectangle(frame, (max(min(xs) - 20, 0), max(min(ys) - 20, 0)),
                      (min(max(xs) + 20, w - 1), min(max(ys) + 20, h - 1)), color, 3)

        # Minimal HUD for speed
        hud = f"{status} | EAR {ear_s:.2f} | MAR {mar_s:.2f} | Blinks {state['blink']} | Yawns {state['yawn']}"
        cv2.putText(frame, hud, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

with gr.Blocks(title="Live Drowsiness/Yawn Detector") as demo:
    gr.Markdown("Single live stream. Grant camera permission; processing overlays directly on the feed.")
    cam = gr.Image(sources=["webcam"], streaming=True, label="Live")
    # One output only: processed video frame
    out = gr.Image(label="Live Processed", streaming=True)
    cam.stream(fn=process, inputs=cam, outputs=out)

if __name__ == "__main__":
    demo.launch()
