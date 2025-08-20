# pylint: disable=E1101

from flask import Flask, render_template, Response, request
import cv2
import numpy as np
import time

app = Flask(__name__)

# Couleurs HSV pour l'effet "invisibility cloak"
COLOR_RANGES = {
    "red": [([0, 120, 70], [10, 255, 255]), ([170, 120, 70], [180, 255, 255])],
    "blue": [([94, 80, 2], [126, 255, 255])],
    "green": [([40, 40, 40], [70, 255, 255])],
    "black": [([0, 0, 0], [180, 255, 30])],
    "white": [([0, 0, 200], [180, 20, 255])]
}

cap = None
background = None

def init_camera():
    """Initialise la caméra et capture l'arrière-plan."""
    global cap, background
    if cap is None:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Impossible d'accéder à la caméra")
        time.sleep(2)
        # Capture de l'arrière-plan
        for _ in range(30):
            ret, frame = cap.read()
            if ret:
                background = np.flip(frame, axis=1)
                break
        if background is None:
            raise RuntimeError("Impossible de capturer l'arrière-plan")

def generate_frames(colors="red"):
    """Génère le flux vidéo avec l'effet invisibilité pour plusieurs couleurs."""
    init_camera()
    global background

    color_list = [c.strip() for c in colors.split(",") if c.strip() in COLOR_RANGES]

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = np.flip(frame, axis=1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Combiner les masques de toutes les couleurs sélectionnées
        mask = None
        for color_choice in color_list:
            ranges = COLOR_RANGES[color_choice]
            for lower, upper in ranges:
                lower_np = np.array(lower)
                upper_np = np.array(upper)
                current_mask = cv2.inRange(hsv, lower_np, upper_np)
                mask = current_mask if mask is None else mask + current_mask

        if mask is None:
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3,3), np.uint8))

        mask_inv = cv2.bitwise_not(mask)
        res1 = cv2.bitwise_and(frame, frame, mask=mask_inv)
        res2 = cv2.bitwise_and(background, background, mask=mask)
        final = cv2.addWeighted(res1, 1, res2, 1, 0)

        ret, buffer = cv2.imencode('.jpg', final)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    colors = request.args.get("color", "red")  # peut être "red,blue"
    return Response(generate_frames(colors),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/recalibrate')
def recalibrate():
    global background, cap
    if cap is None:
        init_camera()
    temp_bg = None
    for _ in range(30):
        ret, frame = cap.read()
        if ret:
            temp_bg = frame
    if temp_bg is not None:
        background = np.flip(temp_bg, axis=1)
    return "OK"

if __name__ == "__main__":
    try:
        app.run(debug=True)
    finally:
        if cap is not None:
            cap.release()
