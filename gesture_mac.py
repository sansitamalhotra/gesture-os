import cv2 #computer vision library for webcam and drawing
import mediapipe as mp #google's hand tracking library used for gesture recognition - AI
from mediapipe.tasks import python #mediapipe's new task-based API for easier model loading and inference
from mediapipe.tasks.python import vision #mediapipe's vision tasks for hand landmark detection
import math #for geometric calculations in gesture classification like angle and distance between points
import time #helps with implementing cooldowns for gestures to prevent rapid triggering of actions
from collections import deque #used for maintaining a buffer of recent gestures to ensure stability before triggering actions
from pynput.keyboard import Key, Controller #pynput library to simulate keyboard inputs based on recognized gestures, allowing control of the OS through hand movements
import pyautogui #pyautogui is used for simulating mouse and keyboard actions, such as scrolling and media control, based on recognized gestures
import numpy as np #used for creating and manipulating the drawing canvas where users can draw using hand gestures

pyautogui.FAILSAFE = False # disable pyautogui fail-safe to allow mouse control without restrictions (e.g., moving to a corner won't stop the program)
keyboard = Controller()
model_path = "hand_landmarker.task"

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

def draw_landmarks(frame, hand_landmarks):
    h, w = frame.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in hand_landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 100), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 5, (0, 255, 180), -1)

def thumb_is_extended(pts):
    dx = pts[4][0] - pts[5][0]
    dy = pts[4][1] - pts[5][1]
    dist = math.sqrt(dx*dx + dy*dy)
    hand_dx = pts[9][0] - pts[0][0]
    hand_dy = pts[9][1] - pts[0][1]
    hand_size = math.sqrt(hand_dx*hand_dx + hand_dy*hand_dy)
    return dist > hand_size * 0.5

def classify_gesture(lm, w, h):
    pts = [(int(l.x * w), int(l.y * h)) for l in lm]

    index  = pts[8][1]  < pts[6][1]
    middle = pts[12][1] < pts[10][1]
    ring   = pts[16][1] < pts[14][1]
    pinky  = pts[20][1] < pts[18][1]
    thumb  = thumb_is_extended(pts)

    four_up   = index and middle and ring and pinky
    four_down = not index and not middle and not ring and not pinky

    hand_dx = pts[9][0] - pts[0][0]
    hand_dy = pts[9][1] - pts[0][1]
    hand_size = math.sqrt(hand_dx*hand_dx + hand_dy*hand_dy)

    if four_up:
        return "open palm"

    if four_down:
        if not thumb:
            return "fist"
        dy = pts[4][1] - pts[0][1]
        if dy < -hand_size * 0.3:
            return "thumbs up"
        if dy > hand_size * 0.3:
            return "thumbs down"
        return "fist"

    if index and pinky and thumb and not middle and not ring:
        return "rock on"

    if middle and not index and not ring and not pinky:
        dy = pts[12][1] - pts[0][1]
        if dy < -hand_size * 0.2:
            return "fuck you"
        return "unfuck you"

    if index and middle and not ring and not pinky:
        return "peace"

    # drawing mode: only index up
    if index and not middle and not ring and not pinky:
        dx = pts[8][0] - pts[5][0]
        dy = pts[8][1] - pts[5][1]
        angle = math.degrees(math.atan2(-dy, dx))
        if angle > 45:
            return "point up"
        elif angle < -45:
            return "point down"
        return "draw"  # finger pointing sideways = draw mode

    return "unknown"

def perform_action(gesture):
    if gesture == "point up":
        pyautogui.scroll(5)
    elif gesture == "point down":
        pyautogui.scroll(-5)
    elif gesture == "peace":
        with keyboard.pressed(Key.cmd):
            keyboard.press('w')
            keyboard.release('w')
    elif gesture == "rock on":
        # press cmd+tab and hold briefly to show app switcher
        keyboard.press(Key.cmd)
        keyboard.press(Key.tab)
        time.sleep(0.1)
        keyboard.release(Key.tab)
        keyboard.release(Key.cmd)
    elif gesture == "fist":
        keyboard.press(Key.media_play_pause)
        keyboard.release(Key.media_play_pause)
    elif gesture == "thumbs up":
        keyboard.press(Key.media_volume_up)
        keyboard.release(Key.media_volume_up)
    elif gesture == "thumbs down":
        keyboard.press(Key.media_volume_down)
        keyboard.release(Key.media_volume_down)
    elif gesture == "fuck you":
        with keyboard.pressed(Key.ctrl):
            keyboard.press(Key.tab)
            keyboard.release(Key.tab)
    elif gesture == "unfuck you":
        with keyboard.pressed(Key.ctrl):
            with keyboard.pressed(Key.shift):
                keyboard.press(Key.tab)
                keyboard.release(Key.tab)
    elif gesture == "open palm":
        # lock screen
        keyboard.press(Key.cmd)
        keyboard.press(Key.ctrl)
        keyboard.press('q')
        keyboard.release('q')
        keyboard.release(Key.ctrl)
        keyboard.release(Key.cmd)

STABILITY_FRAMES = 5
gesture_buffer = deque(maxlen=STABILITY_FRAMES)

COOLDOWNS = {
    "rock on": 1.2,
    "fuck you": 0.8,
    "unfuck you": 0.8,
    "peace": 1.5,
    "point up": 0.3,
    "point down": 0.3,
    "thumbs up": 0.5,
    "thumbs down": 0.5,
    "fist": 1.0,
    "open palm": 2.0,
}
last_action_times = {}
last_triggered = "none"

# --- drawing canvas ---
canvas = None
drawing = False
prev_draw_pt = None
draw_color = (0, 140, 255)  # orange

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    raw_gesture = "none"
    index_tip = None

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        draw_landmarks(frame, lm)
        raw_gesture = classify_gesture(lm, w, h)
        pts = [(int(l.x * w), int(l.y * h)) for l in lm]
        index_tip = pts[8]

    gesture_buffer.append(raw_gesture)
    stable_gesture = "none"
    if len(gesture_buffer) == STABILITY_FRAMES and len(set(gesture_buffer)) == 1:
        stable_gesture = gesture_buffer[0]

    # drawing logic — immediate, no cooldown needed
    if raw_gesture == "draw" and index_tip:
        if prev_draw_pt:
            cv2.line(canvas, prev_draw_pt, index_tip, draw_color, 4)
        prev_draw_pt = index_tip
        drawing = True
    elif raw_gesture == "peace":
        # peace = lift pen (stop drawing)
        prev_draw_pt = None
        drawing = False
    elif stable_gesture == "fist":
        # fist = clear canvas
        canvas = np.zeros_like(frame)
        prev_draw_pt = None
    else:
        prev_draw_pt = None

    # overlay canvas onto frame
    frame = cv2.addWeighted(frame, 1, canvas, 1, 0)

    # trigger keyboard actions
    if stable_gesture not in ("none", "unknown", "draw"):
        now = time.time()
        cooldown = COOLDOWNS.get(stable_gesture, 1.0)
        last_time = last_action_times.get(stable_gesture, 0)
        if (now - last_time) > cooldown and stable_gesture != last_triggered:
            perform_action(stable_gesture)
            last_action_times[stable_gesture] = now
            last_triggered = stable_gesture
    else:
        if raw_gesture == "none":
            last_triggered = "none"

    # HUD
    display = stable_gesture if stable_gesture != "none" else raw_gesture
    draw_indicator = " ✏" if drawing and raw_gesture == "draw" else ""
    color = (0, 255, 180) if stable_gesture not in ("none", "unknown") else (100, 100, 100)
    cv2.rectangle(frame, (10, 10), (340, 55), (0, 0, 0), -1)
    cv2.putText(frame, f"Gesture: {display}{draw_indicator}", (18, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    match_count = sum(1 for g in gesture_buffer if g == raw_gesture)
    for i in range(STABILITY_FRAMES):
        col = (0, 255, 100) if i < match_count else (60, 60, 60)
        cv2.circle(frame, (18 + i * 16, 65), 5, col, -1)

    cv2.imshow("GestureOS", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()