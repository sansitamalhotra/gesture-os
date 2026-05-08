# GestureOS 🖐️

Control your Mac with hand gestures using your webcam. No hardware, no setup — just Python and your hands.

Built with MediaPipe + OpenCV running locally on Apple M2.

## Gestures

| Gesture | Action |
|---|---|
| ☝️ point up | scroll up |
| 👇 point down | scroll down |
| 🖕 middle finger | next tab |
| 🤘 rock on | switch app |
| 👊 fist | pause / play |
| 👍 thumbs up | volume up |
| 👎 thumbs down | volume down |
| ✌️ peace | close tab |
| 🖕⬇️ | previous tab |
| ✋ open palm | lock screen |
| ☝️ sideways | draw on screen |

## Stack
- MediaPipe Hand Landmarker — 21-point hand skeleton detection
- OpenCV — webcam feed + canvas overlay
- pynput + pyautogui — Mac system control

## Run it

```bash
pip install opencv-python mediapipe pyautogui pynput
python3 gesture_mac.py
```

## Notes
- Gestures require ~5 frames of stability before triggering (no accidental misfires)
- Drawing mode: point sideways to draw, peace to lift pen, fist to clear
- Tested on macOS with Python 3.14 + Apple M2
