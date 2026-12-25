# Real-Time Finger Counter

Counts raised fingers from a webcam, up to 10 across both hands.

## Features
- Detects 21 landmarks on each hand
- Counts fingers on one or two hands
- Smooths the number to reduce flickering
- Shows live FPS

## Built with
Python, OpenCV, MediaPipe

## How to run
```
python -m pip install -r requirements.txt
curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
python finger_counter.py
```
Press `q` to quit.

## Note
A learning project, built step by step with help from AI.