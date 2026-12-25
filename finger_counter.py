import math
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

# which points to join with a white line
LINES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17),
]

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cv2.namedWindow("Finger Counter", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Finger Counter", 1280, 720)


def count_fingers(p):
    count = 0
    # 4 fingers: tip farther from the wrist than the middle joint
    for tip in (8, 12, 16, 20):
        if math.dist(p[tip], p[0]) > math.dist(p[tip - 2], p[0]) * 1.1:
            count += 1
    # thumb: tip farther from the pinky base than joint 3
    if math.dist(p[4], p[17]) > math.dist(p[3], p[17]) * 1.05:
        count += 1
    return count


timestamp = 0
history = deque(maxlen=7)
fps = 0
last_time = time.perf_counter()

while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera not found")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp += 33
    result = landmarker.detect_for_video(image, timestamp)

    total = 0
    message = ""
    centers = []
    for hand in result.hand_landmarks:
        # skip a hand if more than 3 points are outside the picture
        outside = sum(q.x < 0 or q.x > 1 or q.y < 0 or q.y > 1 for q in hand)
        if outside > 3:
            message = "Show full hand"
            continue

        points = [(int(q.x * w), int(q.y * h)) for q in hand]

        # skip the same hand found twice
        palm = math.dist(points[0], points[9])
        if any(math.dist(points[9], c) < palm * 0.5 for c in centers):
            continue
        if len(centers) == 2:
            break
        centers.append(points[9])

        for a, b in LINES:
            cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
        for point in points:
            cv2.circle(frame, point, 6, (0, 255, 0), -1)

        fingers = count_fingers(points)
        total += fingers
        cv2.putText(frame, str(fingers), (points[0][0] - 20, points[0][1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)

    # show the most common number of the last 7 frames
    history.append(total)
    steady = Counter(history).most_common(1)[0][0]

    cv2.rectangle(frame, (20, 20), (260, 190), (30, 30, 30), -1)
    cv2.putText(frame, "FINGERS", (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, str(steady), (40, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 6)
    cv2.putText(frame, "Hands: " + str(len(centers)), (290, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.putText(frame, message, (290, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # FPS = how many pictures per second
    now = time.perf_counter()
    fps = fps * 0.9 + (1 / max(now - last_time, 0.001)) * 0.1
    last_time = now
    cv2.putText(frame, f"FPS {int(fps)} | Q to quit", (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
landmarker.close()
cv2.destroyAllWindows()