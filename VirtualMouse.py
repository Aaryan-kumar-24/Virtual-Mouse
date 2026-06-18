import cv2
import numpy as np
import HandTrackingModule as htm
import time
from pynput.mouse import Controller, Button
import pyautogui

mouse = Controller()

# Screen Resolution
screen_w = pyautogui.size().width
screen_h = pyautogui.size().height + 120

# Camera Settings
wCam, hCam = 640, 480
frameR = 20

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, wCam)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hCam)

# Hand Detector
detector = htm.handDetector(
    maxHands=1,
    detectionCon=0.4,
    trackCon=0.4
)

last_click = 0
prev_scroll_y = None

while True:

    success, img = cap.read()

    if not success:
        continue

    img = cv2.flip(img, 1)

    detector.findHands(img)

    lmList, bbox = detector.findPosition(img)

    if len(lmList) == 0:
        prev_scroll_y = None
        continue

    x1, y1 = lmList[8][1:]

    fingers = detector.fingersUp()

    # ==========================
    # MOVE CURSOR
    # INDEX ONLY
    # ==========================
    if fingers == [0, 1, 0, 0, 0]:

        x = np.interp(
            x1,
            (frameR, wCam - frameR),
            (0, screen_w)
        )

        y = np.interp(
            y1,
            (frameR, hCam - frameR),
            (0, screen_h)
        )

        mouse.position = (
            int(x),
            int(y)
        )

        prev_scroll_y = None

    # ==========================
    # SCROLL MODE
    # INDEX + MIDDLE
    # ==========================
    elif fingers == [0, 1, 1, 0, 0]:

        if prev_scroll_y is None:
            prev_scroll_y = y1

        delta = prev_scroll_y - y1

        # Slow Scroll Up
        if delta > 40:
            pyautogui.scroll(3)
            prev_scroll_y = y1
            time.sleep(0.03)

        # Slow Scroll Down
        elif delta < -40:
            pyautogui.scroll(-3)
            prev_scroll_y = y1
            time.sleep(0.03)

    else:
        prev_scroll_y = None

    # ==========================
    # OPEN PALM CLICK
    # 4 OR MORE FINGERS OPEN
    # ==========================
    current_time = time.time()

    if sum(fingers) >= 4:

        if current_time - last_click > 0.8:

            mouse.click(Button.left, 1)

            last_click = current_time