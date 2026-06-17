import cv2
import numpy as np
import HandTrackingModule as htm
import time
from pynput.mouse import Controller, Button

mouse = Controller()

wCam, hCam = 640, 480
frameR = 20

cap = cv2.VideoCapture(0)

cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(maxHands=1)

screen_w = 1728
screen_h = 1117

last_click = 0

while True:

    success, img = cap.read()

    if not success:
        continue

    img = cv2.flip(img, 1)

    detector.findHands(img)

    lmList, bbox = detector.findPosition(img)

    if len(lmList) == 0:
        continue

    x1, y1 = lmList[8][1:]
    x2, y2 = lmList[12][1:]

    fingers = detector.fingersUp()

    # Move Cursor
    if fingers[1] == 1 and fingers[2] == 0:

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

        mouse.position = (int(x), int(y))

    # Click
    if fingers[1] == 1 and fingers[2] == 1:

        length = detector.findDistance(8, 12)

        if length < 35:

            current_time = time.time()

            if current_time - last_click > 0.3:

                mouse.click(Button.left, 1)

                last_click = current_time